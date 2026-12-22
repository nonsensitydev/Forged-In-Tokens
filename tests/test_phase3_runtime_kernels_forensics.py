"""Phase 3 exit-gate tests: kernels parity, preflight prober, crash-resumable trainer, flight recorder."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path

import pytest
import torch

from fit.config.composer import compose
from fit.config.schema import FitConfig
from fit.data.packer import pack_dataset
from fit.data.records import Document
from fit.data.tokenizer_lab import train_tokenizer
from fit.modeling.kernels import KernelDispatch, check_kernel_parity
from fit.runtime.flight_recorder import replay_incident_eager
from fit.runtime.prober import run_preflight_probe
from fit.runtime.trainer import Trainer
from fit.telemetry import storage
from fit.workers.runner import run_job_file


def _phase3_tiny_config(
    *,
    device: str = "cpu",
    compute_dtype: str = "float32",
    seq_len: int = 128,
    vocab_size: int = 512,
    micro_batch_size: int = 1,
    target_tokens_per_step: int = 128,
    total_tokens: int = 128 * 20,
) -> FitConfig:
    return compose(
        "custom",
        "th_en",
        {
            "experiment": {"device": device, "seed": 123, "verbosity": 2},
            "data": {
                "tokenizer": {"vocab_size": vocab_size},
                "packing": {
                    "seq_len": seq_len,
                    "shard_tokens": seq_len * 16,
                    "val_splits": ["th", "en", "code_switch"],
                },
                "curriculum": [],
            },
            "model": {
                "d_model": 64,
                "n_layers": 2,
                "n_heads": 4,
                "n_kv_heads": 2,
                "head_dim": 16,
                "mlp_hidden_dim": 128,
            },
            "precision_and_kernels": {
                "compute_dtype": compute_dtype,
                "fp8_backend": "none",
                "fused_kernels": {
                    "liger_rmsnorm": True,
                    "liger_rope": True,
                    "liger_swiglu": True,
                    "fused_linear_ce": "liger_cute",
                },
                "force_eager_parity": False,
                "torch_compile": {"enabled": False},
                "grad_checkpointing": "selective",
            },
            "optimizer": {
                "width_auto_scale": False,
                "matrix_2d": {"plugin": "normuon", "lr": 0.01},
                "other_params": {"plugin": "adamw", "lr": 1e-3},
                "schedule": {
                    "plugin": "wsd",
                    "total_tokens": total_tokens,
                    "warmup_tokens": target_tokens_per_step * 2,
                    "decay_fraction": 0.2,
                },
                "batch": {
                    "target_tokens_per_step": target_tokens_per_step,
                    "micro_batch_size": micro_batch_size,
                },
            },
            "telemetry_and_watchdog": {
                "log_t0_every_steps": 1,
                "log_t1_every_steps": 2,
                "eager_probe_t2_every_steps": 3,
                "val_eval_every_steps": 3,
                "samples_every_steps": 3,
                "checkpoint_every_tokens": target_tokens_per_step * 3,
                "keep_rolling_checkpoints": 3,
                "eval_val_splits": ["th", "en", "code_switch"],
            },
        },
    )


def _prepare_tiny_packed_project(root: Path, cfg: FitConfig) -> tuple[Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    (root / "fit.yaml").write_text(
        __import__("yaml").safe_dump(
            cfg.model_dump(mode="json"), sort_keys=False, allow_unicode=True
        ),
        encoding="utf-8",
    )
    train_docs = [
        Document(
            id=f"d_en_{i}",
            text=("Clean English corpus text for deterministic pretraining tests. " * 4),
            source="starter",
            lang="en",
            confidence=0.95,
        )
        for i in range(12)
    ] + [
        Document(
            id=f"d_th_{i}",
            text=("ข้อความภาษาไทยสำหรับทดสอบระบบฝึกโมเดลภาษาและบันทึกข้อมูลอย่างแม่นยำ " * 4),
            source="starter",
            lang="th",
            confidence=0.95,
        )
        for i in range(12)
    ]
    val_docs = [
        Document(id="v_en", text="English validation document.", source="starter", lang="en"),
        Document(id="v_th", text="เอกสารทดสอบภาษาไทย", source="starter", lang="th"),
        Document(
            id="v_mix", text="ทดสอบ code switch English and ภาษาไทย", source="starter", lang="mixed"
        ),
    ]
    tok, _ = train_tokenizer(
        iter(train_docs), cfg.data.tokenizer.model_dump(mode="python"), seed=123
    )
    tok_path = root / "tokenizer.json"
    tok.save(str(tok_path))
    pack_dir = root / "pack"
    pack_dataset(
        tok,
        iter(train_docs),
        iter(val_docs),
        pack_dir,
        cfg.data.packing.model_dump(mode="python"),
    )
    return pack_dir, tok_path


def test_kernel_vs_eager_parity_cpu_and_optional_cuda() -> None:
    cfg_cpu = _phase3_tiny_config(device="cpu", compute_dtype="float32")
    res_cpu = check_kernel_parity(cfg_cpu, torch.device("cpu"))
    assert res_cpu["all_passed"] is True
    assert len(res_cpu["operators"]) == 5
    assert any(op["fallback"] for op in res_cpu["dispatch"])

    if torch.cuda.is_available():
        cfg_cuda = _phase3_tiny_config(device="cuda:0", compute_dtype="bfloat16")
        res_cuda = check_kernel_parity(cfg_cuda, torch.device("cuda:0"))
        assert res_cuda["all_passed"] is True


def test_preflight_prober_outputs_parity_sweep_and_recommendation(tmp_path: Path) -> None:
    cfg = _phase3_tiny_config(
        device="cpu",
        compute_dtype="float32",
        seq_len=64,
        target_tokens_per_step=128,
    )
    probe = run_preflight_probe(
        cfg,
        output_dir=tmp_path / "probes",
        candidate_micro_batches=[1, 2],
        grad_ckpt_modes=["none", "selective", "full"],
        steps_per_point=1,
    )
    assert probe["parity"]["all_passed"] is True
    assert len(probe["sweep"]) == 6
    assert probe["recommended"] is not None
    assert probe["recommended"]["tok_per_s"] > 0.0
    assert probe["recommended"]["eta_hours"] >= 0.0
    assert (tmp_path / "probes" / "preflight_probe.json").is_file()


def test_trainer_pause_and_resume_bit_exact_continuity(tmp_path: Path) -> None:
    cfg = _phase3_tiny_config(device="cpu", compute_dtype="float32", seq_len=128)
    ref_dir = tmp_path / "ref"
    res_dir = tmp_path / "resumable"
    pack_ref, tok_ref = _prepare_tiny_packed_project(ref_dir, cfg)
    pack_res, tok_res = _prepare_tiny_packed_project(res_dir, cfg)

    # 1. Uninterrupted 6-step reference run
    t_ref = Trainer(
        ref_dir,
        cfg,
        pack_dir=pack_ref,
        tokenizer_path=tok_ref,
        run_id="run_ref",
        max_steps=6,
        install_signal_handlers=False,
    )
    out_ref = t_ref.train()
    assert out_ref["step"] == 6

    # 2. Run 3 steps (checkpoint saved at step 3), then pause cleanly via control file
    control_file = res_dir / "control.json"
    t_part1 = Trainer(
        res_dir,
        cfg,
        pack_dir=pack_res,
        tokenizer_path=tok_res,
        run_id="run_res",
        max_steps=3,
        control_file=control_file,
        install_signal_handlers=False,
    )
    out_p1 = t_part1.train()
    assert out_p1["step"] == 3
    ckpt_3 = Path(out_p1["last_checkpoint"])

    # Also exercise control file pause before step 4 in a separate Trainer instance
    control_file.write_text(json.dumps({"action": "pause"}), encoding="utf-8")
    t_paused = Trainer(
        res_dir,
        cfg,
        pack_dir=pack_res,
        tokenizer_path=tok_res,
        run_id="run_res",
        resume_checkpoint=ckpt_3,
        max_steps=3,
        control_file=control_file,
        install_signal_handlers=False,
    )
    out_paused = t_paused.train()
    assert out_paused["status"] == "paused"
    assert out_paused["step"] == 3

    # 3. Resume from step 3 checkpoint and run remaining 3 steps (4..6)
    t_part2 = Trainer(
        res_dir,
        cfg,
        pack_dir=pack_res,
        tokenizer_path=tok_res,
        run_id="run_res",
        resume_checkpoint=ckpt_3,
        max_steps=3,
        install_signal_handlers=False,
    )
    out_p2 = t_part2.train()
    assert out_p2["step"] == 6
    assert out_p2["tokens_seen"] == out_ref["tokens_seen"]

    with (
        closing(storage.TelemetryStorage(ref_dir / "fit.db")) as s_ref,
        closing(storage.TelemetryStorage(res_dir / "fit.db")) as s_res,
    ):
        ref_losses = [p.value for p in s_ref.query_scalar_metrics("run_ref", "train_loss")]
        res_losses = [p.value for p in s_res.query_scalar_metrics("run_res", "train_loss")]
        assert len(ref_losses) == 6 and len(res_losses) == 6
        for a, b in zip(ref_losses, res_losses, strict=True):
            assert a == pytest.approx(b, rel=1e-6, abs=1e-6)


def test_flight_recorder_nan_rollback_and_spike_decoded_docs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _phase3_tiny_config(device="cpu", compute_dtype="float32", seq_len=128)
    proj_dir = tmp_path / "forensics_proj"
    pack_dir, tok_path = _prepare_tiny_packed_project(proj_dir, cfg)

    trainer = Trainer(
        proj_dir,
        cfg,
        pack_dir=pack_dir,
        tokenizer_path=tok_path,
        run_id="run_forensics",
        max_steps=5,
        install_signal_handlers=False,
    )

    # First checkpoint saves at step 3. On first call to step 4 (after step 3 checkpoint exists),
    # inject a transient NaN loss to verify incident capture + rollback to step 3 + clean recovery!
    orig_forward = trainer.model.forward
    injected = {"nan_done": False}

    def _fault_forward(*args, **kwargs):
        out = orig_forward(*args, **kwargs)
        if (
            trainer.model.training
            and trainer.step == 3
            and not injected["nan_done"]
            and out.loss is not None
        ):
            injected["nan_done"] = True
            out.loss = out.loss * float("nan")
        return out

    monkeypatch.setattr(trainer.model, "forward", _fault_forward)
    result = trainer.train()
    assert injected["nan_done"] is True
    assert result["status"] == "completed"
    assert result["step"] == 5

    with closing(storage.TelemetryStorage(proj_dir / "fit.db")) as store:
        incidents = store.list_incidents("run_forensics")
        assert len(incidents) == 1
        inc = incidents[0]
        assert inc["kind"] == "nan_or_inf"
        assert inc["action_taken"] == "rollback_to_last_checkpoint"
        decoded = json.loads(inc["decoded_docs_json"])
        assert len(decoded) >= 1
        assert len(decoded[0]["tokens"]) >= 1
        assert "loss" in decoded[0]["tokens"][0]

        replay = replay_incident_eager(
            inc,
            trainer.model,
            pack_dir,
            torch.device("cpu"),
            bos_id=trainer.bos_id,
            eos_id=trainer.eos_id,
            pad_id=trainer.pad_id,
        )
        assert replay["finite"] is True
        assert replay["grad_cosine_sim"] is not None


def test_detached_worker_runner_executes_train_job(tmp_path: Path) -> None:
    cfg = _phase3_tiny_config(device="cpu", compute_dtype="float32", seq_len=128)
    proj_dir = tmp_path / "worker_proj"
    pack_dir, tok_path = _prepare_tiny_packed_project(proj_dir, cfg)
    job_dir = proj_dir / "jobs" / "job_001"
    job_dir.mkdir(parents=True, exist_ok=True)
    job_file = job_dir / "job.json"
    job_file.write_text(
        json.dumps(
            {
                "job_id": "job_001",
                "kind": "train",
                "project_dir": str(proj_dir),
                "job_dir": str(job_dir),
                "params": {
                    "run_id": "run_worker_1",
                    "pack_dir": str(pack_dir),
                    "tokenizer_path": str(tok_path),
                    "max_steps": 3,
                },
            }
        ),
        encoding="utf-8",
    )
    status = run_job_file(job_file)
    assert status["status"] == "completed"
    assert (job_dir / "status.json").is_file()
    assert (job_dir / "worker.log.jsonl").is_file()
    assert (job_dir / "events.jsonl").is_file()
    assert KernelDispatch.from_config(cfg, torch.device("cpu")).active_kernels()
