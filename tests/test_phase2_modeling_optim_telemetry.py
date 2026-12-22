"""Phase 2 exit-gate tests: calculator, modular Transformer, NorMuon/QK-Clip, WSD, and Tier 0-2 telemetry."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
import torch

from fit.config.composer import MODEL_PRESETS, compose
from fit.core.lineage import register_project
from fit.data.packer import compute_document_ids_from_index, pack_dataset, read_shard_index
from fit.data.records import Document
from fit.data.tokenizer_lab import train_tokenizer
from fit.modeling.calculator import (
    analyze_config,
    count_parameters,
    estimate_flops_per_token,
    estimate_vram,
)
from fit.modeling.transformer import DecoderOnlyLM
from fit.optim.normuon import (
    NorMuon,
    apply_qk_clip,
    newton_schulz_orthogonalize,
    polar_express_orthogonalize,
)
from fit.optim.router import build_optimizer
from fit.optim.schedules import CurriculumSchedule, WSDSchedule, build_schedule
from fit.telemetry import storage
from fit.telemetry.collector import (
    TelemetryCollector,
    capture_layer_weights_cpu,
    compute_component_grad_norms,
)
from fit.telemetry.eval_suite import evaluate_probe_prompts, evaluate_val_splits


def _tiny_config(
    *,
    lang: str = "th_en",
    seq_len: int = 2048,
    vocab_size: int = 512,
    compute_dtype: str = "float32",
    force_eager: bool = True,
    mlp_type: str = "swiglu",
    norm_type: str = "rmsnorm",
    norm_placement: str = "pre",
    qk_norm: bool = True,
    tie_embeddings: bool = True,
    pos_emb: str = "rope",
) -> dict:
    val_splits = ["th", "en", "code_switch"] if lang == "th_en" else [lang]
    return compose(
        "custom",
        lang,
        {
            "experiment": {"device": "cpu", "seed": 42},
            "data": {
                "tokenizer": {"vocab_size": vocab_size},
                "packing": {
                    "seq_len": seq_len,
                    "shard_tokens": max(seq_len * 4, 8192),
                    "val_splits": val_splits,
                },
                "curriculum": [],
            },
            "model": {
                "d_model": 64,
                "n_layers": 2,
                "n_heads": 4,
                "n_kv_heads": 2,
                "head_dim": 16,
                "mlp_type": mlp_type,
                "mlp_hidden_dim": 128,
                "norm_type": norm_type,
                "norm_placement": norm_placement,
                "qk_norm": qk_norm,
                "pos_emb": pos_emb,
                "tie_embeddings": tie_embeddings,
            },
            "precision_and_kernels": {
                "compute_dtype": compute_dtype,
                "fp8_backend": "none",
                "fused_kernels": {
                    "liger_rmsnorm": False,
                    "liger_rope": False,
                    "liger_swiglu": False,
                    "fused_linear_ce": "eager" if force_eager else "chunked_torch",
                },
                "force_eager_parity": force_eager,
                "torch_compile": {"enabled": False},
                "grad_checkpointing": "none",
            },
            "optimizer": {
                "width_auto_scale": False,
                "matrix_2d": {"plugin": "normuon", "lr": 0.02, "weight_decay": 0.0},
                "other_params": {"plugin": "adamw", "lr": 3e-3, "weight_decay": 0.0},
                "schedule": {
                    "plugin": "wsd",
                    "total_tokens": seq_len * 100,
                    "warmup_tokens": seq_len * 5,
                    "decay_fraction": 0.1,
                },
                "batch": {
                    "target_tokens_per_step": seq_len,
                    "micro_batch_size": 1,
                },
            },
            "telemetry_and_watchdog": {
                "eval_val_splits": val_splits,
            },
        },
    ).model_dump(mode="python")


@pytest.mark.parametrize("model_name", MODEL_PRESETS)
@pytest.mark.parametrize("lang_name", ["en", "th_en"])
def test_calculator_exact_parameter_counts_across_presets(model_name: str, lang_name: str) -> None:
    cfg = compose(model_name, lang_name)
    calc = count_parameters(cfg)
    with torch.device("meta"):
        model = DecoderOnlyLM(cfg)
    actual_total = sum(p.numel() for p in model.parameters())
    assert calc["total"] == actual_total

    # Verify documented ~337.5M / 353.2M, ~506.3M / 527.3M, ~793.6M / 818.8M totals
    if model_name == "340m_deep_thin":
        assert calc["total"] == (337_490_880 if lang_name == "en" else 353_219_520)
    elif model_name == "500m_dense":
        assert calc["total"] == (506_336_768 if lang_name == "en" else 527_308_288)
    elif model_name == "800m_dense":
        assert calc["total"] == (793_607_424 if lang_name == "en" else 818_773_248)

    flops = estimate_flops_per_token(cfg)
    assert flops["exact_flops_per_tok"] > flops["approx_6n_total"]
    vram = estimate_vram(cfg, micro_batch_size=1, gpu_vram_gb=16.0)
    assert vram["vocab_fp8_aligned"] is True
    assert vram["total_gb"] > 0.0
    assert len(vram["components"]) == 6
    assert set(analyze_config(cfg)) == {"parameters", "flops", "vram"}


@pytest.mark.parametrize("mlp_type", ["swiglu", "geglu", "relu2"])
@pytest.mark.parametrize("norm_type", ["rmsnorm", "layernorm", "dynamic_tanh"])
@pytest.mark.parametrize("tie_embeddings", [True, False])
def test_calculator_matches_all_architectural_variants(
    mlp_type: str, norm_type: str, tie_embeddings: bool
) -> None:
    cfg = _tiny_config(
        lang="en",
        seq_len=64,
        mlp_type=mlp_type,
        norm_type=norm_type,
        tie_embeddings=tie_embeddings,
        norm_placement="olmo2_reordered",
        pos_emb="yarn_rope",
        qk_norm=False,
    )
    model = DecoderOnlyLM(cfg)
    actual_total = sum(p.numel() for p in model.parameters())
    assert count_parameters(cfg)["total"] == actual_total
    x = torch.randint(0, 512, (2, 16))
    out = model(x, targets=x, capture_diagnostics=True)
    assert out.loss is not None and torch.isfinite(out.loss)
    assert len(out.layer_diagnostics) == 2


def test_normuon_orthogonalization_cautious_wd_and_qk_clip() -> None:
    torch.manual_seed(0)
    for shape in ((32, 64), (64, 64), (96, 48)):
        g = torch.randn(shape)
        o_pe, res_pe = polar_express_orthogonalize(g, steps=5)
        o_ns, res_ns = newton_schulz_orthogonalize(g, steps=5)
        assert o_pe.shape == shape and o_ns.shape == shape
        assert torch.isfinite(o_pe).all() and torch.isfinite(o_ns).all()
        assert res_pe < 0.25
        assert res_ns < 0.45
        assert res_pe < res_ns

    # Verify Cautious Weight Decay masks opposing-sign entries
    w_cautious = torch.nn.Parameter(torch.tensor([[2.0, -2.0], [2.0, -2.0]]))
    w_std = torch.nn.Parameter(w_cautious.detach().clone())
    grad = torch.tensor([[1.0, 1.0], [-1.0, -1.0]])
    w_cautious.grad = grad.clone()
    w_std.grad = grad.clone()
    opt_c = NorMuon([w_cautious], lr=0.0, momentum=0.0, weight_decay=0.5, cautious_wd=True)
    opt_s = NorMuon([w_std], lr=0.0, momentum=0.0, weight_decay=0.5, cautious_wd=False)
    # With lr>0 and pure gradient update check:
    opt_c.param_groups[0]["lr"] = 0.1
    opt_s.param_groups[0]["lr"] = 0.1
    opt_c.step()
    opt_s.step()
    assert opt_c.last_cautious_wd_pct < 100.0
    assert not torch.allclose(w_cautious.data, w_std.data)

    # Verify QK-Clip rescales exploding attention head logits down to <= tau
    cfg = _tiny_config(lang="en", seq_len=64, qk_norm=False)
    model = DecoderOnlyLM(cfg)
    with torch.no_grad():
        # Explode head 0 on layer 0
        model.layers[0].attn.q_proj.weight[:16].mul_(50.0)
        model.layers[0].attn.k_proj.weight[:16].mul_(50.0)
    x = torch.randint(0, 512, (1, 16))
    before = model(x, compute_loss=False, track_max_logits=True)
    peak_before = float(before.attn_max_logits[0][0].item())
    tau = 15.0
    assert peak_before > tau
    clip_report = apply_qk_clip(model, before.attn_max_logits, tau=tau, alpha=0.5)
    assert clip_report["clip_count"] >= 1
    after = model(x, compute_loss=False, track_max_logits=True)
    peak_after = float(after.attn_max_logits[0][0].item())
    assert peak_after <= tau + 1e-3


def test_schedules_and_wsd_cooldown_branch() -> None:
    cfg = _tiny_config(lang="en", seq_len=64)
    sched = build_schedule(cfg)
    assert isinstance(sched, WSDSchedule)
    assert sched.phase(0) == "warmup"
    assert sched.lr_multiplier(0) < 1.0
    assert sched.phase(64 * 10) == "stable"
    assert sched.lr_multiplier(64 * 10) == pytest.approx(1.0)
    assert sched.phase(64 * 95) == "cooldown"
    assert sched.lr_multiplier(64 * 95) < 1.0

    branch = sched.branch_cooldown(
        from_tokens=64 * 20, cooldown_tokens=64 * 10, decay_shape="linear_sqrt"
    )
    assert branch.phase(64 * 20) == "cooldown"
    assert branch.lr_multiplier(64 * 20) == pytest.approx(1.0)
    assert branch.lr_multiplier(64 * 30) == pytest.approx(sched.min_lr_ratio)

    curr = CurriculumSchedule(
        [
            {"until_tokens": 1000, "weights": {"a": 0.8, "b": 0.2}},
            {"until_tokens": 2000, "weights": {"a": 0.3, "b": 0.7}},
        ]
    )
    assert curr.weights_at(500) == {"a": 0.8, "b": 0.2}
    assert curr.weights_at(1500) == {"a": 0.3, "b": 0.7}
    assert len(curr.timeline()) == 4


def test_overfit_packed_2048_batch_and_sqlite_tier0_to_tier2(tmp_path: Path) -> None:
    cfg_dict = _tiny_config(lang="th_en", seq_len=2048, vocab_size=512, force_eager=True)
    from fit.config.schema import FitConfig

    cfg = FitConfig.model_validate(cfg_dict)

    # Build real bilingual tokenizer & packed 2048-token train + 3-split val shards
    train_docs = [
        Document(
            id=f"en_{i}",
            text=("Consistent pretraining improves small language models with clean shards. " * 6),
            source="starter",
            lang="en",
            confidence=0.95,
        )
        for i in range(6)
    ] + [
        Document(
            id=f"th_{i}",
            text=("การฝึกโมเดลภาษาขนาดเล็กด้วยข้อมูลที่สะอาดช่วยลดความสูญเสียได้อย่างสม่ำเสมอ " * 6),
            source="starter",
            lang="th",
            confidence=0.95,
        )
        for i in range(6)
    ]
    val_docs = [
        Document(
            id="val_en",
            text="Validation English text checking bits per byte.",
            source="starter",
            lang="en",
            confidence=0.95,
        ),
        Document(
            id="val_th",
            text="ข้อมูลทดสอบภาษาไทยสำหรับตรวจสอบค่าบิตต่อไบต์",
            source="starter",
            lang="th",
            confidence=0.95,
        ),
        Document(
            id="val_mix",
            text="การเทรนโมเดล LLM ต้องจัดการ VRAM และ tokenizer ให้สมดุล",
            source="starter",
            lang="mixed",
            confidence=0.95,
        ),
    ]

    tokenizer, _ = train_tokenizer(iter(train_docs), cfg_dict["data"]["tokenizer"], seed=42)
    pack_dir = tmp_path / "pack"
    pack_stats = pack_dataset(
        tokenizer,
        iter(train_docs),
        iter(val_docs),
        pack_dir,
        cfg_dict["data"]["packing"],
    )
    assert pack_stats["train"]["num_sequences"] >= 1

    shard_arr = np.fromfile(pack_dir / "shard_0000.bin", dtype="<u2").reshape(-1, 2048)
    _, seq_recs, _ = read_shard_index(pack_dir / "shard_0000.idx")
    row = shard_arr[0].astype(np.int64)
    doc_ids_row = np.asarray(compute_document_ids_from_index(seq_recs[0], 2048), dtype=np.int64)

    input_ids = torch.from_numpy(row[:-1]).unsqueeze(0)
    targets = torch.from_numpy(row[1:]).unsqueeze(0)
    in_docs = torch.from_numpy(doc_ids_row[:-1]).unsqueeze(0)
    tgt_docs = torch.from_numpy(doc_ids_row[1:]).unsqueeze(0)
    pad_id = tokenizer.token_to_id("<|pad|>") or 2
    valid_mask = (tgt_docs >= 0) & (in_docs == tgt_docs) & (targets != pad_id)
    masked_targets = torch.where(valid_mask, targets, torch.full_like(targets, -100))

    torch.manual_seed(42)
    model = DecoderOnlyLM(cfg)
    opt = build_optimizer(model, cfg)
    db_path = tmp_path / "fit.db"
    jsonl_path = tmp_path / "metrics.jsonl"

    with closing(storage.TelemetryStorage(db_path, jsonl_path)) as store:
        proj_id = register_project(store.conn, tmp_path, cfg_dict)
        run_id = "run_phase2_overfit"
        store.create_run(
            run_id=run_id,
            project_id=proj_id,
            name=run_id,
            mode="scratch",
            model_preset="custom",
            language_preset="th_en",
            status="running",
            device="cpu",
            config_yaml="",
        )
        collector = TelemetryCollector(store, run_id, cfg)

        losses: list[float] = []
        for step in range(1, 51):
            opt.zero_grad()
            out = model(
                input_ids,
                targets=masked_targets,
                doc_ids=in_docs,
                force_eager=True,
                track_max_logits=True,
            )
            assert out.loss is not None and out.log_z_mean is not None
            out.loss.backward()
            pre_norms = compute_component_grad_norms(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            post_norms = compute_component_grad_norms(model)
            pre_w = capture_layer_weights_cpu(model) if step in (1, 25, 50) else None
            opt.step()

            loss_val = float(out.loss.item())
            losses.append(loss_val)
            collector.log_tier0(
                step=step,
                tokens_seen=step * 2048,
                wall_time_s=float(step) * 0.1,
                metrics={
                    "train_loss": loss_val,
                    "z_loss": float(out.z_loss.item()),
                    **opt.get_lrs(),
                },
            )
            if step in (1, 25, 50):
                collector.log_tier1(
                    step=step,
                    tokens_seen=step * 2048,
                    wall_time_s=float(step) * 0.1,
                    model=model,
                    optimizer_telemetry=opt.get_telemetry(),
                    pre_clip_norms=pre_norms,
                    post_clip_norms=post_norms,
                    pre_step_weights=pre_w,
                    log_z=float(out.log_z_mean.item()),
                )

        assert losses[-1] < 0.1, f"Expected single-batch overfit < 0.1, got {losses[-1]}"

        val_res = evaluate_val_splits(
            model,
            pack_dir,
            tokenizer,
            cfg,
            torch.device("cpu"),
            step=50,
            tokens_seen=50 * 2048,
            wall_time_s=5.0,
            storage=store,
            run_id=run_id,
        )
        assert {"val_bpb/overall", "val_bpb/th", "val_bpb/en", "val_bpb/code_switch"} <= val_res[
            "scalars"
        ].keys()

        collector.run_eager_probe_tier2(
            step=50, tokens_seen=50 * 2048, model=model, batch_ids=input_ids, doc_ids=in_docs
        )
        prompts = [p.model_dump() for p in cfg.telemetry_and_watchdog.probe_prompts[:2]]
        samples = evaluate_probe_prompts(
            model,
            tokenizer,
            prompts,
            step=50,
            device=torch.device("cpu"),
            storage=store,
            run_id=run_id,
            max_new_tokens=8,
        )
        assert len(samples) == 2

        keys = set(store.list_scalar_keys(run_id))
        assert {
            "train_loss",
            "val_bpb/overall",
            "val_bpb/th",
            "val_bpb/en",
            "val_bpb/code_switch",
            "log_z",
            "grad_norm/embed",
            "grad_norm/attn_qkv",
            "grad_norm/attn_o",
            "grad_norm/mlp_gate_up",
            "grad_norm/mlp_down",
        } <= keys
        assert len(store.query_layer_metrics(run_id, "update_weight_ratio")) > 0
        assert len(store.query_layer_metrics(run_id, "act_kurtosis")) > 0
        assert store.get_matrix_metric(run_id, "attn_max_logit_lxH", 50).shape == (2, 4)
        assert store.get_matrix_metric(run_id, "attn_entropy_lxH", 50).shape == (2, 4)
        assert store.get_matrix_metric(run_id, "pos_loss_curve", 50).shape == (1, 2047)
        assert (
            store.conn.execute(
                "SELECT COUNT(*) FROM eval_samples WHERE run_id=?", (run_id,)
            ).fetchone()[0]
            == 2
        )
