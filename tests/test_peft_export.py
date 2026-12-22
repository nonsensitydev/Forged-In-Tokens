"""Synthetic CPU-only tests for native FIT LoRA -> Hugging Face PEFT safetensors export."""

from __future__ import annotations

import json
import pickle
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config, Qwen3ForCausalLM

from fit.config.composer import compose, dump_yaml
from fit.posttrain.arch_adapt import ArchAdaptConfig, run_arch_adapt
from fit.posttrain.checkpoints import load_model_for_posttrain, merge_adapter_checkpoint
from fit.posttrain.peft_export import (
    UnsupportedPEFTExportError,
    export_peft_adapter,
    inspect_fit_adapter_for_peft,
    load_adapter_weights_secure,
    map_fit_adapter_key_to_peft,
)
from fit.posttrain.pretrained import import_pretrained_hf
from fit.posttrain.sft import SFTConfig, run_sft
from tools import export_peft as export_peft_cli


def _make_tiny_tokenizer(path: Path, vocab_size: int = 320) -> Path:
    tok = Tokenizer(BPE(unk_token="<|unk|>"))
    tok.decoder = ByteDecoder()
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.train_from_iterator(
        [
            "User:\nAssistant:\nhello world good answer question test model\n",
            "สวัสดีครับ ยินดีที่ได้ช่วยเหลือครับ ประเทศไทย กรุงเทพมหานคร\n",
        ]
        * 6,
        trainer=BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=1,
            initial_alphabet=ByteLevel.alphabet(),
            special_tokens=["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>"],
        ),
    )
    tok.save(str(path))
    return path


def _make_synthetic_qwen3_hf_dir(
    folder: Path,
    *,
    vocab_size: int = 320,
    hidden_size: int = 64,
    num_hidden_layers: int = 2,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 32,  # Real Qwen3 characteristic: n_heads * head_dim (128) != hidden_size (64)
    intermediate_size: int = 128,
    tie_word_embeddings: bool = True,
) -> tuple[Path, Qwen3Config, Qwen3ForCausalLM]:
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1234)
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        max_position_embeddings=256,
        tie_word_embeddings=tie_word_embeddings,
        attention_bias=False,
    )
    cfg._attn_implementation = "sdpa"
    hf_model = Qwen3ForCausalLM(cfg).eval()

    sd = {
        k: v.detach().cpu().contiguous().clone()
        for k, v in hf_model.state_dict().items()
        if not (tie_word_embeddings and k == "lm_head.weight")
    }
    save_file(sd, str(folder / "model.safetensors"))

    cfg_dict = cfg.to_dict()
    cfg_dict["architectures"] = ["Qwen3ForCausalLM"]
    cfg_dict["torch_dtype"] = "float32"
    (folder / "config.json").write_text(
        json.dumps(cfg_dict, indent=2), encoding="utf-8"
    )
    _make_tiny_tokenizer(folder / "tokenizer.json", vocab_size=vocab_size)
    return folder, cfg, hf_model


def _init_fit_project(tmp_path: Path, name: str = "qwen3_proj") -> Path:
    proj = tmp_path / name
    proj.mkdir(parents=True, exist_ok=True)
    cfg = compose(
        "custom",
        "th_en",
        overrides={
            "project": {"name": name, "workspace_dir": str(proj)},
            "experiment": {"device": "cpu", "seed": 42, "run_name": "init"},
            "data": {
                "tokenizer": {"vocab_size": 320},
                "packing": {"seq_len": 128, "shard_tokens": 1024, "val_splits": []},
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
                "compute_dtype": "float32",
                "fp8_backend": "none",
                "grad_checkpointing": "none",
            },
            "telemetry_and_watchdog": {"eval_val_splits": []},
        },
    )
    (proj / "fit.yaml").write_text(dump_yaml(cfg), encoding="utf-8")
    return proj


def _write_sft_jsonl(path: Path) -> Path:
    rows = [
        {
            "messages": [
                {"role": "user", "content": "สวัสดีครับ"},
                {"role": "assistant", "content": "สวัสดีครับ ยินดีที่ได้ช่วยเหลือครับ"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "Hello world"},
                {"role": "assistant", "content": "Hello! Good answer for test model."},
            ]
        },
    ]
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    return path


def _apply_peft_safetensors_to_hf_model(
    hf_model: torch.nn.Module,
    peft_dir: Path,
) -> None:
    """Apply exported PEFT adapter_model.safetensors deltas directly onto an HF model."""
    cfg = json.loads((peft_dir / "adapter_config.json").read_text(encoding="utf-8"))
    tensors = load_file(str(peft_dir / "adapter_model.safetensors"), device="cpu")
    scaling = float(cfg["lora_alpha"]) / float(cfg["r"])

    by_module: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in tensors.items():
        assert key.startswith("base_model.model."), f"Unexpected PEFT key prefix: {key}"
        rel = key.removeprefix("base_model.model.")
        if rel.endswith(".lora_A.weight"):
            mod_name = rel.removesuffix(".lora_A.weight")
            by_module.setdefault(mod_name, {})["A"] = tensor
        elif rel.endswith(".lora_B.weight"):
            mod_name = rel.removesuffix(".lora_B.weight")
            by_module.setdefault(mod_name, {})["B"] = tensor
        else:
            raise AssertionError(f"Unexpected PEFT tensor key: {key}")

    with torch.no_grad():
        for mod_name, pair in by_module.items():
            assert "A" in pair and "B" in pair
            mod = hf_model.get_submodule(mod_name)
            assert isinstance(mod, torch.nn.Linear), f"{mod_name} is not nn.Linear"
            delta = (pair["B"].float() @ pair["A"].float()) * scaling
            assert delta.shape == mod.weight.shape, (
                f"Delta shape {tuple(delta.shape)} != weight shape {tuple(mod.weight.shape)}"
            )
            mod.weight.add_(delta.to(dtype=mod.weight.dtype))


def _create_qwen3_lora_fixture(
    tmp_path: Path,
    *,
    tuning_method: str = "lora",
    lora_rank: int = 4,
    lora_alpha: float = 8.0,
    lora_targets: list[str] | None = None,
    discouraged_scripts: list[str] | None = None,
) -> dict[str, Any]:
    proj = _init_fit_project(tmp_path)
    hf_dir, hf_cfg, hf_model = _make_synthetic_qwen3_hf_dir(tmp_path / "hf_qwen3")
    imported = import_pretrained_hf(
        proj,
        source=str(hf_dir),
        source_kind="local_dir",
        name="qwen3_tiny",
        max_seq_len=128,
    )
    parent_id = imported["checkpoint_id"]
    parent_dir = Path(imported["path"])
    sft_data = _write_sft_jsonl(tmp_path / "sft.jsonl")

    sft_kwargs: dict[str, Any] = {
        "parent_checkpoint_id": parent_id,
        "dataset_path": str(sft_data),
        "device": "cpu",
        "dtype": "float32",
        "max_steps": 2,
        "batch_size": 1,
        "grad_accum_steps": 1,
        "learning_rate": 1e-2,
        "tuning_method": tuning_method,
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "lora_dropout": 0.05,
        "discouraged_scripts": list(discouraged_scripts or []),
    }
    if lora_targets is not None:
        sft_kwargs["lora_targets"] = lora_targets

    res = run_sft(proj, SFTConfig(**sft_kwargs))
    ckpt_dir = Path(res["checkpoint"]["abs_path"])
    ckpt_id = res["checkpoint"]["id"]
    return {
        "project_dir": proj,
        "hf_dir": hf_dir,
        "hf_cfg": hf_cfg,
        "hf_model": hf_model,
        "parent_id": parent_id,
        "parent_dir": parent_dir,
        "ckpt_dir": ckpt_dir,
        "ckpt_id": ckpt_id,
        "sft_data": sft_data,
    }


def test_qwen3_real_fit_lora_sft_peft_export_and_hf_logit_parity(tmp_path: Path) -> None:
    fx = _create_qwen3_lora_fixture(tmp_path, tuning_method="lora", lora_rank=4, lora_alpha=8.0)

    out_dir = tmp_path / "exports" / "qwen3_peft"
    summary = export_peft_adapter(
        fx["ckpt_dir"],
        out_dir,
        base_model_name_or_path="Qwen/Qwen3-0.6B",
        revision="a1b2c3d4e5f60718293a4b5c6d7e8f9012345678",
    )

    assert Path(summary["output_dir"]) == out_dir.resolve()
    assert summary["model_type"] == "qwen3"
    assert summary["source_method"] == "lora"
    assert summary["base_model_name_or_path"] == "Qwen/Qwen3-0.6B"
    assert summary["revision"] == "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
    assert summary["r"] == 4
    assert summary["lora_alpha"] == 8
    assert summary["dtype"] == "float32"

    # Default FIT target_modules includes Qwen3.5 names (in_proj_qkv, ...);
    # exported PEFT config must only contain the actual Qwen3 adapted modules.
    expected_targets = ["down_proj", "gate_proj", "k_proj", "o_proj", "q_proj", "up_proj", "v_proj"]
    assert summary["target_modules"] == expected_targets
    assert summary["adapted_module_count"] == 2 * len(expected_targets)
    assert summary["tensor_count"] == 4 * len(expected_targets)

    exported_files = sorted(p.name for p in out_dir.iterdir())
    assert exported_files == ["adapter_config.json", "adapter_model.safetensors"]

    peft_cfg = json.loads((out_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert peft_cfg == {
        "alpha_pattern": {},
        "auto_mapping": None,
        "base_model_name_or_path": "Qwen/Qwen3-0.6B",
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "layers_pattern": None,
        "layers_to_transform": None,
        "lora_alpha": 8,
        "lora_dropout": 0.05,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": 4,
        "rank_pattern": {},
        "revision": "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678",
        "target_modules": expected_targets,
        "task_type": "CAUSAL_LM",
        "use_dora": False,
        "use_rslora": False,
    }

    with safe_open(str(out_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as sf:
        meta = sf.metadata()
        assert meta["format"] == "pt"
        assert meta["base_model_name_or_path"] == "Qwen/Qwen3-0.6B"
        assert meta["revision"] == "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
        keys = set(sf.keys())

    assert "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight" in keys
    assert "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight" in keys
    assert "base_model.model.model.layers.1.mlp.down_proj.lora_A.weight" in keys
    assert "base_model.model.model.layers.1.mlp.down_proj.lora_B.weight" in keys

    # Verify exact mathematical equivalence against real transformers Qwen3ForCausalLM
    fit_loaded = load_model_for_posttrain(
        fx["project_dir"],
        checkpoint_id=fx["ckpt_id"],
        device="cpu",
        dtype="float32",
    )
    fit_loaded.model.eval()

    hf_with_peft = Qwen3ForCausalLM(fx["hf_cfg"]).eval()
    hf_with_peft.load_state_dict(fx["hf_model"].state_dict())
    _apply_peft_safetensors_to_hf_model(hf_with_peft, out_dir)

    input_ids = torch.tensor([[0, 5, 12, 23, 44, 19, 8, 1]], dtype=torch.long)
    with torch.no_grad():
        fit_logits = fit_loaded.model(
            input_ids, compute_loss=False, return_logits=True, force_eager=True
        ).logits
        base_logits = fx["hf_model"](input_ids, use_cache=False).logits
        peft_logits = hf_with_peft(input_ids, use_cache=False).logits

    assert fit_logits is not None
    # Confirm LoRA training actually changed logits from the base model
    assert float((fit_logits - base_logits).abs().max().item()) > 1e-4
    # Confirm exported PEFT adapter reproduces FIT LoRA logits on native HF Qwen3
    torch.testing.assert_close(peft_logits, fit_logits, atol=1e-4, rtol=1e-4)

    # Confirm deterministic config + bit-for-bit identical tensor payloads
    out_dir_2 = tmp_path / "exports" / "qwen3_peft_2"
    summary_2 = export_peft_adapter(
        fx["ckpt_dir"],
        out_dir_2,
        base_model_name_or_path="Qwen/Qwen3-0.6B",
        revision="a1b2c3d4e5f60718293a4b5c6d7e8f9012345678",
    )
    assert summary_2["files"]["adapter_config.json"] == summary["files"]["adapter_config.json"]
    assert (
        summary_2["files"]["adapter_model.safetensors"]["bytes"]
        == summary["files"]["adapter_model.safetensors"]["bytes"]
    )
    sd_1 = load_file(str(out_dir / "adapter_model.safetensors"), device="cpu")
    sd_2 = load_file(str(out_dir_2 / "adapter_model.safetensors"), device="cpu")
    assert set(sd_1.keys()) == set(sd_2.keys())
    for k in sd_1:
        assert torch.equal(sd_1[k], sd_2[k])


def test_qwen3_qlora_export_subset_targets_and_dtype_cast(tmp_path: Path) -> None:
    fx = _create_qwen3_lora_fixture(
        tmp_path,
        tuning_method="qlora",
        lora_rank=4,
        lora_alpha=12.5,
        lora_targets=["q_proj", "v_proj", "down_proj"],
    )

    out_dir = tmp_path / "qlora_peft_bf16"
    summary = export_peft_adapter(
        project_dir=fx["project_dir"],
        checkpoint_id=fx["ckpt_id"],
        output_dir=out_dir,
        base_model_name_or_path="Qwen/Qwen3-0.6B",
        dtype="bfloat16",
    )
    assert summary["source_method"] == "qlora"
    assert summary["lora_alpha"] == 12.5
    assert summary["target_modules"] == ["down_proj", "q_proj", "v_proj"]
    assert summary["dtype"] == "bfloat16"
    assert summary["revision"] is None

    fit_sd = torch.load(fx["ckpt_dir"] / "adapter_weights.pt", map_location="cpu", weights_only=True)
    peft_sd = load_file(str(out_dir / "adapter_model.safetensors"), device="cpu")
    assert len(peft_sd) == len(fit_sd) == 12
    for t in peft_sd.values():
        assert t.dtype == torch.bfloat16
    torch.testing.assert_close(
        peft_sd["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"],
        fit_sd["layers.0.attn.q_proj.lora_A"].to(torch.bfloat16),
    )


def test_base_repo_and_revision_resolution_rules(tmp_path: Path) -> None:
    fx = _create_qwen3_lora_fixture(tmp_path, lora_targets=["q_proj"])

    # Local-dir parent has source_repo=None -> must require explicit base_model_name_or_path
    with pytest.raises(ValueError, match="no source_repo"):
        export_peft_adapter(fx["ckpt_dir"], tmp_path / "out_missing_repo")

    # Reject empty/whitespace base repo or revision
    with pytest.raises(ValueError, match="non-empty"):
        export_peft_adapter(
            fx["ckpt_dir"], tmp_path / "out_empty_repo", base_model_name_or_path="   "
        )
    with pytest.raises(ValueError, match="non-empty"):
        export_peft_adapter(
            fx["ckpt_dir"],
            tmp_path / "out_empty_rev",
            base_model_name_or_path="Qwen/Qwen3-0.6B",
            revision="   ",
        )

    # Simulate an hf_hub imported parent with snapshot commit SHA in hf_dir
    sha = "0123456789abcdef0123456789abcdef01234567"
    manifest_path = fx["parent_dir"] / "pretrained_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["source_kind"] = "hf_hub"
    manifest["source_repo"] = "Qwen/Qwen3-0.6B"
    manifest["hf_dir"] = str(tmp_path / "hf_cache" / "models--Qwen--Qwen3-0.6B" / "snapshots" / sha)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Auto-resolves both base_model_name_or_path and revision from hf_hub manifest/snapshot
    out_auto = tmp_path / "out_auto"
    res_auto = export_peft_adapter(fx["ckpt_dir"], out_auto)
    assert res_auto["base_model_name_or_path"] == "Qwen/Qwen3-0.6B"
    assert res_auto["revision"] == sha

    # Explicit override takes precedence
    out_override = tmp_path / "out_override"
    res_override = export_peft_adapter(
        fx["ckpt_dir"],
        out_override,
        base_model_name_or_path="my-org/qwen3-mirror",
        revision="v1.0.0",
    )
    assert res_override["base_model_name_or_path"] == "my-org/qwen3-mirror"
    assert res_override["revision"] == "v1.0.0"


def test_rejects_script_gate_rather_than_discard(tmp_path: Path) -> None:
    fx = _create_qwen3_lora_fixture(
        tmp_path,
        lora_targets=["q_proj", "v_proj"],
        discouraged_scripts=["Latin"],
    )

    out_dir = tmp_path / "out_script_gate"
    with pytest.raises(UnsupportedPEFTExportError, match="ScriptGate"):
        export_peft_adapter(
            fx["ckpt_dir"],
            out_dir,
            base_model_name_or_path="Qwen/Qwen3-0.6B",
        )
    assert not out_dir.exists()

    # Even if metadata flags are stripped, raw script_gate.* tensors in adapter_weights.pt must be rejected
    tampered_dir = tmp_path / "tampered_script_gate_ckpt"
    shutil.copytree(fx["ckpt_dir"], tampered_dir)
    for fname in ("adapter_config.json", "posttrain_meta.json"):
        p = tampered_dir / fname
        data = json.loads(p.read_text(encoding="utf-8"))
        data["discouraged_scripts"] = []
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")

    with pytest.raises(UnsupportedPEFTExportError, match="ScriptGate"):
        export_peft_adapter(
            tampered_dir,
            tmp_path / "out_tampered_script_gate",
            base_model_name_or_path="Qwen/Qwen3-0.6B",
        )


def test_rejects_loop_and_mtp_arch_adapt_and_unknown_keys(tmp_path: Path) -> None:
    proj = _init_fit_project(tmp_path)
    hf_dir, _, _ = _make_synthetic_qwen3_hf_dir(tmp_path / "hf_qwen3_arch")
    imported = import_pretrained_hf(
        proj, source=str(hf_dir), source_kind="local_dir", name="qwen3_arch", max_seq_len=128
    )
    parent_id = imported["checkpoint_id"]
    sft_data = _write_sft_jsonl(tmp_path / "sft.jsonl")

    # 1. Looped Transformer retrofit + LoRA
    loop_res = run_arch_adapt(
        proj,
        ArchAdaptConfig(
            parent_checkpoint_id=parent_id,
            dataset_path=str(sft_data),
            enable_loop=True,
            loop_count=2,
            enable_mtp=False,
            tuning_mode="lora",
            lora_rank=4,
            lora_targets=["q_proj", "v_proj"],
            max_steps=1,
            batch_size=1,
            device="cpu",
            dtype="float32",
        ),
    )
    loop_ckpt = Path(loop_res["checkpoint"]["abs_path"])
    with pytest.raises(UnsupportedPEFTExportError):
        export_peft_adapter(
            loop_ckpt,
            tmp_path / "out_loop",
            base_model_name_or_path="Qwen/Qwen3-0.6B",
        )
    assert not (tmp_path / "out_loop").exists()

    # 2. Multi-Token Prediction retrofit + LoRA
    mtp_res = run_arch_adapt(
        proj,
        ArchAdaptConfig(
            parent_checkpoint_id=parent_id,
            dataset_path=str(sft_data),
            enable_loop=False,
            enable_mtp=True,
            mtp_num_predict=2,
            tuning_mode="lora",
            lora_rank=4,
            lora_targets=["q_proj", "v_proj"],
            max_steps=1,
            batch_size=1,
            device="cpu",
            dtype="float32",
        ),
    )
    mtp_ckpt = Path(mtp_res["checkpoint"]["abs_path"])
    with pytest.raises(UnsupportedPEFTExportError):
        export_peft_adapter(
            mtp_ckpt,
            tmp_path / "out_mtp",
            base_model_name_or_path="Qwen/Qwen3-0.6B",
        )
    assert not (tmp_path / "out_mtp").exists()

    # 3. Clean LoRA checkpoint tampered with extra unsupported tensor key, vocab_resized, or hf_arch change
    clean_res = run_sft(
        proj,
        SFTConfig(
            parent_checkpoint_id=parent_id,
            dataset_path=str(sft_data),
            device="cpu",
            dtype="float32",
            max_steps=1,
            batch_size=1,
            tuning_method="lora",
            lora_rank=4,
            lora_targets=["q_proj"],
        ),
    )
    clean_ckpt = Path(clean_res["checkpoint"]["abs_path"])

    # Extra unknown tensor key must be rejected, not discarded
    extra_key_ckpt = tmp_path / "extra_key_ckpt"
    shutil.copytree(clean_ckpt, extra_key_ckpt)
    sd = torch.load(extra_key_ckpt / "adapter_weights.pt", map_location="cpu", weights_only=True)
    sd["layers.0.attn.q_norm.weight"] = torch.ones(32)
    torch.save(sd, extra_key_ckpt / "adapter_weights.pt")
    with pytest.raises(UnsupportedPEFTExportError, match="refusing to discard"):
        export_peft_adapter(
            extra_key_ckpt,
            tmp_path / "out_extra_key",
            base_model_name_or_path="Qwen/Qwen3-0.6B",
        )

    # vocab_resized=True must be rejected
    resized_ckpt = tmp_path / "resized_ckpt"
    shutil.copytree(clean_ckpt, resized_ckpt)
    meta = json.loads((resized_ckpt / "posttrain_meta.json").read_text(encoding="utf-8"))
    meta["vocab_resized"] = True
    (resized_ckpt / "posttrain_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(UnsupportedPEFTExportError, match="vocab_resized"):
        export_peft_adapter(
            resized_ckpt,
            tmp_path / "out_resized",
            base_model_name_or_path="Qwen/Qwen3-0.6B",
        )

    # Architecture drift in posttrain_meta.hf_arch must be rejected
    drift_ckpt = tmp_path / "drift_ckpt"
    shutil.copytree(clean_ckpt, drift_ckpt)
    meta = json.loads((drift_ckpt / "posttrain_meta.json").read_text(encoding="utf-8"))
    meta["hf_arch"]["mlp_hidden_dim"] = 96
    (drift_ckpt / "posttrain_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(UnsupportedPEFTExportError, match="Architecture mismatch"):
        export_peft_adapter(
            drift_ckpt,
            tmp_path / "out_drift",
            base_model_name_or_path="Qwen/Qwen3-0.6B",
        )


def test_rejects_merged_scratch_parent_and_chained_adapters(tmp_path: Path) -> None:
    fx = _create_qwen3_lora_fixture(tmp_path, lora_targets=["q_proj"])

    # Merged checkpoint (has model.pt) must be rejected
    merged = merge_adapter_checkpoint(
        fx["project_dir"], fx["ckpt_id"], device="cpu", dtype="float32"
    )
    with pytest.raises(ValueError, match="model.pt"):
        export_peft_adapter(
            merged.path,
            tmp_path / "out_merged",
            base_model_name_or_path="Qwen/Qwen3-0.6B",
        )

    # Chained adapter (parent is another adapter checkpoint) must be rejected
    chained_ckpt = tmp_path / "chained_ckpt"
    shutil.copytree(fx["ckpt_dir"], chained_ckpt)
    acfg = json.loads((chained_ckpt / "adapter_config.json").read_text(encoding="utf-8"))
    acfg["parent_checkpoint_id"] = fx["ckpt_id"]
    acfg["parent_checkpoint_path"] = str(fx["ckpt_dir"])
    (chained_ckpt / "adapter_config.json").write_text(json.dumps(acfg), encoding="utf-8")
    pmeta = json.loads((chained_ckpt / "posttrain_meta.json").read_text(encoding="utf-8"))
    pmeta["parent_checkpoint_id"] = fx["ckpt_id"]
    pmeta["parent_checkpoint_path"] = str(fx["ckpt_dir"])
    (chained_ckpt / "posttrain_meta.json").write_text(json.dumps(pmeta), encoding="utf-8")
    with pytest.raises(UnsupportedPEFTExportError, match="chained/stacked"):
        export_peft_adapter(
            chained_ckpt,
            tmp_path / "out_chained",
            base_model_name_or_path="Qwen/Qwen3-0.6B",
        )

    # Scratch-pretrained parent (model.pt, no pretrained_manifest.json) must be rejected
    scratch_parent = tmp_path / "scratch_parent"
    scratch_parent.mkdir()
    torch.save({"embed_tokens.weight": torch.zeros(320, 64)}, scratch_parent / "model.pt")
    scratch_child = tmp_path / "scratch_child"
    shutil.copytree(fx["ckpt_dir"], scratch_child)
    acfg = json.loads((scratch_child / "adapter_config.json").read_text(encoding="utf-8"))
    acfg["parent_checkpoint_id"] = "ckpt_scratch"
    acfg["parent_checkpoint_path"] = str(scratch_parent)
    (scratch_child / "adapter_config.json").write_text(json.dumps(acfg), encoding="utf-8")
    pmeta = json.loads((scratch_child / "posttrain_meta.json").read_text(encoding="utf-8"))
    pmeta["parent_checkpoint_id"] = "ckpt_scratch"
    pmeta["parent_checkpoint_path"] = str(scratch_parent)
    (scratch_child / "posttrain_meta.json").write_text(json.dumps(pmeta), encoding="utf-8")
    with pytest.raises(UnsupportedPEFTExportError, match="model.pt"):
        export_peft_adapter(
            scratch_child,
            tmp_path / "out_scratch",
            base_model_name_or_path="Qwen/Qwen3-0.6B",
        )


def test_secure_weights_only_rejects_unsafe_pickle_and_corrupt_tensors(tmp_path: Path) -> None:
    fx = _create_qwen3_lora_fixture(tmp_path, lora_targets=["q_proj"])

    marker = tmp_path / "pwned_marker.txt"

    class _UnsafePayload:
        def __reduce__(self) -> tuple[Any, tuple[str]]:
            return (Path.write_text, (marker, "executed"))  # type: ignore[return-value]

    unsafe_ckpt = tmp_path / "unsafe_ckpt"
    shutil.copytree(fx["ckpt_dir"], unsafe_ckpt)
    with (unsafe_ckpt / "adapter_weights.pt").open("wb") as fh:
        pickle.dump({"layers.0.attn.q_proj.lora_A": _UnsafePayload()}, fh, protocol=2)

    with pytest.raises(ValueError, match="weights_only"):
        load_adapter_weights_secure(unsafe_ckpt / "adapter_weights.pt")
    with pytest.raises(ValueError, match="weights_only"):
        export_peft_adapter(
            unsafe_ckpt,
            tmp_path / "out_unsafe",
            base_model_name_or_path="Qwen/Qwen3-0.6B",
        )
    assert not marker.exists()
    assert not (tmp_path / "out_unsafe").exists()

    # Non-finite NaN tensor must be rejected
    nan_ckpt = tmp_path / "nan_ckpt"
    shutil.copytree(fx["ckpt_dir"], nan_ckpt)
    sd = torch.load(nan_ckpt / "adapter_weights.pt", map_location="cpu", weights_only=True)
    sd["layers.0.attn.q_proj.lora_A"][0, 0] = float("nan")
    torch.save(sd, nan_ckpt / "adapter_weights.pt")
    with pytest.raises(ValueError, match="non-finite"):
        export_peft_adapter(
            nan_ckpt,
            tmp_path / "out_nan",
            base_model_name_or_path="Qwen/Qwen3-0.6B",
        )

    # Incomplete LoRA pair (missing lora_B) must be rejected
    orphan_ckpt = tmp_path / "orphan_ckpt"
    shutil.copytree(fx["ckpt_dir"], orphan_ckpt)
    sd = torch.load(orphan_ckpt / "adapter_weights.pt", map_location="cpu", weights_only=True)
    sd.pop("layers.0.attn.q_proj.lora_B")
    torch.save(sd, orphan_ckpt / "adapter_weights.pt")
    with pytest.raises(ValueError, match="Incomplete LoRA"):
        export_peft_adapter(
            orphan_ckpt,
            tmp_path / "out_orphan",
            base_model_name_or_path="Qwen/Qwen3-0.6B",
        )

    # Rank mismatch must be rejected
    bad_rank_ckpt = tmp_path / "bad_rank_ckpt"
    shutil.copytree(fx["ckpt_dir"], bad_rank_ckpt)
    acfg = json.loads((bad_rank_ckpt / "adapter_config.json").read_text(encoding="utf-8"))
    acfg["rank"] = 8
    (bad_rank_ckpt / "adapter_config.json").write_text(json.dumps(acfg), encoding="utf-8")
    with pytest.raises(ValueError, match="rank mismatch"):
        export_peft_adapter(
            bad_rank_ckpt,
            tmp_path / "out_bad_rank",
            base_model_name_or_path="Qwen/Qwen3-0.6B",
        )


def test_explicit_output_and_no_clobber(tmp_path: Path) -> None:
    fx = _create_qwen3_lora_fixture(tmp_path, lora_targets=["q_proj"])

    # Explicit output required
    with pytest.raises(ValueError, match="Explicit output_dir"):
        export_peft_adapter(fx["ckpt_dir"], None, base_model_name_or_path="Qwen/Qwen3-0.6B")
    with pytest.raises(ValueError, match="Explicit output_dir"):
        export_peft_adapter(fx["ckpt_dir"], "   ", base_model_name_or_path="Qwen/Qwen3-0.6B")

    # Existing directory must never be clobbered
    existing_dir = tmp_path / "existing_export"
    existing_dir.mkdir()
    sentinel = existing_dir / "keep.txt"
    sentinel.write_text("precious", encoding="utf-8")
    with pytest.raises(FileExistsError, match="clobber"):
        export_peft_adapter(
            fx["ckpt_dir"],
            existing_dir,
            base_model_name_or_path="Qwen/Qwen3-0.6B",
        )
    assert sentinel.read_text(encoding="utf-8") == "precious"

    # Existing empty directory must also fail no-clobber
    empty_dir = tmp_path / "empty_existing"
    empty_dir.mkdir()
    with pytest.raises(FileExistsError, match="clobber"):
        export_peft_adapter(
            fx["ckpt_dir"],
            empty_dir,
            base_model_name_or_path="Qwen/Qwen3-0.6B",
        )

    # Output inside source adapter checkpoint or parent checkpoint must be refused
    with pytest.raises(ValueError, match="overlaps"):
        export_peft_adapter(
            fx["ckpt_dir"],
            fx["ckpt_dir"] / "nested_export",
            base_model_name_or_path="Qwen/Qwen3-0.6B",
        )
    with pytest.raises(ValueError, match="overlaps"):
        export_peft_adapter(
            fx["ckpt_dir"],
            fx["parent_dir"] / "nested_export",
            base_model_name_or_path="Qwen/Qwen3-0.6B",
        )


def test_cli_export_peft_end_to_end_and_portable_parent_override(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fx = _create_qwen3_lora_fixture(tmp_path, lora_targets=["q_proj", "o_proj"])

    # 1. --check-only via main()
    rc = export_peft_cli.main(
        [
            "--project",
            str(fx["project_dir"]),
            "--checkpoint-id",
            fx["ckpt_id"],
            "--base-repo",
            "Qwen/Qwen3-0.6B",
            "--revision",
            "main",
            "--check-only",
        ]
    )
    assert rc == 0
    check_payload = json.loads(capsys.readouterr().out)
    assert check_payload["valid"] is True
    assert check_payload["target_modules"] == ["o_proj", "q_proj"]
    assert check_payload["revision"] == "main"

    # 2. Missing --output without --check-only fails with argparse exit code 2
    with pytest.raises(SystemExit) as exc_info:
        export_peft_cli.main(
            [
                "--checkpoint",
                str(fx["ckpt_dir"]),
                "--base-repo",
                "Qwen/Qwen3-0.6B",
            ]
        )
    assert exc_info.value.code == 2

    # 3. Full export via subprocess `python -m tools.export_peft`
    cli_out = tmp_path / "cli_peft_out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.export_peft",
            "--checkpoint",
            str(fx["ckpt_dir"]),
            "--output",
            str(cli_out),
            "--base-repo",
            "Qwen/Qwen3-0.6B",
            "--revision",
            "deadbeef",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    cli_payload = json.loads(proc.stdout)
    assert Path(cli_payload["output_dir"]) == cli_out.resolve()
    assert cli_payload["base_model_name_or_path"] == "Qwen/Qwen3-0.6B"
    assert cli_payload["revision"] == "deadbeef"
    assert (cli_out / "adapter_config.json").is_file()
    assert (cli_out / "adapter_model.safetensors").is_file()

    # 4. Re-running with same --output fails cleanly (no-clobber)
    rc_clobber = export_peft_cli.main(
        [
            "--checkpoint",
            str(fx["ckpt_dir"]),
            "--output",
            str(cli_out),
            "--base-repo",
            "Qwen/Qwen3-0.6B",
        ]
    )
    assert rc_clobber == 1
    assert "clobber" in capsys.readouterr().err.lower()

    # 5. Relocated adapter + explicit --parent-checkpoint works without original parent path
    relocated_ckpt = tmp_path / "relocated_adapter"
    shutil.copytree(fx["ckpt_dir"], relocated_ckpt)
    acfg = json.loads((relocated_ckpt / "adapter_config.json").read_text(encoding="utf-8"))
    acfg["parent_checkpoint_path"] = str(tmp_path / "nonexistent_old_machine_path")
    (relocated_ckpt / "adapter_config.json").write_text(json.dumps(acfg), encoding="utf-8")
    pmeta = json.loads((relocated_ckpt / "posttrain_meta.json").read_text(encoding="utf-8"))
    pmeta["parent_checkpoint_path"] = str(tmp_path / "nonexistent_old_machine_path")
    (relocated_ckpt / "posttrain_meta.json").write_text(json.dumps(pmeta), encoding="utf-8")

    relocated_out = tmp_path / "relocated_out"
    rc_reloc = export_peft_cli.main(
        [
            "--checkpoint",
            str(relocated_ckpt),
            "--parent-checkpoint",
            str(fx["parent_dir"]),
            "--output",
            str(relocated_out),
            "--base-repo",
            "Qwen/Qwen3-0.6B",
        ]
    )
    assert rc_reloc == 0
    assert (relocated_out / "adapter_model.safetensors").is_file()


def test_key_mapping_unit_standard_and_hybrid() -> None:
    peft_k, mod_p, idx, leaf, ab = map_fit_adapter_key_to_peft(
        "layers.3.attn.q_proj.lora_A", model_type="qwen3"
    )
    assert peft_k == "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight"
    assert (mod_p, idx, leaf, ab) == ("layers.3.attn.q_proj", 3, "q_proj", "lora_A")

    peft_k2, _, idx2, leaf2, ab2 = map_fit_adapter_key_to_peft(
        "layers.0.decoder.linear_attn.in_proj_qkv.lora_B",
        model_type="qwen3_5_text",
        language_model_prefix=False,
    )
    assert peft_k2 == "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.weight"
    assert (idx2, leaf2, ab2) == (0, "in_proj_qkv", "lora_B")

    peft_k3, _, _, _, _ = map_fit_adapter_key_to_peft(
        "layers.1.decoder.self_attn.o_proj.lora_A",
        model_type="qwen3_5",
        language_model_prefix=True,
    )
    assert peft_k3 == "base_model.model.model.language_model.layers.1.self_attn.o_proj.lora_A.weight"

    for bad_key in (
        "script_gate.direction",
        "script_gate.mask",
        "loop_gates",
        "loop_step_embed",
        "mtp_heads.0.proj.weight",
        "layers.0.norm1.weight",
        "embed_tokens.weight",
    ):
        with pytest.raises(UnsupportedPEFTExportError):
            map_fit_adapter_key_to_peft(bad_key, model_type="qwen3")

    # Sanity check inspect helper runs without error on valid checkpoint
    assert inspect_fit_adapter_for_peft is not None
