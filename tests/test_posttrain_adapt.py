"""Tests for pretrained HF import (Llama/Qwen2/Qwen3/sharded), QLoRA/LoRA, QAT, and pruning."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file
from test_posttrain_core import _create_tiny_project
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from fit.posttrain.checkpoints import load_model_for_posttrain, merge_adapter_checkpoint
from fit.posttrain.dpo import DPOConfig, run_dpo
from fit.posttrain.pretrained import import_pretrained_hf, inspect_hf_model_dir
from fit.posttrain.pruning import PruneConfig, run_prune
from fit.posttrain.qat import QATConfig, fake_quantize_act_ste, fake_quantize_weight_ste, run_qat
from fit.posttrain.qlora import NF4Linear, merge_lora_weights
from fit.posttrain.sft import SFTConfig, run_sft
from fit.server.app import create_app


def _make_byte_tokenizer(path: Path, vocab_size: int = 320) -> Path:
    tok = Tokenizer(BPE(unk_token="<|unk|>"))
    tok.decoder = ByteDecoder()
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.train_from_iterator(
        ["hello world สวัสดีครับ"],
        trainer=BpeTrainer(
            vocab_size=vocab_size,
            initial_alphabet=ByteLevel.alphabet(),
            special_tokens=["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>"],
        ),
    )
    tok.save(str(path))
    return path


def _make_synthetic_hf_model(
    folder: Path,
    *,
    model_type: str = "llama",
    vocab_size: int = 320,
    d_model: int = 64,
    n_layers: int = 4,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    head_dim: int | None = None,
    mlp_hidden_dim: int = 128,
    attention_bias: bool = False,
    qk_norm: bool = False,
    rope_theta: float = 500000.0,
    tie_embeddings: bool = True,
    sharded: bool = False,
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    hd = head_dim if head_dim is not None else d_model // n_heads
    q_dim = n_heads * hd
    kv_dim = n_kv_heads * hd
    torch.manual_seed(42)

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(vocab_size, d_model) * 0.02,
        "model.norm.weight": torch.ones(d_model),
    }
    if not tie_embeddings:
        tensors["lm_head.weight"] = torch.randn(vocab_size, d_model) * 0.02

    for i in range(n_layers):
        p = f"model.layers.{i}."
        tensors[f"{p}input_layernorm.weight"] = torch.ones(d_model)
        tensors[f"{p}post_attention_layernorm.weight"] = torch.ones(d_model)
        tensors[f"{p}self_attn.q_proj.weight"] = torch.randn(q_dim, d_model) * 0.02
        tensors[f"{p}self_attn.k_proj.weight"] = torch.randn(kv_dim, d_model) * 0.02
        tensors[f"{p}self_attn.v_proj.weight"] = torch.randn(kv_dim, d_model) * 0.02
        tensors[f"{p}self_attn.o_proj.weight"] = torch.randn(d_model, q_dim) * 0.02
        if attention_bias:
            tensors[f"{p}self_attn.q_proj.bias"] = torch.zeros(q_dim)
            tensors[f"{p}self_attn.k_proj.bias"] = torch.zeros(kv_dim)
            tensors[f"{p}self_attn.v_proj.bias"] = torch.zeros(kv_dim)
        if qk_norm:
            tensors[f"{p}self_attn.q_norm.weight"] = torch.ones(hd)
            tensors[f"{p}self_attn.k_norm.weight"] = torch.ones(hd)
        tensors[f"{p}mlp.gate_proj.weight"] = torch.randn(mlp_hidden_dim, d_model) * 0.02
        tensors[f"{p}mlp.up_proj.weight"] = torch.randn(mlp_hidden_dim, d_model) * 0.02
        tensors[f"{p}mlp.down_proj.weight"] = torch.randn(d_model, mlp_hidden_dim) * 0.02

    hf_cfg = {
        "model_type": model_type,
        "architectures": [
            "Qwen2ForCausalLM"
            if model_type == "qwen2"
            else "Qwen3ForCausalLM"
            if model_type == "qwen3"
            else "LlamaForCausalLM"
        ],
        "vocab_size": vocab_size,
        "hidden_size": d_model,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": hd,
        "intermediate_size": mlp_hidden_dim,
        "rms_norm_eps": 1e-6,
        "rope_theta": rope_theta,
        "tie_word_embeddings": tie_embeddings,
        "attention_bias": attention_bias,
        "max_position_embeddings": 256,
        "torch_dtype": "float32",
    }
    (folder / "config.json").write_text(json.dumps(hf_cfg), encoding="utf-8")
    _make_byte_tokenizer(folder / "tokenizer.json", vocab_size=vocab_size)

    if sharded:
        keys = sorted(tensors.keys())
        mid = len(keys) // 2
        s1 = {k: tensors[k] for k in keys[:mid]}
        s2 = {k: tensors[k] for k in keys[mid:]}
        save_file(s1, str(folder / "model-00001-of-00002.safetensors"))
        save_file(s2, str(folder / "model-00002-of-00002.safetensors"))
        weight_map = {k: "model-00001-of-00002.safetensors" for k in s1}
        weight_map.update({k: "model-00002-of-00002.safetensors" for k in s2})
        (folder / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
        )
    else:
        save_file(tensors, str(folder / "model.safetensors"))
    return folder


def _write_sft_jsonl(path: Path, n: int = 4) -> Path:
    rows = [
        {
            "messages": [
                {"role": "user", "content": f"Question {i}: hello"},
                {"role": "assistant", "content": f"Answer {i}: world"},
            ]
        }
        for i in range(n)
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _write_dpo_jsonl(path: Path) -> Path:
    rows = [
        {
            "messages": [{"role": "user", "content": "Say hi"}],
            "chosen": "Hello! Nice to meet you.",
            "rejected": "no",
        },
        {
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "chosen": "2+2 equals 4.",
            "rejected": "potato",
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_nf4_quantization_memory_and_error() -> None:
    torch.manual_seed(0)
    lin = torch.nn.Linear(256, 512, bias=True)
    nf4 = NF4Linear.from_linear(lin, blocksize=64, absmax_dtype=torch.bfloat16)
    bf16_bytes = lin.weight.numel() * 2
    assert nf4.storage_bytes() < bf16_bytes * 0.4  # >2.5x–4x smaller than BF16
    deq = nf4.dequantize(dtype=torch.float32)
    rel_err = float((deq - lin.weight.detach().float()).norm() / lin.weight.detach().float().norm())
    assert rel_err < 0.12
    x = torch.randn(2, 8, 256)
    out = nf4(x)
    assert out.shape == (2, 8, 512) and torch.isfinite(out).all()


@pytest.mark.parametrize(
    "spec",
    [
        {"model_type": "llama", "sharded": False},
        {
            "model_type": "qwen2",
            "attention_bias": True,
            "rope_theta": 1_000_000.0,
            "sharded": True,
        },
        {
            "model_type": "qwen3",
            "d_model": 64,
            "n_heads": 4,
            "n_kv_heads": 2,
            "head_dim": 32,  # n_heads * head_dim (128) != d_model (64)
            "qk_norm": True,
            "rope_theta": 1_000_000.0,
            "sharded": False,
        },
    ],
)
def test_import_pretrained_hf_variants(tmp_path: Path, spec: dict) -> None:
    proj, _, _ = _create_tiny_project(tmp_path)
    hf_dir = _make_synthetic_hf_model(tmp_path / f"hf_{spec['model_type']}", **spec)
    info = inspect_hf_model_dir(hf_dir)
    assert info["model_type"] == spec["model_type"]
    imported = import_pretrained_hf(
        proj, source=str(hf_dir), source_kind="local_dir", max_seq_len=128
    )
    ckpt_id = imported["checkpoint_id"]
    loaded = load_model_for_posttrain(proj, checkpoint_id=ckpt_id, device="cpu", dtype="float32")
    x = torch.randint(0, 300, (1, 16))
    out = loaded.model(x, compute_loss=False, return_logits=True)
    assert out.logits is not None and out.logits.shape == (1, 16, 320)
    assert torch.isfinite(out.logits).all()


def test_qlora_lora_sft_merge_and_dpo(tmp_path: Path) -> None:
    proj, _, _ = _create_tiny_project(tmp_path)
    hf_dir = _make_synthetic_hf_model(
        tmp_path / "hf_qwen2_tune",
        model_type="qwen2",
        attention_bias=True,
        rope_theta=1_000_000.0,
    )
    imported = import_pretrained_hf(
        proj, source=str(hf_dir), source_kind="local_dir", max_seq_len=128
    )
    parent_id = imported["checkpoint_id"]
    sft_data = _write_sft_jsonl(tmp_path / "sft.jsonl")

    # QLoRA SFT (adapter-only save)
    res_q = run_sft(
        proj,
        SFTConfig(
            parent_checkpoint_id=parent_id,
            dataset_path=str(sft_data),
            device="cpu",
            dtype="float32",
            max_steps=3,
            batch_size=1,
            grad_accum_steps=1,
            learning_rate=5e-4,
            tuning_method="qlora",
            lora_rank=8,
            lora_alpha=16.0,
        ),
    )
    assert res_q["stage"] == "qlora"
    assert res_q["adapter_stats"]["trainable_params"] < res_q["adapter_stats"]["total_params"]
    adapter_ckpt_id = res_q["checkpoint"]["id"]
    adapter_dir = Path(res_q["checkpoint"]["abs_path"])
    assert (adapter_dir / "adapter_weights.pt").is_file()
    assert not (adapter_dir / "model.pt").is_file()

    # Reload adapter checkpoint and merge — verify logits match closely
    loaded_adapter = load_model_for_posttrain(
        proj, checkpoint_id=adapter_ckpt_id, device="cpu", dtype="float32"
    )
    loaded_adapter.model.eval()
    x = torch.randint(0, 300, (1, 12))
    with torch.no_grad():
        logits_before = loaded_adapter.model(x, compute_loss=False, return_logits=True).logits
    merged_info = merge_adapter_checkpoint(proj, adapter_ckpt_id, device="cpu", dtype="float32")
    loaded_merged = load_model_for_posttrain(
        proj, checkpoint_id=merged_info.id, device="cpu", dtype="float32"
    )
    loaded_merged.model.eval()
    with torch.no_grad():
        logits_after = loaded_merged.model(x, compute_loss=False, return_logits=True).logits
    assert torch.allclose(logits_before, logits_after, atol=1e-4, rtol=1e-4)

    # LoRA DPO (zero-extra-VRAM self-reference)
    dpo_data = _write_dpo_jsonl(tmp_path / "dpo.jsonl")
    res_dpo = run_dpo(
        proj,
        DPOConfig(
            parent_checkpoint_id=parent_id,
            dataset_path=str(dpo_data),
            device="cpu",
            dtype="float32",
            max_steps=2,
            batch_size=1,
            grad_accum_steps=1,
            learning_rate=5e-4,
            tuning_method="lora",
            lora_rank=4,
            lora_alpha=8.0,
        ),
    )
    assert res_dpo["steps_completed"] == 2
    assert res_dpo["checkpoint"] is not None

    # Sanity check direct merge_lora_weights helper
    lora_count = merge_lora_weights(loaded_adapter.model)
    assert lora_count > 0


def test_qat_and_ste_gradient_flow(tmp_path: Path) -> None:
    w = torch.randn(32, 64, requires_grad=True)
    wq = fake_quantize_weight_ste(w, bits=4, group_size=32)
    wq.sum().backward()
    assert w.grad is not None and torch.allclose(w.grad, torch.ones_like(w))

    x = torch.randn(2, 64, requires_grad=True)
    xq = fake_quantize_act_ste(x, bits=8)
    xq.sum().backward()
    assert x.grad is not None and torch.allclose(x.grad, torch.ones_like(x))

    proj, parent_dir, _ = _create_tiny_project(tmp_path)
    sft_data = _write_sft_jsonl(tmp_path / "qat_sft.jsonl")
    for scheme in ("w4a16", "w8a8"):
        res = run_qat(
            proj,
            QATConfig(
                parent_checkpoint_path=str(parent_dir),
                dataset_path=str(sft_data),
                scheme=scheme,
                group_size=32,
                use_lora=(scheme == "w4a16"),
                lora_rank=4,
                batch_size=1,
                max_steps=2,
                device="cpu",
                dtype="float32",
            ),
        )
        assert res["status"] == "completed"
        assert res["stage"] == "qat"
        assert (Path(res["checkpoint"]["abs_path"]) / "qat_meta.json").is_file()


@pytest.mark.parametrize(
    ("method", "extra"),
    [
        ("magnitude", {"sparsity": 0.4, "pattern_2_4": False}),
        ("wanda", {"sparsity": 0.5, "pattern_2_4": True}),
        ("structured_depth", {"drop_layers": 1}),
        ("structured_width", {"width_keep_ratio": 0.5}),
    ],
)
def test_pruning_methods(tmp_path: Path, method: str, extra: dict) -> None:
    proj, _, _ = _create_tiny_project(tmp_path)
    hf_dir = _make_synthetic_hf_model(
        tmp_path / f"hf_prune_{method}", model_type="llama", n_layers=4, mlp_hidden_dim=128
    )
    imported = import_pretrained_hf(
        proj, source=str(hf_dir), source_kind="local_dir", max_seq_len=128
    )
    res = run_prune(
        proj,
        PruneConfig(
            parent_checkpoint_id=imported["checkpoint_id"],
            method=method,
            device="cpu",
            dtype="float32",
            calibration_samples=2,
            max_seq_len=64,
            **extra,
        ),
    )
    assert res["status"] == "completed"
    report = res["report"]
    if method == "magnitude":
        assert report["zero_fraction"] >= 0.35
    elif method == "wanda":
        assert 0.48 <= report["zero_fraction"] <= 0.52
    elif method == "structured_depth":
        assert report["layers_after"] == 3
        assert report["params_after"] < report["params_before"]
    elif method == "structured_width":
        assert report["mlp_hidden_after"] < report["mlp_hidden_before"]
        assert report["mlp_hidden_after"] % 16 == 0

    pruned_loaded = load_model_for_posttrain(
        proj, checkpoint_id=res["checkpoint"]["id"], device="cpu", dtype="float32"
    )
    out = pruned_loaded.model(torch.randint(0, 300, (1, 8)), compute_loss=False, return_logits=True)
    assert out.logits is not None and torch.isfinite(out.logits).all()


def test_posttrain_adapt_api_and_provider_info(tmp_path: Path, monkeypatch) -> None:
    proj, _, _ = _create_tiny_project(tmp_path)
    hf_dir = _make_synthetic_hf_model(tmp_path / "hf_api_test", model_type="qwen2", attention_bias=True)
    client = TestClient(create_app(project_dir=proj, projects_root=tmp_path))

    cat = client.get("/api/posttrain/pretrained/catalog")
    assert cat.status_code == 200
    assert any("openthaigpt" in m["repo_id"].lower() for m in cat.json()["models"])

    imp = client.post(
        "/api/posttrain/pretrained/import",
        json={"source": str(hf_dir), "source_kind": "local_dir", "async_job": False},
    )
    assert imp.status_code == 200, imp.text
    ckpt_id = imp.json()["result"]["checkpoint_id"]

    pr = client.post(
        "/api/posttrain/prune/launch",
        json={"parent_checkpoint_id": ckpt_id, "method": "magnitude", "sparsity": 0.3, "device": "cpu", "dtype": "float32", "async_job": False},
    )
    assert pr.status_code == 200, pr.text

    monkeypatch.setattr("fit.server.routes.services._fetch_vast_public_prices", lambda: None)
    monkeypatch.setattr("fit.server.routes.services._fetch_colab_public_pricing", lambda: None)
    pi = client.get("/api/server/local/provider-info")
    assert pi.status_code == 200
    assert "colab" in pi.json() and "vast" in pi.json() and "ssh_gpu" in pi.json()
