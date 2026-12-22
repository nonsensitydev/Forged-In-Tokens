"""Tests for 5m_starter preset, Looped Transformers, MTP, existing-model retrofit, and HF search/inspection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from fit.config.composer import compose, dump_yaml
from fit.config.schema import FitConfig
from fit.modeling.calculator import count_parameters, estimate_flops_per_token, estimate_vram
from fit.modeling.transformer import DecoderOnlyLM
from fit.optim.router import partition_parameters
from fit.posttrain.arch_adapt import ArchAdaptConfig, run_arch_adapt
from fit.posttrain.chat import GenerationConfig, generate_chat_reply
from fit.posttrain.checkpoints import load_model_for_posttrain, merge_adapter_checkpoint
from fit.posttrain.pretrained import (
    import_pretrained_hf,
    inspect_pretrained_source,
    search_hf_models,
)
from fit.posttrain.sft import SFTConfig, run_sft
from fit.server.app import create_app


def _tiny_cfg(**model_overrides: Any) -> Any:
    return compose(
        "5m_starter",
        "en",
        overrides={
            "experiment": {"device": "cpu", "run_name": "test_loop_mtp"},
            "data": {
                "tokenizer": {"vocab_size": 288},
                "packing": {"seq_len": 32, "val_splits": ["en"]},
            },
            "model": {
                "d_model": 64,
                "n_layers": 4,
                "n_heads": 2,
                "n_kv_heads": 2,
                "head_dim": 32,
                "mlp_hidden_dim": 128,
                **model_overrides,
            },
            "precision_and_kernels": {
                "compute_dtype": "float32",
                "fp8_backend": "none",
                "torch_compile": {"enabled": False},
                "grad_checkpointing": "none",
            },
            "optimizer": {
                "schedule": {"total_tokens": 2048, "warmup_tokens": 128},
                "batch": {"target_tokens_per_step": 64, "micro_batch_size": 2},
            },
        },
    )


def _write_tiny_tokenizer(path: Path, vocab_size: int = 288) -> Path:
    vocab: dict[str, int] = {
        "<|bos|>": 0,
        "<|eos|>": 1,
        "<|pad|>": 2,
        "<|unk|>": 3,
    }
    words = [
        "hello",
        "world",
        "thai",
        "model",
        "loop",
        "mtp",
        "assistant",
        "user",
        "system",
        "answer",
        "question",
        "good",
        "day",
        "test",
        "token",
        "predict",
        "สวัสดี",
        "ครับ",
        "ช่วย",
        "อธิบาย",
        "โมเดล",
        "ไทย",
    ]
    for w in words:
        if w not in vocab:
            vocab[w] = len(vocab)
    while len(vocab) < vocab_size:
        vocab[f"tok_{len(vocab)}"] = len(vocab)

    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<|unk|>"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(path))
    return path


def _make_synthetic_qwen2_dir(folder: Path, vocab_size: int = 288) -> Path:
    """Create a realistic local Qwen2-style HF directory (with attention QKV bias) for testing."""
    folder.mkdir(parents=True, exist_ok=True)
    _write_tiny_tokenizer(folder / "tokenizer.json", vocab_size=vocab_size)
    d_model = 64
    n_layers = 4
    n_heads = 4
    n_kv_heads = 2
    head_dim = 16
    inter = 128

    hf_cfg = {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "hidden_size": d_model,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "intermediate_size": inter,
        "vocab_size": vocab_size,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": False,
        "torch_dtype": "float32",
    }
    (folder / "config.json").write_text(json.dumps(hf_cfg, indent=2), encoding="utf-8")

    torch.manual_seed(42)
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(vocab_size, d_model) * 0.02,
        "model.norm.weight": torch.ones(d_model),
        "lm_head.weight": torch.randn(vocab_size, d_model) * 0.02,
    }
    for i in range(n_layers):
        p = f"model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = torch.ones(d_model)
        tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones(d_model)
        tensors[f"{p}.self_attn.q_proj.weight"] = torch.randn(n_heads * head_dim, d_model) * 0.02
        tensors[f"{p}.self_attn.q_proj.bias"] = torch.zeros(n_heads * head_dim)
        tensors[f"{p}.self_attn.k_proj.weight"] = torch.randn(n_kv_heads * head_dim, d_model) * 0.02
        tensors[f"{p}.self_attn.k_proj.bias"] = torch.zeros(n_kv_heads * head_dim)
        tensors[f"{p}.self_attn.v_proj.weight"] = torch.randn(n_kv_heads * head_dim, d_model) * 0.02
        tensors[f"{p}.self_attn.v_proj.bias"] = torch.zeros(n_kv_heads * head_dim)
        tensors[f"{p}.self_attn.o_proj.weight"] = torch.randn(d_model, n_heads * head_dim) * 0.02
        tensors[f"{p}.mlp.gate_proj.weight"] = torch.randn(inter, d_model) * 0.02
        tensors[f"{p}.mlp.up_proj.weight"] = torch.randn(inter, d_model) * 0.02
        tensors[f"{p}.mlp.down_proj.weight"] = torch.randn(d_model, inter) * 0.02

    save_file(tensors, str(folder / "model.safetensors"))
    return folder


def _init_project(tmp_path: Path, name: str = "loop_mtp_proj") -> Path:
    proj = tmp_path / name
    proj.mkdir(parents=True, exist_ok=True)
    cfg = _tiny_cfg()
    cfg_dict = cfg.model_dump(mode="python")
    cfg_dict["project"]["name"] = name
    cfg_dict["project"]["workspace_dir"] = str(proj)
    (proj / "fit.yaml").write_text(dump_yaml(FitConfig.model_validate(cfg_dict)), encoding="utf-8")
    return proj


def _write_chat_jsonl(path: Path) -> Path:
    rows = [
        {
            "messages": [
                {"role": "user", "content": "hello world thai model"},
                {"role": "assistant", "content": "good day test token predict answer"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "สวัสดี ครับ ช่วย อธิบาย โมเดล ไทย"},
                {"role": "assistant", "content": "loop mtp model predict good answer"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "question about loop model"},
                {"role": "assistant", "content": "answer test token predict world"},
            ]
        },
    ]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. Exact Parameter, FLOPs, VRAM, and Optimizer Partition Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("loop_count", "loop_gate", "loop_step_embedding", "mtp_num_predict", "tie_embeddings"),
    [
        (1, False, True, 1, True),
        (3, False, True, 1, True),
        (4, True, True, 1, False),
        (2, True, False, 1, True),
        (1, False, True, 2, True),
        (1, False, True, 4, False),
        (3, True, True, 3, True),
        (3, True, True, 2, False),
    ],
)
def test_loop_and_mtp_exact_parameter_and_router_parity(
    loop_count: int,
    loop_gate: bool,
    loop_step_embedding: bool,
    mtp_num_predict: int,
    tie_embeddings: bool,
) -> None:
    cfg = _tiny_cfg(
        loop_count=loop_count,
        loop_gate=loop_gate,
        loop_step_embedding=loop_step_embedding,
        mtp_num_predict=mtp_num_predict,
        tie_embeddings=tie_embeddings,
    )
    calc = count_parameters(cfg)
    model = DecoderOnlyLM(cfg)

    actual_total = sum(p.numel() for p in model.parameters())
    assert calc["total"] == actual_total

    m2d, emb_head, norm_1d = partition_parameters(model)
    actual_m2d = sum(p.numel() for _, p in m2d)
    actual_other = sum(p.numel() for _, p in emb_head) + sum(p.numel() for _, p in norm_1d)
    assert calc["matrix_2d"] == actual_m2d
    assert calc["other_params"] == actual_other
    # Ensure loop_step_embed is never routed to 2D matrix optimizer (Muon/NorMuon)
    assert all("loop_step_embed" not in name for name, _ in m2d)

    flops = estimate_flops_per_token(cfg)
    vram = estimate_vram(cfg, micro_batch_size=1, gpu_vram_gb=16.0)
    assert flops["exact_flops_per_tok"] > 0
    assert vram["total_gb"] > 0

    if loop_count > 1:
        assert calc["effective_depth"] > cfg.model.n_layers
    if mtp_num_predict > 1:
        assert "mtp_heads" in calc["breakdown"]


def test_loop_and_mtp_forward_backward_doc_mask_and_generation() -> None:
    cfg = _tiny_cfg(
        loop_count=3,
        loop_start_layer=1,
        loop_end_layer=3,
        loop_gate=True,
        loop_step_embedding=True,
        mtp_num_predict=3,
        mtp_loss_weight=0.5,
    )
    model = DecoderOnlyLM(cfg)
    # Give gates a small non-zero value so gradients also flow through core loops > 1
    assert model.loop_gates is not None
    with torch.no_grad():
        model.loop_gates.fill_(0.25)

    torch.manual_seed(7)
    x = torch.randint(4, 120, (2, 16), dtype=torch.long)
    y = torch.randint(4, 120, (2, 16), dtype=torch.long)
    # Pack two documents per row so MTP boundary masking is exercised
    doc_ids = torch.tensor(
        [
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2],
        ],
        dtype=torch.long,
    )

    out = model(x, targets=y, doc_ids=doc_ids, compute_loss=True, track_max_logits=True)
    assert out.loss is not None and torch.isfinite(out.loss)
    assert out.ce_loss is not None and torch.isfinite(out.ce_loss)
    assert out.mtp_loss is not None and torch.isfinite(out.mtp_loss)
    assert len(out.attn_max_logits) == cfg.model.n_layers

    out.loss.backward()
    assert model.loop_gates.grad is not None and torch.isfinite(model.loop_gates.grad).all()
    assert model.loop_step_embed is not None
    assert model.loop_step_embed.grad is not None and torch.isfinite(model.loop_step_embed.grad).all()
    for head in model.mtp_heads:
        assert head.proj.weight.grad is not None and torch.isfinite(head.proj.weight.grad).all()

    # Generation and multi-token prediction helper
    gen_ids, _ = model.generate(x[:1, :6], max_new_tokens=5, temperature=0.0, override_loop_count=4)
    assert gen_ids.shape == (1, 11)
    mtp_preds = model.predict_mtp_tokens(x[:1, :6])
    assert len(mtp_preds) == 3
    assert all(t.shape == (1, 1) for t in mtp_preds)


# ---------------------------------------------------------------------------
# 2. Retrofitting Existing Models (Qwen2 / FIT) with Looped Transformers & MTP
# ---------------------------------------------------------------------------


def test_retrofit_existing_qwen2_zero_disruption_qlora_merge_and_sft(tmp_path: Path) -> None:
    proj = _init_project(tmp_path, "qwen_retrofit_proj")
    qwen_dir = _make_synthetic_qwen2_dir(tmp_path / "qwen2_local", vocab_size=288)
    chat_jsonl = _write_chat_jsonl(proj / "chat.jsonl")

    # 1. Import synthetic Qwen2 model zero-copy
    imp = import_pretrained_hf(
        proj,
        source=str(qwen_dir),
        source_kind="local_dir",
        name="qwen2_tiny",
        max_seq_len=64,
    )
    base_ckpt_id = imp["checkpoint_id"]

    # Reference logits from unmodified Qwen2 model
    base_loaded = load_model_for_posttrain(proj, checkpoint_id=base_ckpt_id, device="cpu", dtype="float32")
    probe_ids = torch.tensor([[0, 5, 6, 7, 8, 9]], dtype=torch.long)
    base_loaded.model.eval()
    with torch.no_grad():
        ref_logits = base_loaded.model(probe_ids, compute_loss=False, return_logits=True).logits
    assert ref_logits is not None

    # 2. Structural convert-only retrofit (max_steps=0, heads_only) with Loop + MTP
    conv_res = run_arch_adapt(
        proj,
        ArchAdaptConfig(
            parent_checkpoint_id=base_ckpt_id,
            enable_loop=True,
            loop_count=3,
            loop_gate=True,
            loop_step_embedding=True,
            enable_mtp=True,
            mtp_num_predict=3,
            mtp_loss_weight=0.3,
            mtp_init_from_last_layer=True,
            tuning_mode="heads_only",
            max_steps=0,
            device="cpu",
            dtype="float32",
            run_name="qwen_convert_loop_mtp",
        ),
    )
    assert conv_res["status"] == "completed"
    assert conv_res["adapter_only"] is True
    assert conv_res["metrics"]["step0_loop_identity_max_diff"] < 1e-5

    # Reload retrofitted checkpoint and confirm exact identity logits at step 0
    reloaded_conv = load_model_for_posttrain(
        proj, checkpoint_id=conv_res["checkpoint"]["id"], device="cpu", dtype="float32"
    )
    assert reloaded_conv.model.loop_count == 3
    assert reloaded_conv.model.mtp_num_predict == 3
    reloaded_conv.model.eval()
    with torch.no_grad():
        conv_logits = reloaded_conv.model(probe_ids, compute_loss=False, return_logits=True).logits
    assert conv_logits is not None
    assert torch.allclose(ref_logits, conv_logits, atol=1e-5)

    # 3. QLoRA + Loop/MTP warmup training on existing Qwen2 model
    train_res = run_arch_adapt(
        proj,
        ArchAdaptConfig(
            parent_checkpoint_id=base_ckpt_id,
            enable_loop=True,
            loop_count=2,
            loop_gate=True,
            loop_step_embedding=True,
            enable_mtp=True,
            mtp_num_predict=2,
            mtp_loss_weight=0.3,
            tuning_mode="qlora",
            lora_rank=4,
            dataset_path=str(chat_jsonl),
            max_steps=3,
            batch_size=2,
            learning_rate=1e-2,
            device="cpu",
            dtype="float32",
            run_name="qwen_qlora_loop_mtp",
        ),
    )
    assert train_res["status"] == "completed"
    assert train_res["step"] == 3
    assert train_res["metrics"]["train_loss"] > 0
    assert train_res["metrics"]["mtp_loss"] > 0
    assert train_res["metrics"]["loop_gate_abs"] > 0.0

    # Reload trained QLoRA+Loop+MTP checkpoint and generate chat reply
    upgraded_ckpt_id = train_res["checkpoint"]["id"]
    reply = generate_chat_reply(
        proj,
        [{"role": "user", "content": "hello world"}],
        checkpoint_id=upgraded_ckpt_id,
        generation=GenerationConfig(max_new_tokens=6, temperature=0.0, device="cpu", dtype="float32"),
    )
    assert isinstance(reply["reply"], str)

    # 4. Merge QLoRA+Loop+MTP checkpoint into a standalone model.pt and verify reload
    merged = merge_adapter_checkpoint(proj, upgraded_ckpt_id, device="cpu", dtype="float32")
    reloaded_merged = load_model_for_posttrain(
        proj, checkpoint_id=merged.id, device="cpu", dtype="float32"
    )
    assert reloaded_merged.model.loop_count == 2
    assert reloaded_merged.model.mtp_num_predict == 2
    assert (merged.path / "model.pt").is_file()

    # 5. Downstream LoRA SFT on the merged Loop+MTP checkpoint preserves Loop+MTP
    sft_res = run_sft(
        proj,
        SFTConfig(
            parent_checkpoint_id=merged.id,
            dataset_path=str(chat_jsonl),
            tuning_method="lora",
            lora_rank=4,
            max_steps=2,
            batch_size=2,
            learning_rate=1e-3,
            device="cpu",
            dtype="float32",
        ),
    )
    sft_ckpt_id = sft_res["checkpoint"]["id"]
    reloaded_sft = load_model_for_posttrain(
        proj, checkpoint_id=sft_ckpt_id, device="cpu", dtype="float32"
    )
    assert reloaded_sft.model.loop_count == 2
    assert reloaded_sft.model.mtp_num_predict == 2


def test_retrofit_plain_text_jsonl_and_full_mode(tmp_path: Path) -> None:
    proj = _init_project(tmp_path, "plain_text_adapt")
    qwen_dir = _make_synthetic_qwen2_dir(tmp_path / "qwen2_plain", vocab_size=288)
    imp = import_pretrained_hf(proj, source=str(qwen_dir), source_kind="local_dir", name="qwen_plain")

    plain_jsonl = proj / "plain.jsonl"
    plain_jsonl.write_text(
        "\n".join(
            json.dumps({"text": "hello world thai model loop mtp predict token answer"})
            for _ in range(4)
        )
        + "\n",
        encoding="utf-8",
    )

    res = run_arch_adapt(
        proj,
        ArchAdaptConfig(
            parent_checkpoint_id=imp["checkpoint_id"],
            enable_loop=True,
            loop_count=2,
            enable_mtp=True,
            mtp_num_predict=2,
            tuning_mode="full",
            dataset_path=str(plain_jsonl),
            max_steps=2,
            batch_size=2,
            device="cpu",
            dtype="float32",
        ),
    )
    assert res["adapter_only"] is False
    assert (proj / res["checkpoint"]["path"] / "model.pt").is_file()
    loaded = load_model_for_posttrain(
        proj, checkpoint_id=res["checkpoint"]["id"], device="cpu", dtype="float32"
    )
    assert loaded.model.loop_count == 2
    assert loaded.model.mtp_num_predict == 2


# ---------------------------------------------------------------------------
# 3. Hugging Face Search & Auto Weight Detection (Unit + FastAPI Routes)
# ---------------------------------------------------------------------------


class _FakeResponse:
    def __init__(self, status_code: int, payload: Any) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_hf_search_and_auto_weight_detection_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fit.posttrain.pretrained as pretrained_mod

    def _fake_get(self: Any, url: str, params: Any = None, headers: Any = None) -> _FakeResponse:
        if url == "https://huggingface.co/api/models":
            return _FakeResponse(
                200,
                [
                    {
                        "id": "Qwen/Qwen2.5-7B-Instruct",
                        "downloads": 2_500_000,
                        "likes": 900,
                        "gated": False,
                        "pipeline_tag": "text-generation",
                        "library_name": "transformers",
                        "config": {"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]},
                        "safetensors": {"total": 7_615_616_512, "parameters": {"BF16": 7_615_616_512}},
                        "tags": ["safetensors", "qwen2"],
                    },
                    {
                        "id": "someone/model-GGUF",
                        "downloads": 5000,
                        "likes": 12,
                        "gated": False,
                        "tags": ["gguf"],
                    },
                ],
            )
        if url == "https://huggingface.co/api/models/Qwen/Qwen2.5-7B-Instruct":
            return _FakeResponse(
                200,
                {
                    "id": "Qwen/Qwen2.5-7B-Instruct",
                    "downloads": 2_500_000,
                    "likes": 900,
                    "gated": False,
                    "safetensors": {"total": 7_615_616_512, "parameters": {"BF16": 7_615_616_512}},
                    "siblings": [
                        {"rfilename": "config.json", "size": 660},
                        {"rfilename": "tokenizer.json", "size": 7_000_000},
                        {"rfilename": "model-00001-of-00004.safetensors", "lfs": {"size": 3_950_000_000}},
                        {"rfilename": "model-00002-of-00004.safetensors", "lfs": {"size": 3_860_000_000}},
                        {"rfilename": "model-00003-of-00004.safetensors", "lfs": {"size": 3_860_000_000}},
                        {"rfilename": "model-00004-of-00004.safetensors", "lfs": {"size": 3_560_000_000}},
                    ],
                },
            )
        if url == "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/resolve/main/config.json":
            return _FakeResponse(
                200,
                {
                    "model_type": "qwen2",
                    "architectures": ["Qwen2ForCausalLM"],
                    "hidden_size": 3584,
                    "num_hidden_layers": 28,
                    "num_attention_heads": 28,
                    "num_key_value_heads": 4,
                    "intermediate_size": 18944,
                    "vocab_size": 152064,
                    "max_position_embeddings": 32768,
                    "torch_dtype": "bfloat16",
                },
            )
        if url == "https://huggingface.co/api/models/someone/model-GGUF":
            return _FakeResponse(
                200,
                {
                    "id": "someone/model-GGUF",
                    "gated": False,
                    "siblings": [
                        {"rfilename": "model-Q4_K_M.gguf", "lfs": {"size": 4_200_000_000}},
                    ],
                },
            )
        return _FakeResponse(404, {"error": "not found"})

    monkeypatch.setattr(pretrained_mod.httpx.Client, "get", _fake_get)

    # Unit search
    hits = search_hf_models("Qwen2.5")
    assert len(hits) == 2
    assert hits[0]["repo_id"] == "Qwen/Qwen2.5-7B-Instruct"
    assert hits[0]["compatible_hint"] == "native"
    assert hits[0]["param_count"] == 7_615_616_512

    # Unit remote inspection (compatible sharded safetensors)
    insp = inspect_pretrained_source("Qwen/Qwen2.5-7B-Instruct", source_kind="hf_hub")
    assert insp["compatible"] is True
    assert insp["safetensors"]["shard_count"] == 4
    assert insp["safetensors"]["total_bytes"] == 15_230_000_000
    assert insp["config_summary"]["n_layers"] == 28
    assert insp["config_summary"]["d_model"] == 3584
    assert insp["vram_estimates"]["qlora_4bit_gb"] > 4.0
    assert insp["suggested_max_seq_len"] == 4096

    # Unit remote inspection (GGUF-only repo warns cleanly)
    gguf_insp = inspect_pretrained_source("someone/model-GGUF", source_kind="hf_hub")
    assert gguf_insp["compatible"] is False
    assert len(gguf_insp["gguf_files"]) == 1
    assert any("GGUF" in n for n in gguf_insp["compatibility_notes"])

    # Unit local folder auto-detection
    local_dir = _make_synthetic_qwen2_dir(tmp_path / "local_qwen_detect", vocab_size=288)
    local_insp = inspect_pretrained_source(str(local_dir), source_kind="local_dir")
    assert local_insp["compatible"] is True
    assert local_insp["safetensors"]["shard_count"] == 1
    assert local_insp["config_summary"]["model_type"] == "qwen2"

    # FastAPI endpoints test
    proj = _init_project(tmp_path, "api_proj")
    imp = import_pretrained_hf(proj, source=str(local_dir), source_kind="local_dir", name="api_qwen")

    app = create_app(projects_root=tmp_path)
    with TestClient(app) as client:
        r_search = client.get("/api/posttrain/pretrained/search", params={"q": "Qwen2.5"})
        assert r_search.status_code == 200
        assert r_search.json()["models"][0]["repo_id"] == "Qwen/Qwen2.5-7B-Instruct"

        r_inspect = client.post(
            "/api/posttrain/pretrained/inspect",
            json={"source": "Qwen/Qwen2.5-7B-Instruct", "source_kind": "hf_hub"},
        )
        assert r_inspect.status_code == 200
        assert r_inspect.json()["safetensors"]["shard_count"] == 4

        r_adapt = client.post(
            "/api/posttrain/arch-adapt/launch",
            json={
                "project_dir": str(proj),
                "parent_checkpoint_id": imp["checkpoint_id"],
                "enable_loop": True,
                "loop_count": 2,
                "loop_gate": True,
                "enable_mtp": True,
                "mtp_num_predict": 2,
                "tuning_mode": "heads_only",
                "max_steps": 0,
                "device": "cpu",
                "dtype": "float32",
                "async_job": False,
            },
        )
        assert r_adapt.status_code == 200
        body = r_adapt.json()
        assert body["result"]["arch_adapt"]["loop_count"] == 2
        assert body["result"]["arch_adapt"]["mtp_num_predict"] == 2
