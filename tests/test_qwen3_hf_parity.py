"""Offline CPU parity tests between HF Transformers Qwen3ForCausalLM and FIT DecoderOnlyLM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import Qwen3Config, Qwen3ForCausalLM

from fit.config.composer import compose
from fit.modeling.transformer import DecoderOnlyLM
from fit.posttrain.checkpoints import load_model_for_posttrain
from fit.posttrain.pretrained import (
    _build_fit_config_for_hf,
    import_pretrained_hf,
    inspect_hf_model_dir,
    load_hf_into_model,
)
from tests.test_posttrain_core import _create_tiny_project


def _write_dummy_tokenizer(folder: Path, vocab_size: int) -> Path:
    vocab = {f"tok_{i}": i for i in range(vocab_size)}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="tok_0"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    out = folder / "tokenizer.json"
    tok.save(str(out))
    return out


def _build_synthetic_qwen3_pair(
    tmp_path: Path,
    *,
    cfg_kwargs: dict[str, Any],
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
    config_json_mutator: Any | None = None,
) -> tuple[Qwen3ForCausalLM, DecoderOnlyLM, Path, dict[str, Any]]:
    """Create a synthetic random-weight HF Qwen3ForCausalLM and load it into FIT on CPU."""
    torch.manual_seed(seed)
    cfg = Qwen3Config(**cfg_kwargs)
    hf_model = Qwen3ForCausalLM(cfg).to(device="cpu", dtype=dtype).eval()
    with torch.no_grad():
        for name, param in hf_model.named_parameters():
            if "norm" in name:
                param.uniform_(0.5, 1.5)
            elif "bias" in name:
                param.uniform_(-0.2, 0.2)

    hf_dir = tmp_path / "hf_qwen3"
    hf_dir.mkdir(parents=True, exist_ok=True)
    hf_model.save_pretrained(hf_dir, safe_serialization=True)
    _write_dummy_tokenizer(hf_dir, vocab_size=cfg.vocab_size)

    if config_json_mutator is not None:
        cfg_file = hf_dir / "config.json"
        raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        config_json_mutator(raw_cfg)
        cfg_file.write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")

    info = inspect_hf_model_dir(hf_dir)
    fit_cfg = _build_fit_config_for_hf(
        info, max_seq_len=cfg.max_position_embeddings, checkpoint_name="test_qwen3_parity"
    )
    fit_model = DecoderOnlyLM(fit_cfg, hf_overrides=info["hf_arch"], defer_base_init=True)
    load_hf_into_model(fit_model, hf_dir, device=torch.device("cpu"), target_dtype=dtype)
    fit_model.compute_dtype = dtype
    fit_model.eval()
    return hf_model, fit_model, hf_dir, info


def _assert_full_cached_and_generate_parity(
    hf_model: Qwen3ForCausalLM,
    fit_model: DecoderOnlyLM,
    vocab_size: int,
    *,
    seq_len: int = 15,
    decode_steps: int = 5,
    atol: float = 1e-5,
    check_generation: bool = True,
) -> None:
    torch.manual_seed(1234)
    input_ids = torch.randint(0, vocab_size, (2, seq_len), dtype=torch.long)

    with torch.no_grad():
        # 1. Full multi-token forward parity (SDPA + eager)
        hf_logits = hf_model(input_ids, use_cache=False).logits.float()
        fit_sdpa = fit_model(
            input_ids, compute_loss=False, return_logits=True, force_eager=False
        ).logits
        fit_eager = fit_model(
            input_ids, compute_loss=False, return_logits=True, force_eager=True
        ).logits
        assert fit_sdpa is not None and fit_eager is not None
        assert (hf_logits - fit_sdpa.float()).abs().max().item() <= atol
        assert (hf_logits - fit_eager.float()).abs().max().item() <= atol

        # 2. Cached prefill + single-token incremental decode + multi-token chunk continuation
        prefill_len = seq_len - decode_steps
        prompt = input_ids[:, :prefill_len]
        tail = input_ids[:, prefill_len:]

        hf_pre = hf_model(prompt, use_cache=True)
        fit_pre = fit_model(prompt, compute_loss=False, return_logits=True, use_cache=True)
        assert fit_pre.logits is not None and fit_pre.past_key_values is not None
        assert (hf_pre.logits.float() - fit_pre.logits.float()).abs().max().item() <= atol

        # Single-token incremental steps for the first (decode_steps - 2) tokens
        hf_cache = hf_pre.cache
        fit_pkv = fit_pre.past_key_values
        single_steps = max(1, decode_steps - 2)
        for t in range(single_steps):
            tok_t = tail[:, t : t + 1]
            hf_step = hf_model(tok_t, cache=hf_cache, use_cache=True)
            fit_step = fit_model(
                tok_t,
                compute_loss=False,
                return_logits=True,
                past_key_values=fit_pkv,
                use_cache=True,
            )
            assert fit_step.logits is not None and fit_step.past_key_values is not None
            assert (hf_step.logits.float() - fit_step.logits.float()).abs().max().item() <= atol
            hf_cache = hf_step.cache
            fit_pkv = fit_step.past_key_values

        # Multi-token chunk continuation on top of the existing KV cache
        rem_chunk = tail[:, single_steps:]
        if rem_chunk.shape[1] > 0:
            hf_chunk = hf_model(rem_chunk, cache=hf_cache, use_cache=True)
            fit_chunk = fit_model(
                rem_chunk,
                compute_loss=False,
                return_logits=True,
                past_key_values=fit_pkv,
                use_cache=True,
            )
            assert fit_chunk.logits is not None
            assert (hf_chunk.logits.float() - fit_chunk.logits.float()).abs().max().item() <= atol

        # 3. Greedy generation parity (cached and uncached)
        if check_generation:
            gen_prompt = prompt[:1]
            hf_gen = hf_model.generate(
                gen_prompt,
                max_new_tokens=decode_steps,
                do_sample=False,
                pad_token_id=0,
            )
            fit_gen_cached, _ = fit_model.generate(
                gen_prompt,
                max_new_tokens=decode_steps,
                temperature=0.0,
                use_cache=True,
            )
            fit_gen_uncached, _ = fit_model.generate(
                gen_prompt,
                max_new_tokens=decode_steps,
                temperature=0.0,
                use_cache=False,
            )
            assert torch.equal(hf_gen, fit_gen_cached)
            assert torch.equal(hf_gen, fit_gen_uncached)


_BASE_QWEN3_KWARGS: dict[str, Any] = {
    "vocab_size": 320,
    "hidden_size": 48,  # n_heads * head_dim = 64 != 48 (like Qwen3-4B: 32*128=4096 != 2560)
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "max_position_embeddings": 128,
    "rope_parameters": {"rope_theta": 1_000_000.0, "rope_type": "default"},
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": True,
    "attention_bias": False,
}


@pytest.mark.parametrize(
    ("name", "overrides"),
    [
        ("separate_head_dim_tied", {}),
        ("separate_head_dim_untied", {"tie_word_embeddings": False}),
        (
            "non_64_aligned_d_model_separate_head_dim",
            {
                "hidden_size": 144,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "head_dim": 32,
            },
        ),
        ("attention_bias_with_o_proj_bias", {"attention_bias": True}),
        (
            "sliding_window_mixed_layers",
            {
                "use_sliding_window": True,
                "sliding_window": 4,
                "max_window_layers": 1,
            },
        ),
        (
            "yarn_rope_scaling",
            {
                "rope_parameters": {
                    "rope_theta": 1_000_000.0,
                    "rope_type": "yarn",
                    "factor": 2.0,
                    "original_max_position_embeddings": 64,
                }
            },
        ),
        (
            "linear_rope_scaling",
            {
                "rope_parameters": {
                    "rope_theta": 1_000_000.0,
                    "rope_type": "linear",
                    "factor": 2.0,
                }
            },
        ),
    ],
)
def test_qwen3_hf_parity_variants_fp32(
    tmp_path: Path, name: str, overrides: dict[str, Any]
) -> None:
    cfg_kwargs = {**_BASE_QWEN3_KWARGS, **overrides}
    hf_model, fit_model, _, _ = _build_synthetic_qwen3_pair(
        tmp_path / name, cfg_kwargs=cfg_kwargs, dtype=torch.float32
    )
    _assert_full_cached_and_generate_parity(
        hf_model,
        fit_model,
        vocab_size=cfg_kwargs["vocab_size"],
        seq_len=15,
        decode_steps=5,
        atol=1e-5,
        check_generation=True,
    )


def test_qwen3_hf_v4_config_formats_and_explicit_positions(tmp_path: Path) -> None:
    """Verify legacy HF v4 config fields (rope_scaling, rope_theta=null, inactive sliding_window) and 1D/2D positions."""
    # Case 1: Legacy v4 YaRN rope_scaling + rope_theta=None fallback in config.json
    yarn_kwargs = {
        **_BASE_QWEN3_KWARGS,
        "rope_parameters": {
            "rope_theta": 1_000_000.0,
            "rope_type": "yarn",
            "factor": 2.0,
            "original_max_position_embeddings": 64,
        },
    }

    def _to_v4_yarn(raw_cfg: dict[str, Any]) -> None:
        rp = raw_cfg.pop("rope_parameters")
        raw_cfg["rope_theta"] = rp["rope_theta"]
        raw_cfg["rope_scaling"] = {
            "type": "yarn",
            "factor": rp["factor"],
            "original_max_position_embeddings": rp["original_max_position_embeddings"],
        }

    hf_yarn, fit_yarn, _, _ = _build_synthetic_qwen3_pair(
        tmp_path / "v4_yarn", cfg_kwargs=yarn_kwargs, config_json_mutator=_to_v4_yarn
    )
    _assert_full_cached_and_generate_parity(
        hf_yarn, fit_yarn, vocab_size=yarn_kwargs["vocab_size"], seq_len=12, decode_steps=4
    )

    # Case 2: use_sliding_window=False with non-null sliding_window (as in real Qwen3-4B configs)
    def _add_inactive_sw(raw_cfg: dict[str, Any]) -> None:
        raw_cfg["use_sliding_window"] = False
        raw_cfg["sliding_window"] = 4
        raw_cfg["rope_theta"] = None  # must not crash float(None) when rope_parameters is present

    hf_nosw, fit_nosw, _, info_nosw = _build_synthetic_qwen3_pair(
        tmp_path / "inactive_sw",
        cfg_kwargs=_BASE_QWEN3_KWARGS,
        config_json_mutator=_add_inactive_sw,
    )
    assert "sliding_window" not in info_nosw["hf_arch"]
    assert all(blk.attn.sliding_window is None for blk in fit_nosw.layers)

    # Explicit 1D, monotonic 2D, and packed-document (position reset + doc_ids) parity
    x = torch.randint(0, _BASE_QWEN3_KWARGS["vocab_size"], (2, 10))
    pos_2d_mono = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            [2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        ],
        dtype=torch.long,
    )
    pos_2d_packed = torch.tensor(
        [
            [0, 1, 2, 3, 4, 0, 1, 2, 3, 4],
            [0, 1, 2, 0, 1, 2, 3, 4, 5, 6],
        ],
        dtype=torch.long,
    )
    doc_ids_packed = torch.tensor(
        [
            [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
            [0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    pos_1d = torch.arange(3, 13, dtype=torch.long)
    with torch.no_grad():
        hf_mono = hf_nosw(x, position_ids=pos_2d_mono, use_cache=False).logits.float()
        fit_mono = fit_nosw(
            x, positions=pos_2d_mono, compute_loss=False, return_logits=True
        ).logits
        assert fit_mono is not None
        assert (hf_mono - fit_mono.float()).abs().max().item() <= 1e-5

        hf_packed = hf_nosw(x, position_ids=pos_2d_packed, use_cache=False).logits.float()
        fit_packed = fit_nosw(
            x,
            doc_ids=doc_ids_packed,
            positions=pos_2d_packed,
            compute_loss=False,
            return_logits=True,
        ).logits
        assert fit_packed is not None
        assert (hf_packed - fit_packed.float()).abs().max().item() <= 1e-5

        hf_1d = hf_nosw(
            x, position_ids=pos_1d.unsqueeze(0).expand(2, -1), use_cache=False
        ).logits.float()
        fit_1d = fit_nosw(x, positions=pos_1d, compute_loss=False, return_logits=True).logits
        assert fit_1d is not None
        assert (hf_1d - fit_1d.float()).abs().max().item() <= 1e-5


def test_qwen3_import_and_posttrain_loader_parity(tmp_path: Path) -> None:
    """Verify full zero-copy import_pretrained_hf -> load_model_for_posttrain parity vs HF."""
    hf_model, _, hf_dir, _ = _build_synthetic_qwen3_pair(
        tmp_path / "src", cfg_kwargs=_BASE_QWEN3_KWARGS, dtype=torch.float32
    )
    proj, _, _ = _create_tiny_project(tmp_path / "proj")
    imported = import_pretrained_hf(
        proj, source=str(hf_dir), source_kind="local_dir", max_seq_len=128
    )
    loaded = load_model_for_posttrain(
        proj, checkpoint_id=imported["checkpoint_id"], device="cpu", dtype="float32"
    )
    _assert_full_cached_and_generate_parity(
        hf_model,
        loaded.model,
        vocab_size=_BASE_QWEN3_KWARGS["vocab_size"],
        seq_len=14,
        decode_steps=4,
        atol=1e-5,
        check_generation=True,
    )


def test_qwen3_bf16_parity_and_rope_fp32_preservation(tmp_path: Path) -> None:
    """Verify BF16 forward/cached/generation parity and exact FP32 RoPE inv_freq across bf16 casts."""
    hf_model, fit_model, _, _ = _build_synthetic_qwen3_pair(
        tmp_path / "bf16", cfg_kwargs=_BASE_QWEN3_KWARGS, dtype=torch.bfloat16
    )

    # Casting model via to_compute_dtype() or .to(dtype=bfloat16) must not degrade inv_freq
    inv_before = fit_model.pos_emb.inv_freq.clone()
    assert inv_before.dtype == torch.float32
    fit_model.to_compute_dtype()
    assert fit_model.pos_emb.inv_freq.dtype == torch.float32
    assert torch.equal(fit_model.pos_emb.inv_freq, inv_before)

    fit_model.to(dtype=torch.bfloat16)
    assert fit_model.pos_emb.inv_freq.dtype == torch.float32
    assert torch.equal(fit_model.pos_emb.inv_freq, inv_before)

    _assert_full_cached_and_generate_parity(
        hf_model,
        fit_model,
        vocab_size=_BASE_QWEN3_KWARGS["vocab_size"],
        seq_len=14,
        decode_steps=5,
        atol=2e-2,
        check_generation=True,
    )


def test_fit_native_checkpoint_preserved() -> None:
    """Ensure native FIT DecoderOnlyLM state_dict keys, KV cache, and generation are unchanged."""
    torch.manual_seed(7)
    cfg = compose(
        "5m_starter",
        "en",
        overrides={
            "experiment": {"device": "cpu", "run_name": "native_preserve"},
            "data": {
                "tokenizer": {"vocab_size": 288},
                "packing": {"seq_len": 32, "val_splits": ["en"]},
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
                "torch_compile": {"enabled": False},
                "grad_checkpointing": "none",
            },
        },
    )
    model = DecoderOnlyLM(cfg).eval()
    sd_keys = set(model.state_dict().keys())
    assert not any(k.endswith("attn.o_proj.bias") for k in sd_keys)
    assert model.o_proj_bias is False
    assert model.sliding_window is None
    assert model.rope_scaling is None

    prompt = torch.randint(4, 200, (1, 8))
    gen_c, _ = model.generate(prompt, max_new_tokens=8, temperature=0.0, use_cache=True)
    gen_u, _ = model.generate(prompt, max_new_tokens=8, temperature=0.0, use_cache=False)
    assert torch.equal(gen_c, gen_u)
