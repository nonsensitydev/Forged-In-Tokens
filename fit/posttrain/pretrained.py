"""Zero-copy HuggingFace pretrained model importer (OpenThaiGPT / Qwen2 / Qwen3 / Llama / Mistral)."""

from __future__ import annotations

import json
import os
import re
import shutil
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any, Literal

import httpx
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from fit.config.composer import compose, dump_yaml
from fit.config.schema import FitConfig
from fit.core.progress import ProgressCallback, ProgressTracker
from fit.core.storage_paths import resolve_storage_paths
from fit.export.hf_export import iter_hf_safetensors_files
from fit.modeling.hf_backbones import HYBRID_TEXT_TYPES, hybrid_key, text_config
from fit.modeling.transformer import DecoderOnlyLM
from fit.posttrain.qlora import DEFAULT_LORA_TARGETS, NF4Linear
from fit.telemetry import storage

POPULAR_PRETRAINED_MODELS: list[dict[str, Any]] = [
    {
        "repo_id": "openthaigpt/openthaigpt1.5-7b-instruct",
        "label": "OpenThaiGPT 1.5 7B Instruct",
        "family": "qwen2",
        "params": "7.6B",
        "languages": ["th", "en"],
        "gated": False,
        "qlora_vram_gb": 5.5,
        "notes": "Thai-focused Qwen2.5-7B derivative. Use QLoRA (4-bit) on 16 GB GPUs.",
    },
    {
        "repo_id": "scb10x/llama3.2-typhoon2-1b-instruct",
        "label": "Typhoon 2 1B Instruct",
        "family": "llama",
        "params": "1.2B",
        "languages": ["th", "en"],
        "gated": False,
        "qlora_vram_gb": 1.6,
        "notes": "Compact Thai Llama-3.2 model ideal for quick local tuning.",
    },
    {
        "repo_id": "scb10x/llama3.2-typhoon2-3b-instruct",
        "label": "Typhoon 2 3B Instruct",
        "family": "llama",
        "params": "3.2B",
        "languages": ["th", "en"],
        "gated": False,
        "qlora_vram_gb": 2.9,
        "notes": "Balanced Thai Llama-3.2 model for consumer GPUs.",
    },
    {
        "repo_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "label": "Qwen2.5 0.5B Instruct",
        "family": "qwen2",
        "params": "0.5B",
        "languages": ["en", "th", "multilingual"],
        "gated": False,
        "qlora_vram_gb": 1.0,
        "notes": "Fast multilingual starter model with attention QKV bias.",
    },
    {
        "repo_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "label": "Qwen2.5 1.5B Instruct",
        "family": "qwen2",
        "params": "1.5B",
        "languages": ["en", "th", "multilingual"],
        "gated": False,
        "qlora_vram_gb": 1.9,
        "notes": "Strong small instruct model; runs easily with LoRA or QLoRA.",
    },
    {
        "repo_id": "Qwen/Qwen2.5-3B-Instruct",
        "label": "Qwen2.5 3B Instruct",
        "family": "qwen2",
        "params": "3.1B",
        "languages": ["en", "th", "multilingual"],
        "gated": False,
        "qlora_vram_gb": 3.0,
        "notes": "Great quality/VRAM balance for QLoRA or pruning experiments.",
    },
    {
        "repo_id": "Qwen/Qwen2.5-7B-Instruct",
        "label": "Qwen2.5 7B Instruct",
        "family": "qwen2",
        "params": "7.6B",
        "languages": ["en", "th", "multilingual"],
        "gated": False,
        "qlora_vram_gb": 5.5,
        "notes": "Use 4-bit QLoRA on 12–16 GB GPUs.",
    },
    {
        "repo_id": "Qwen/Qwen3-0.6B",
        "label": "Qwen3 0.6B",
        "family": "qwen3",
        "params": "0.6B",
        "languages": ["en", "th", "multilingual"],
        "gated": False,
        "qlora_vram_gb": 1.2,
        "notes": "Modern QK-Norm architecture for quick local adaptation.",
    },
    {
        "repo_id": "Qwen/Qwen3-1.7B",
        "label": "Qwen3 1.7B",
        "family": "qwen3",
        "params": "1.7B",
        "languages": ["en", "th", "multilingual"],
        "gated": False,
        "qlora_vram_gb": 2.2,
        "notes": "Efficient QK-Norm model for SFT, QAT, and structured pruning.",
    },
    {
        "repo_id": "Qwen/Qwen3-4B",
        "label": "Qwen3 4B",
        "family": "qwen3",
        "params": "4.0B",
        "languages": ["en", "th", "multilingual"],
        "gated": False,
        "qlora_vram_gb": 3.8,
        "notes": "High-capability QK-Norm model suited for 16 GB GPUs with QLoRA.",
    },
    {
        "repo_id": "meta-llama/Llama-3.2-1B-Instruct",
        "label": "Llama 3.2 1B Instruct",
        "family": "llama",
        "params": "1.2B",
        "languages": ["en", "multilingual"],
        "gated": True,
        "qlora_vram_gb": 1.6,
        "notes": "Requires Hugging Face access token accepted on Meta's model card.",
    },
    {
        "repo_id": "meta-llama/Llama-3.2-3B-Instruct",
        "label": "Llama 3.2 3B Instruct",
        "family": "llama",
        "params": "3.2B",
        "languages": ["en", "multilingual"],
        "gated": True,
        "qlora_vram_gb": 2.9,
        "notes": "Requires Hugging Face access token accepted on Meta's model card.",
    },
]


def _slugify(value: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9._-]+", "_", value.strip()).strip("_.-")
    return clean[:64] or f"model_{uuid.uuid4().hex[:6]}"


def _extract_safetensors_keys(shards: list[Path]) -> set[str]:
    keys: set[str] = set()
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            keys.update(f.keys())
    return keys


def inspect_hf_model_dir(hf_dir: Path | str) -> dict[str, Any]:
    """Inspect a local HuggingFace model directory and extract FIT architecture overrides."""
    folder = Path(hf_dir).resolve()
    cfg_path = folder / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {folder}")
    tok_path = folder / "tokenizer.json"
    if not tok_path.is_file():
        raise FileNotFoundError(f"Missing tokenizer.json in {folder}")

    shards = iter_hf_safetensors_files(folder)
    total_bytes = sum(s.stat().st_size for s in shards)
    keys = _extract_safetensors_keys(shards)
    hf_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    model_type = str(hf_cfg.get("model_type") or "llama").lower()
    if model_type not in SUPPORTED_HF_MODEL_TYPES:
        raise ValueError(
            f"Unsupported model_type {model_type!r}. Supported: {SUPPORTED_HF_MODEL_TYPES}."
        )

    hybrid = model_type in HYBRID_TEXT_TYPES
    raw_text = text_config(hf_cfg)
    if hf_cfg.get("quantization_config") or raw_text.get("quantization_config"):
        raise ValueError(
            "Select original floating-point weights. Use QLoRA to quantize during loading."
        )
    if hybrid:
        if raw_text.get("model_type") not in HYBRID_TEXT_TYPES or not raw_text.get("layer_types"):
            raise ValueError("Expected a dense hybrid text backbone with explicit layer types.")
        hf_cfg = {**hf_cfg, **raw_text}
    d_model = int(hf_cfg["hidden_size"])
    n_heads = int(hf_cfg["num_attention_heads"])
    n_kv_heads = int(hf_cfg.get("num_key_value_heads", n_heads))
    head_dim = int(hf_cfg.get("head_dim") or (d_model // n_heads))
    n_layers = int(hf_cfg["num_hidden_layers"])
    mlp_hidden_dim = int(hf_cfg["intermediate_size"])
    vocab_size = int(hf_cfg["vocab_size"])
    norm_eps = float(hf_cfg.get("rms_norm_eps", 1e-6))
    max_seq_len = int(hf_cfg.get("max_position_embeddings", 2048))

    rope_cfg: dict[str, Any] = {}
    if isinstance(hf_cfg.get("rope_scaling"), dict):
        rope_cfg.update(hf_cfg["rope_scaling"])
    if isinstance(hf_cfg.get("rope_parameters"), dict):
        rope_cfg.update(hf_cfg["rope_parameters"])
    raw_rope_theta = rope_cfg.get("rope_theta")
    if raw_rope_theta is None:
        raw_rope_theta = hf_cfg.get("rope_theta")
    if raw_rope_theta is None:
        raw_rope_theta = (
            1000000.0
            if model_type == "qwen2"
            else (10000.0 if model_type == "qwen3" else 500000.0)
        )
    rope_theta = float(raw_rope_theta)
    rope_type = str(rope_cfg.get("rope_type") or rope_cfg.get("type") or "default").lower()
    rope_scaling: dict[str, Any] | None = (
        {**rope_cfg, "rope_type": rope_type} if rope_type != "default" else None
    )

    has_q_bias = any(k.endswith("self_attn.q_proj.bias") for k in keys)
    attention_bias = bool(
        hf_cfg.get("attention_bias", model_type == "qwen2" or has_q_bias) and has_q_bias
    )
    has_o_bias = any(k.endswith("self_attn.o_proj.bias") for k in keys)
    o_proj_bias = bool(has_o_bias)
    has_qk_norm = any(k.endswith("self_attn.q_norm.weight") for k in keys)
    qk_norm = bool(model_type == "qwen3" or has_qk_norm)
    has_lm_head = "lm_head.weight" in keys
    tie_embeddings = bool(hf_cfg.get("tie_word_embeddings", not has_lm_head))
    if not has_lm_head and not tie_embeddings:
        raise ValueError("Missing lm_head.weight for a model with untied output embeddings.")

    raw_sw = hf_cfg.get("sliding_window")
    raw_layer_types = hf_cfg.get("layer_types")
    sliding_window: int | None = None
    layer_types: list[str] | None = None
    if not hybrid and isinstance(raw_sw, int) and raw_sw > 0:
        if model_type in ("qwen2", "qwen3"):
            use_sw = bool(hf_cfg.get("use_sliding_window", False))
            if isinstance(raw_layer_types, list) and len(raw_layer_types) == n_layers:
                if "sliding_attention" in raw_layer_types:
                    sliding_window = raw_sw
                    layer_types = [str(lt) for lt in raw_layer_types]
            elif use_sw:
                sliding_window = raw_sw
                max_win_layers = int(hf_cfg.get("max_window_layers", n_layers))
                layer_types = [
                    "sliding_attention" if i >= max_win_layers else "full_attention"
                    for i in range(n_layers)
                ]
        elif model_type == "mistral":
            sliding_window = raw_sw

    return {
        "hf_dir": str(folder),
        "model_type": model_type,
        "architectures": hf_cfg.get("architectures") or [],
        "shard_count": len(shards),
        "total_bytes": int(total_bytes),
        "tokenizer_path": str(tok_path),
        "torch_dtype": str(hf_cfg.get("dtype") or hf_cfg.get("torch_dtype") or "bfloat16"),
        "hf_arch": {
            **(
                {"hybrid_text": raw_text, "native_mtp_available": "mtp.fc.weight" in keys}
                if hybrid
                else {}
            ),
            "vocab_size": vocab_size,
            "d_model": d_model,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "head_dim": head_dim,
            "mlp_hidden_dim": mlp_hidden_dim,
            "norm_eps": norm_eps,
            "rope_theta": rope_theta,
            "tie_embeddings": tie_embeddings,
            "qk_norm": qk_norm,
            "attention_bias": attention_bias,
            **({"o_proj_bias": True} if o_proj_bias else {}),
            **({"sliding_window": sliding_window} if sliding_window is not None else {}),
            **({"layer_types": layer_types} if layer_types is not None else {}),
            **({"rope_scaling": rope_scaling} if rope_scaling is not None else {}),
            "max_seq_len": max_seq_len,
        },
    }


def _hf_key_to_fit_key(hf_key: str) -> str | None:
    if hf_key == "model.embed_tokens.weight":
        return "embed_tokens.weight"
    if hf_key == "model.norm.weight":
        return "final_norm.weight"
    if hf_key == "model.norm.bias":
        return "final_norm.bias"
    if hf_key == "lm_head.weight":
        return "lm_head.weight"
    m = re.match(r"^model\.layers\.(\d+)\.(.+)$", hf_key)
    if not m:
        return None
    idx, rest = m.group(1), m.group(2)
    mapping = {
        "input_layernorm.weight": "norm1.weight",
        "input_layernorm.bias": "norm1.bias",
        "post_attention_layernorm.weight": "norm2.weight",
        "post_attention_layernorm.bias": "norm2.bias",
        "self_attn.q_proj.weight": "attn.q_proj.weight",
        "self_attn.q_proj.bias": "attn.q_proj.bias",
        "self_attn.k_proj.weight": "attn.k_proj.weight",
        "self_attn.k_proj.bias": "attn.k_proj.bias",
        "self_attn.v_proj.weight": "attn.v_proj.weight",
        "self_attn.v_proj.bias": "attn.v_proj.bias",
        "self_attn.o_proj.weight": "attn.o_proj.weight",
        "self_attn.o_proj.bias": "attn.o_proj.bias",
        "self_attn.q_norm.weight": "attn.q_norm.weight",
        "self_attn.k_norm.weight": "attn.k_norm.weight",
        "mlp.gate_proj.weight": "mlp.gate_proj.weight",
        "mlp.up_proj.weight": "mlp.up_proj.weight",
        "mlp.down_proj.weight": "mlp.down_proj.weight",
    }
    mapped = mapping.get(rest)
    return f"layers.{idx}.{mapped}" if mapped else None


def _build_fit_config_for_hf(
    info: dict[str, Any],
    *,
    max_seq_len: int,
    checkpoint_name: str,
) -> FitConfig:
    arch = info["hf_arch"]
    vocab_size = int(arch["vocab_size"])
    # Ensure FitConfig validators pass cleanly even for Qwen2/Qwen3 models whose
    # vocab_size isn't %16, rope_theta > 500k, or n_heads*head_dim != d_model.
    # Exact runtime dimensions live inside DecoderOnlyLM(hf_overrides=arch).
    fit_vocab = max(272, ((vocab_size + 15) // 16) * 16)
    fit_d_model = max(16, ((int(arch["d_model"]) + 15) // 16) * 16)
    fit_head_dim = max(16, ((int(arch["head_dim"]) + 15) // 16) * 16)
    fit_n_heads = max(1, int(arch["n_heads"]))
    if fit_n_heads * fit_head_dim != fit_d_model:
        if fit_d_model % fit_n_heads == 0 and (fit_d_model // fit_n_heads) % 16 == 0:
            fit_head_dim = fit_d_model // fit_n_heads
        else:
            fit_n_heads = max(1, fit_d_model // 64)
            if fit_d_model % fit_n_heads != 0 or (fit_d_model // fit_n_heads) % 16 != 0:
                fit_n_heads = 1
            fit_head_dim = fit_d_model // fit_n_heads
    fit_n_kv = int(arch["n_kv_heads"])
    if fit_n_kv <= 0 or fit_n_kv > fit_n_heads or fit_n_heads % fit_n_kv != 0:
        fit_n_kv = fit_n_heads
    fit_mlp = max(16, ((int(arch["mlp_hidden_dim"]) + 15) // 16) * 16)
    fit_theta = min(500000.0, max(10000.0, float(arch["rope_theta"])))
    eff_seq = max(16, min(int(max_seq_len), int(arch["max_seq_len"])))

    raw_dtype = str(info.get("torch_dtype") or "bfloat16").lower()
    compute_dtype = "bfloat16" if "bfloat16" in raw_dtype or "float16" in raw_dtype else "float32"

    overrides: dict[str, Any] = {
        "project": {"name": checkpoint_name},
        "experiment": {"run_name": checkpoint_name, "mode": "scratch", "device": "cpu"},
        "model": {
            "d_model": fit_d_model,
            "n_layers": int(arch["n_layers"]),
            "n_heads": fit_n_heads,
            "n_kv_heads": fit_n_kv,
            "head_dim": fit_head_dim,
            "mlp_hidden_dim": fit_mlp,
            "norm_eps": float(arch["norm_eps"]),
            "rope_theta": fit_theta,
            "tie_embeddings": bool(arch["tie_embeddings"]),
            "qk_norm": bool(arch["qk_norm"]),
        },
        "data": {
            "tokenizer": {"vocab_size": fit_vocab},
            "packing": {
                "seq_len": eff_seq,
                "shard_tokens": max(eff_seq * 2, 4096),
                "dtype": "uint32" if fit_vocab > 65536 else "uint16",
                "val_splits": [],
                "val_holdout_mb": 0.0,
            },
        },
        "precision_and_kernels": {
            "compute_dtype": compute_dtype,
            "fp8_backend": "none",
            "torch_compile": {"enabled": False},
        },
        "telemetry_and_watchdog": {"eval_val_splits": []},
    }
    return compose("custom", "custom", overrides)


def load_hf_into_model(
    model: DecoderOnlyLM,
    hf_dir: Path,
    *,
    device: torch.device,
    target_dtype: torch.dtype,
    quantize_4bit: bool = False,
    nf4_blocksize: int = 64,
) -> DecoderOnlyLM:
    """Stream HF safetensors shards directly into ``model`` with optional NF4 quantization."""
    shards = iter_hf_safetensors_files(hf_dir)
    hybrid = "hybrid_text" in model.hf_overrides
    target_set = set(DEFAULT_LORA_TARGETS)
    load_mtp = bool(model.mtp_heads and model.hf_overrides.get("native_mtp_available"))
    seen = set()
    param_map = dict(model.named_parameters())

    # Collect biases temporarily if we quantize weights on the fly
    pending_weights: dict[str, torch.Tensor] = {}
    pending_biases: dict[str, torch.Tensor] = {}

    def _assign_tensor(fit_key: str, tensor: torch.Tensor) -> None:
        if fit_key not in param_map:
            return
        if fit_key in seen:
            raise ValueError(f"Duplicate weight {fit_key}")
        expected = param_map[fit_key]
        if tensor.shape != expected.shape or not tensor.is_floating_point():
            raise ValueError(
                f"Wrong shape or precision for {fit_key}: expected {tuple(expected.shape)}, got {tuple(tensor.shape)} {tensor.dtype}"
            )
        seen.add(fit_key)
        if quantize_4bit and fit_key.endswith(".weight"):
            mod_name = fit_key[: -len(".weight")]
            leaf = mod_name.rsplit(".", 1)[-1]
            if leaf in target_set and not mod_name.startswith("mtp_heads."):
                pending_weights[mod_name] = tensor
                return
        if quantize_4bit and fit_key.endswith(".bias"):
            mod_name = fit_key[: -len(".bias")]
            leaf = mod_name.rsplit(".", 1)[-1]
            if leaf in target_set and not mod_name.startswith("mtp_heads."):
                pending_biases[mod_name] = tensor
                return
        if fit_key in param_map:
            p = param_map[fit_key]
            with torch.no_grad():
                dt = torch.float32 if fit_key.endswith((".A_log", ".dt_bias")) else target_dtype
                value = tensor.to(device=device, dtype=dt, copy=True).contiguous()
                parent, _, leaf = fit_key.rpartition(".")
                setattr(
                    model.get_submodule(parent),
                    leaf,
                    torch.nn.Parameter(value, requires_grad=p.requires_grad),
                )

    def _flush_nf4_ready() -> None:
        for mod_name in list(pending_weights.keys()):
            parts = mod_name.split(".")
            parent: Any = model
            for part in parts[:-1]:
                parent = getattr(parent, part)
            orig = getattr(parent, parts[-1])
            if not isinstance(orig, torch.nn.Linear):
                pending_weights.pop(mod_name)
                continue
            needs_bias = orig.bias is not None
            if needs_bias and mod_name not in pending_biases:
                continue
            w = pending_weights.pop(mod_name)
            b = pending_biases.pop(mod_name, None)
            w_dev = w.to(device=device, dtype=target_dtype)
            b_dev = b.to(device=device, dtype=target_dtype) if b is not None else None
            nf4 = NF4Linear.from_weight(
                w_dev, b_dev, blocksize=int(nf4_blocksize), absmax_dtype=target_dtype
            )
            setattr(parent, parts[-1], nf4)
            del w_dev, w

    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for hf_key in f.keys():  # noqa: SIM118 - safetensors safe_open exposes .keys()
                fit_key = hybrid_key(hf_key) if hybrid else _hf_key_to_fit_key(hf_key)
                if not fit_key:
                    continue
                if fit_key.startswith("mtp_heads.") and not load_mtp:
                    continue
                tensor = f.get_tensor(hf_key)
                if hf_key == "mtp.fc.weight":
                    # This checkpoint concatenates embedding,hidden. FIT uses hidden,embedding.
                    tensor = torch.cat(tensor.chunk(2, dim=1)[::-1], dim=1)
                _assign_tensor(fit_key, tensor)
        if quantize_4bit:
            _flush_nf4_ready()

    required = {
        k
        for k in param_map
        if not k.startswith(("mtp_heads.", "loop_")) or (load_mtp and k.startswith("mtp_heads.0."))
    }
    if required - seen:
        raise ValueError(f"Incomplete checkpoint. Missing tensors: {sorted(required - seen)[:5]}")
    model.native_mtp_loaded = load_mtp
    if quantize_4bit and pending_weights:
        for mod_name in list(pending_weights.keys()):
            w = pending_weights.pop(mod_name)
            b = pending_biases.pop(mod_name, None)
            parts = mod_name.split(".")
            parent = model
            for part in parts[:-1]:
                parent = getattr(parent, part)
            w_dev = w.to(device=device, dtype=target_dtype)
            b_dev = b.to(device=device, dtype=target_dtype) if b is not None else None
            setattr(
                parent,
                parts[-1],
                NF4Linear.from_weight(
                    w_dev, b_dev, blocksize=int(nf4_blocksize), absmax_dtype=target_dtype
                ),
            )

    # Move remaining non-quantized params and RoPE buffers to device
    model.mtp_heads.to(dtype=target_dtype)
    model.to(device=device)
    model.pos_emb.inv_freq = model.pos_emb.inv_freq.to(device=device, dtype=torch.float32)
    model.pos_emb._cos_cache = model.pos_emb._cos_cache.to(device=device, dtype=torch.float32)
    model.pos_emb._sin_cache = model.pos_emb._sin_cache.to(device=device, dtype=torch.float32)
    return model


def import_pretrained_hf(
    project_dir: Path | str,
    *,
    source: str,
    source_kind: Literal["hf_hub", "local_dir"] = "hf_hub",
    name: str | None = None,
    hf_token: str | None = None,
    max_seq_len: int = 2048,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Import an external HuggingFace model as a zero-copy FIT pretrained checkpoint."""
    proj = Path(project_dir).resolve()
    tracker = ProgressTracker(step_total=3, eta_scope="job")

    def _emit(payload: dict[str, Any]) -> None:
        if progress_cb is not None:
            progress_cb(payload)

    clean_src = source.strip().strip('"').strip("'")
    if not clean_src:
        raise ValueError("Model repository ID or local directory path is required.")

    _emit(
        tracker.start_phase(
            "resolve",
            "Locating HuggingFace Model",
            step_index=1,
            indeterminate=True,
            message=f"Resolving {clean_src}…",
        )
    )

    if source_kind == "hf_hub":
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", clean_src):
            raise ValueError(
                f"Invalid Hugging Face repo ID {clean_src!r}. Expected format owner/model."
            )
        from huggingface_hub import snapshot_download

        local_path = Path(
            snapshot_download(
                repo_id=clean_src,
                token=(hf_token or "").strip() or None,
                allow_patterns=[
                    "config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "special_tokens_map.json",
                    "*.safetensors",
                    "model.safetensors.index.json",
                ],
            )
        ).resolve()
    else:
        local_path = Path(clean_src).expanduser().resolve()
        if not local_path.is_dir():
            raise FileNotFoundError(f"Local HF model folder not found: {local_path}")

    _emit(
        tracker.start_phase(
            "inspect",
            "Inspecting Architecture & Tokenizer",
            step_index=2,
            indeterminate=True,
            message=f"Reading config.json & safetensors headers from {local_path.name}…",
        )
    )
    info = inspect_hf_model_dir(local_path)
    tok = Tokenizer.from_file(info["tokenizer_path"])
    actual_vocab = int(tok.get_vocab_size())
    if actual_vocab > info["hf_arch"]["vocab_size"]:
        raise ValueError("Tokenizer exceeds model vocabulary. Check the selected files.")
    slug = _slugify(name or clean_src.replace("/", "_"))
    ckpt_id = f"ckpt_pretrained_{slug}"

    proj_cfg = None
    if (proj / "fit.yaml").is_file():
        from fit.config.composer import load_config

        proj_cfg = load_config(proj / "fit.yaml")
    ckpt_root = resolve_storage_paths(proj, proj_cfg)["checkpoints_dir"]
    target_dir = (ckpt_root / f"pretrained_{slug}").resolve()
    if (target_dir / "pretrained_manifest.json").exists():
        raise ValueError(
            "This checkpoint name already exists. Choose another to preserve existing adapters."
        )
    target_dir.mkdir(parents=True, exist_ok=True)

    _emit(
        tracker.start_phase(
            "register",
            "Registering Zero-Copy Pretrained Checkpoint",
            step_index=3,
            indeterminate=True,
            message=f"Writing manifest & tokenizer to {target_dir.name}…",
        )
    )

    shutil.copyfile(info["tokenizer_path"], target_dir / "tokenizer.json")
    fit_cfg = _build_fit_config_for_hf(
        info, max_seq_len=int(max_seq_len), checkpoint_name=f"pretrained_{slug}"
    )
    (target_dir / "config.resolved.yaml").write_text(dump_yaml(fit_cfg), encoding="utf-8")

    manifest = {
        "kind": "pretrained_hf",
        "source_kind": source_kind,
        "source_repo": clean_src if source_kind == "hf_hub" else None,
        "hf_dir": info["hf_dir"],
        "model_type": info["model_type"],
        "architectures": info["architectures"],
        "shard_count": info["shard_count"],
        "total_bytes": info["total_bytes"],
        "tokenizer_vocab_size": actual_vocab,
        "torch_dtype": info["torch_dtype"],
        "hf_arch": info["hf_arch"],
        "imported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (target_dir / "pretrained_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    created_at = manifest["imported_at"]
    posttrain_meta = {
        "stage": "pretrained_hf",
        "checkpoint_id": ckpt_id,
        "run_id": f"pretrained_{slug}",
        "step": 0,
        "tokens_seen": 0,
        "source_repo": manifest["source_repo"],
        "hf_dir": manifest["hf_dir"],
        "model_type": info["model_type"],
        "vocab_size": int(info["hf_arch"]["vocab_size"]),
        "vocab_resized": False,
        "created_at": created_at,
    }
    (target_dir / "posttrain_meta.json").write_text(
        json.dumps(posttrain_meta, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    trainer_state = {
        "checkpoint_id": ckpt_id,
        "run_id": f"pretrained_{slug}",
        "parent_id": None,
        "step": 0,
        "tokens_seen": 0,
        "wall_time_s": 0.0,
        "phase": "pretrained_hf",
        "val_bpb": {},
    }
    (target_dir / "trainer_state.json").write_text(
        json.dumps(trainer_state, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    rel_path = (
        target_dir.relative_to(proj).as_posix()
        if target_dir.is_relative_to(proj)
        else str(target_dir)
    )

    if (proj / "fit.yaml").is_file():
        run_id = f"pretrained_{slug}"
        with closing(storage.TelemetryStorage(proj / "fit.db")) as store:
            from fit.core import lineage

            proj_id = lineage.register_project(store.conn, proj, fit_cfg.model_dump(mode="python"))
            store.create_run(
                run_id=run_id,
                project_id=proj_id,
                name=name or clean_src,
                mode="pretrained_hf",
                model_preset="custom",
                language_preset="custom",
                status="completed",
                parent_checkpoint_id=None,
                device="cpu",
                pid=os.getpid(),
                config_yaml=dump_yaml(fit_cfg),
                env={"model_type": info["model_type"], "source": clean_src},
            )
            store.record_checkpoint(
                checkpoint_id=ckpt_id,
                run_id=run_id,
                step=0,
                tokens_seen=0,
                phase="pretrained_hf",
                path=rel_path,
                parent_id=None,
                val_bpb={},
                disk_bytes=int((target_dir / "tokenizer.json").stat().st_size),
                is_milestone=True,
            )

    _emit(
        tracker.complete(
            f"Imported zero-copy {info['model_type']} checkpoint {ckpt_id} "
            f"({info['hf_arch']['n_layers']}L / {info['hf_arch']['d_model']}d)"
        )
    )
    return {
        "checkpoint_id": ckpt_id,
        "path": str(target_dir),
        "rel_path": rel_path,
        "manifest": manifest,
    }


SUPPORTED_HF_MODEL_TYPES: tuple[str, ...] = (
    "llama",
    "qwen2",
    "qwen3",
    "mistral",
    *HYBRID_TEXT_TYPES,
)


def _estimate_param_count_from_config(hf_cfg: dict[str, Any]) -> int | None:
    try:
        d = int(hf_cfg["hidden_size"])
        L = int(hf_cfg["num_hidden_layers"])
        nh = int(hf_cfg["num_attention_heads"])
        nkv = int(hf_cfg.get("num_key_value_heads", nh))
        hd = int(hf_cfg.get("head_dim") or (d // max(1, nh)))
        mlp = int(hf_cfg.get("intermediate_size") or (4 * d))
        v = int(hf_cfg["vocab_size"])
        tie = bool(hf_cfg.get("tie_word_embeddings", False))
        per_layer = d * (nh * hd * 2 + nkv * hd * 2) + 3 * d * mlp + 2 * d
        return v * d * (1 if tie else 2) + L * per_layer + d
    except (KeyError, TypeError, ValueError):
        return None


def _estimate_vram_gb(param_count: int | None, summary=None) -> dict[str, float] | None:
    if not param_count or param_count <= 0:
        return None
    summary = summary or {}
    table = (
        (summary.get("vocab_size") or 0)
        * (summary.get("d_model") or 0)
        * (1 if summary.get("tie_word_embeddings") else 2)
    )
    gb = float(1024**3)
    return {
        "full_bf16_gb": round((param_count * 8.0) / gb + 0.6, 2),
        "lora_bf16_gb": round((param_count * 2.3) / gb + 0.8, 2),
        "qlora_4bit_gb": round((param_count * 0.58 + min(param_count, table) * 1.42) / gb + 1.0, 2),
    }


def _extract_config_summary(hf_cfg: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(hf_cfg, dict) or not hf_cfg:
        return None
    model_type = str(hf_cfg.get("model_type") or "").lower()
    hf_cfg = {**hf_cfg, **text_config(hf_cfg)}
    d_model = hf_cfg.get("hidden_size")
    n_heads = hf_cfg.get("num_attention_heads")
    head_dim = hf_cfg.get("head_dim")
    if head_dim is None and isinstance(d_model, int) and isinstance(n_heads, int) and n_heads > 0:
        head_dim = d_model // n_heads
    return {
        "model_type": model_type or None,
        "architectures": list(hf_cfg.get("architectures") or []),
        "d_model": int(d_model) if isinstance(d_model, int) else None,
        "n_layers": int(hf_cfg["num_hidden_layers"])
        if isinstance(hf_cfg.get("num_hidden_layers"), int)
        else None,
        "n_heads": int(n_heads) if isinstance(n_heads, int) else None,
        "n_kv_heads": int(hf_cfg.get("num_key_value_heads", n_heads))
        if isinstance(hf_cfg.get("num_key_value_heads", n_heads), int)
        else None,
        "head_dim": int(head_dim) if isinstance(head_dim, int) else None,
        "mlp_hidden_dim": int(hf_cfg["intermediate_size"])
        if isinstance(hf_cfg.get("intermediate_size"), int)
        else None,
        "vocab_size": int(hf_cfg["vocab_size"])
        if isinstance(hf_cfg.get("vocab_size"), int)
        else None,
        "max_position_embeddings": int(hf_cfg["max_position_embeddings"])
        if isinstance(hf_cfg.get("max_position_embeddings"), int)
        else None,
        "mtp_layers": int(hf_cfg.get("mtp_num_hidden_layers") or 0),
        "torch_dtype": str(hf_cfg.get("dtype") or hf_cfg.get("torch_dtype") or "") or None,
        "tie_word_embeddings": bool(hf_cfg.get("tie_word_embeddings", False)),
    }


def _hf_headers(hf_token: str | None) -> dict[str, str]:
    headers = {"Accept": "application/json", "User-Agent": "FIT-Studio/0.2"}
    tok = (hf_token or "").strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


def search_hf_models(
    query: str,
    *,
    limit: int = 24,
    hf_token: str | None = None,
    timeout_s: float = 15.0,
) -> list[dict[str, Any]]:
    """Search Hugging Face Hub for text-generation models without curated presets."""
    clean_q = query.strip()
    eff_limit = max(1, min(int(limit), 50))
    headers = _hf_headers(hf_token)
    params: dict[str, Any] = {
        "filter": "text-generation",
        "sort": "downloads",
        "direction": "-1",
        "limit": eff_limit,
        "full": "true",
    }
    if clean_q:
        params["search"] = clean_q

    items: list[dict[str, Any]] = []
    with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
        resp = client.get("https://huggingface.co/api/models", params=params, headers=headers)
        resp.raise_for_status()
        raw = resp.json()
        if isinstance(raw, list):
            items.extend(x for x in raw if isinstance(x, dict))

        # If the user typed an exact owner/repo ID that wasn't in top search results, fetch it directly.
        if re.fullmatch(r"[\w.-]+/[\w.-]+", clean_q):
            existing = {str(x.get("id") or x.get("modelId") or "").lower() for x in items}
            if clean_q.lower() not in existing:
                exact_resp = client.get(
                    f"https://huggingface.co/api/models/{clean_q}", headers=headers
                )
                if exact_resp.status_code == 200:
                    exact_data = exact_resp.json()
                    if isinstance(exact_data, dict):
                        items.insert(0, exact_data)

    results: list[dict[str, Any]] = []
    for item in items:
        repo_id = str(item.get("id") or item.get("modelId") or "").strip()
        if not repo_id:
            continue
        cfg_meta = item.get("config") if isinstance(item.get("config"), dict) else {}
        model_type = str(cfg_meta.get("model_type") or "").lower()
        st_meta = item.get("safetensors") if isinstance(item.get("safetensors"), dict) else {}
        st_params = st_meta.get("parameters") if isinstance(st_meta.get("parameters"), dict) else {}
        tags = [str(t) for t in (item.get("tags") or []) if isinstance(t, str)]
        total_params = int(st_meta["total"]) if isinstance(st_meta.get("total"), int) else None
        results.append(
            {
                "repo_id": repo_id,
                "downloads": int(item.get("downloads") or 0),
                "likes": int(item.get("likes") or 0),
                "gated": bool(item.get("gated")),
                "private": bool(item.get("private")),
                "pipeline_tag": str(item.get("pipeline_tag") or ""),
                "library_name": str(item.get("library_name") or ""),
                "model_type": model_type or None,
                "architectures": list(cfg_meta.get("architectures") or []),
                "has_safetensors": bool(st_meta) or ("safetensors" in tags),
                "param_count": total_params,
                "dtypes": list(st_params.keys()),
                "last_modified": str(item.get("lastModified") or ""),
                "compatible_hint": (
                    "native"
                    if model_type in SUPPORTED_HF_MODEL_TYPES
                    else ("unknown" if not model_type else "unsupported")
                ),
            }
        )
    return results


def inspect_hf_repo_remote(
    repo_id: str,
    *,
    hf_token: str | None = None,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Auto-detect available weight files, tokenizer, architecture, and VRAM for an HF repo."""
    clean_id = repo_id.strip().strip('"').strip("'")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", clean_id):
        raise ValueError(f"Invalid Hugging Face repo ID {clean_id!r}. Expected format owner/model.")
    headers = _hf_headers(hf_token)

    with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
        meta_resp = client.get(
            f"https://huggingface.co/api/models/{clean_id}",
            params={"blobs": "true"},
            headers=headers,
        )
        if meta_resp.status_code == 404:
            raise FileNotFoundError(f"Hugging Face repo not found: {clean_id}")
        if meta_resp.status_code in (401, 403):
            raise PermissionError(
                f"Access denied for {clean_id}. Provide a valid Hugging Face token."
            )
        meta_resp.raise_for_status()
        meta = meta_resp.json()

        # Best-effort fetch of config.json for full layer/head/MLP dimensions
        full_cfg: dict[str, Any] = (
            dict(meta.get("config")) if isinstance(meta.get("config"), dict) else {}
        )
        gated_access_required = False
        try:
            cfg_resp = client.get(
                f"https://huggingface.co/{clean_id}/resolve/main/config.json",
                headers=headers,
            )
            if cfg_resp.status_code == 200:
                parsed_cfg = cfg_resp.json()
                if isinstance(parsed_cfg, dict):
                    full_cfg.update(parsed_cfg)
            elif cfg_resp.status_code in (401, 403):
                gated_access_required = True
        except Exception:  # noqa: BLE001, S110 - config.json fetch is optional enrichment
            pass

    siblings = meta.get("siblings") if isinstance(meta.get("siblings"), list) else []
    all_st: list[dict[str, Any]] = []
    root_st: list[dict[str, Any]] = []
    gguf_files: list[dict[str, Any]] = []
    pytorch_bin_files: list[dict[str, Any]] = []
    root_names: set[str] = set()

    for sib in siblings:
        if not isinstance(sib, dict):
            continue
        fname = str(sib.get("rfilename") or "")
        if not fname:
            continue
        lfs = sib.get("lfs") if isinstance(sib.get("lfs"), dict) else {}
        size_bytes = int(lfs.get("size") or sib.get("size") or 0)
        is_root = "/" not in fname
        if is_root:
            root_names.add(fname)
        low = fname.lower()
        if low.endswith(".safetensors"):
            entry = {"filename": fname, "size_bytes": size_bytes}
            all_st.append(entry)
            if is_root:
                root_st.append(entry)
        elif low.endswith(".gguf"):
            gguf_files.append({"filename": fname, "size_bytes": size_bytes})
        elif low.endswith(".bin") and "pytorch_model" in low:
            pytorch_bin_files.append({"filename": fname, "size_bytes": size_bytes})

    active_st = root_st if root_st else all_st
    st_total_bytes = sum(int(f["size_bytes"]) for f in active_st)
    st_meta = meta.get("safetensors") if isinstance(meta.get("safetensors"), dict) else {}
    st_params = st_meta.get("parameters") if isinstance(st_meta.get("parameters"), dict) else {}
    dtypes = list(st_params.keys())

    cfg_summary = _extract_config_summary(full_cfg)
    model_type = (cfg_summary or {}).get("model_type")
    param_count = (
        int(st_meta["total"])
        if isinstance(st_meta.get("total"), int) and st_meta["total"] > 0
        else _estimate_param_count_from_config(full_cfg)
    )
    if not param_count and st_total_bytes > 0:
        param_count = st_total_bytes // 2

    has_tokenizer_json = "tokenizer.json" in root_names
    has_config_json = "config.json" in root_names
    is_gated = bool(meta.get("gated"))

    notes: list[str] = []
    compatible = True
    if not active_st:
        compatible = False
        if gguf_files:
            notes.append(
                f"Detected {len(gguf_files)} GGUF file(s) but no safetensors weights. "
                "FIT requires safetensors weights for training/tuning."
            )
        elif pytorch_bin_files:
            notes.append(
                f"Detected {len(pytorch_bin_files)} legacy PyTorch .bin shard(s) only; "
                "convert or select a safetensors repo."
            )
        else:
            notes.append("No safetensors weight files detected in this repository.")
    if not has_tokenizer_json:
        compatible = False
        notes.append(
            "Missing root tokenizer.json (required by FIT's pure-PyTorch tokenizer loader)."
        )
    if not has_config_json:
        compatible = False
        notes.append("Missing config.json.")
    if model_type and model_type not in SUPPORTED_HF_MODEL_TYPES:
        compatible = False
        notes.append(
            f"Architecture model_type={model_type!r} is not yet natively supported "
            f"(supported: {', '.join(SUPPORTED_HF_MODEL_TYPES)})."
        )
    if full_cfg.get("quantization_config") or text_config(full_cfg).get("quantization_config"):
        compatible = False
        notes.append("Choose floating-point safetensors. FIT applies NF4 during QLoRA loading.")
    if model_type in HYBRID_TEXT_TYPES:
        notes.append(
            "Dense text only. Vision and audio are excluded. Use short sequences for the first memory check."
        )
        if (cfg_summary or {}).get("mtp_layers"):
            notes.append(
                "The configuration declares an MTP head. Select two predictions to load it when present."
            )
    if gated_access_required:
        notes.append("Repository is gated — provide an authorized Hugging Face token to import.")
    elif is_gated and not hf_token:
        notes.append(
            "Repository is gated — you will need a Hugging Face token with access granted."
        )

    if compatible and not notes:
        notes.append(
            f"Ready for zero-copy FIT import ({model_type or 'transformer'}, "
            f"{len(active_st)} safetensors shard(s))."
        )

    max_pos = (cfg_summary or {}).get("max_position_embeddings") or 2048
    suggested_name = _slugify(clean_id.split("/")[-1].lower())

    return {
        "source_kind": "hf_hub",
        "source": clean_id,
        "repo_id": clean_id,
        "gated": is_gated,
        "gated_access_required": gated_access_required,
        "downloads": int(meta.get("downloads") or 0),
        "likes": int(meta.get("likes") or 0),
        "compatible": compatible,
        "compatibility_notes": notes,
        "has_config_json": has_config_json,
        "has_tokenizer_json": has_tokenizer_json,
        "safetensors": {
            "shard_count": len(active_st),
            "total_bytes": st_total_bytes,
            "dtypes": dtypes
            or (
                [(cfg_summary or {}).get("torch_dtype")]
                if (cfg_summary or {}).get("torch_dtype")
                else []
            ),
            "param_count": param_count,
            "files": active_st[:16],
        },
        "gguf_files": gguf_files[:16],
        "pytorch_bin_files": pytorch_bin_files[:16],
        "config_summary": cfg_summary,
        "vram_estimates": _estimate_vram_gb(param_count, cfg_summary),
        "suggested_name": suggested_name,
        "suggested_max_seq_len": min(max(256, int(max_pos)), 4096),
    }


def inspect_pretrained_source(
    source: str,
    *,
    source_kind: Literal["hf_hub", "local_dir"] = "hf_hub",
    hf_token: str | None = None,
) -> dict[str, Any]:
    """Unified auto-detection for either a Hugging Face Hub repo or a local model folder."""
    clean_src = source.strip().strip('"').strip("'")
    if not clean_src:
        raise ValueError("Provide a Hugging Face repo ID or local folder path.")
    if source_kind == "hf_hub":
        return inspect_hf_repo_remote(clean_src, hf_token=hf_token)

    folder = Path(clean_src).expanduser().resolve()
    if not folder.is_dir():
        raise FileNotFoundError(f"Local folder not found: {folder}")

    st_files = [
        {"filename": p.name, "size_bytes": int(p.stat().st_size)}
        for p in sorted(folder.glob("*.safetensors"))
    ]
    gguf_files = [
        {"filename": p.name, "size_bytes": int(p.stat().st_size)}
        for p in sorted(folder.glob("*.gguf"))
    ]
    bin_files = [
        {"filename": p.name, "size_bytes": int(p.stat().st_size)}
        for p in sorted(folder.glob("pytorch_model*.bin"))
    ]
    has_cfg = (folder / "config.json").is_file()
    has_tok = (folder / "tokenizer.json").is_file()
    hf_cfg: dict[str, Any] = {}
    if has_cfg:
        try:
            hf_cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            hf_cfg = {}

    cfg_summary = _extract_config_summary(hf_cfg)
    model_type = (cfg_summary or {}).get("model_type")
    total_bytes = sum(int(f["size_bytes"]) for f in st_files)
    param_count = _estimate_param_count_from_config(hf_cfg) or (
        total_bytes // 2 if total_bytes > 0 else None
    )

    notes: list[str] = []
    compatible = True
    if not st_files:
        compatible = False
        notes.append("No *.safetensors files found in this folder.")
    if not has_tok:
        compatible = False
        notes.append("Missing tokenizer.json in this folder.")
    if not has_cfg:
        compatible = False
        notes.append("Missing config.json in this folder.")
    if model_type and model_type not in SUPPORTED_HF_MODEL_TYPES:
        compatible = False
        notes.append(
            f"Unsupported model_type={model_type!r} (supported: {', '.join(SUPPORTED_HF_MODEL_TYPES)})."
        )
    if hf_cfg.get("quantization_config") or text_config(hf_cfg).get("quantization_config"):
        compatible = False
        notes.append("Choose floating-point safetensors. FIT applies NF4 during QLoRA loading.")
    if model_type in HYBRID_TEXT_TYPES:
        notes.append(
            "Dense text only. Vision and audio are excluded. Use short sequences for the first memory check."
        )
        if (cfg_summary or {}).get("mtp_layers"):
            notes.append(
                "The configuration declares an MTP head. Select two predictions to load it when present."
            )
    if compatible:
        notes.append(
            f"Ready for zero-copy FIT import ({model_type or 'transformer'}, "
            f"{len(st_files)} safetensors shard(s))."
        )

    max_pos = (cfg_summary or {}).get("max_position_embeddings") or 2048
    return {
        "source_kind": "local_dir",
        "source": str(folder),
        "repo_id": None,
        "gated": False,
        "gated_access_required": False,
        "downloads": None,
        "likes": None,
        "compatible": compatible,
        "compatibility_notes": notes,
        "has_config_json": has_cfg,
        "has_tokenizer_json": has_tok,
        "safetensors": {
            "shard_count": len(st_files),
            "total_bytes": total_bytes,
            "dtypes": [(cfg_summary or {}).get("torch_dtype")]
            if (cfg_summary or {}).get("torch_dtype")
            else [],
            "param_count": param_count,
            "files": st_files[:16],
        },
        "gguf_files": gguf_files[:16],
        "pytorch_bin_files": bin_files[:16],
        "config_summary": cfg_summary,
        "vram_estimates": _estimate_vram_gb(param_count, cfg_summary),
        "suggested_name": _slugify(folder.name.lower()),
        "suggested_max_seq_len": min(max(256, int(max_pos)), 4096),
    }


__all__ = [
    "POPULAR_PRETRAINED_MODELS",
    "SUPPORTED_HF_MODEL_TYPES",
    "import_pretrained_hf",
    "inspect_hf_model_dir",
    "inspect_hf_repo_remote",
    "inspect_pretrained_source",
    "load_hf_into_model",
    "search_hf_models",
]
