"""Torch-free exact parameter count, FLOPs/token, and VRAM budget estimator for FIT."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fit.config.schema import FitConfig

_BYTES_PER_GB = 1024**3


def _coerce_config_dict(config: FitConfig | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(config, FitConfig):
        return config.model_dump(mode="python")
    if isinstance(config, Mapping):
        return dict(config)
    raise TypeError(f"Expected FitConfig or mapping, got {type(config).__name__}")


def _norm_param_count(norm_type: str, d_model: int) -> int:
    if norm_type == "rmsnorm":
        return d_model
    if norm_type == "layernorm":
        return 2 * d_model
    if norm_type == "dynamic_tanh":
        # alpha (1) + weight (d_model) + bias (d_model)
        return 2 * d_model + 1
    raise ValueError(f"Unsupported norm_type {norm_type!r}")


def _resolve_loop_span(model: Mapping[str, Any]) -> tuple[int, int, int]:
    """Return `(loop_count, loop_start, loop_end)` for Looped Transformer accounting."""
    loop_count = max(1, int(model.get("loop_count", 1)))
    n_layers = int(model["n_layers"])
    if loop_count <= 1:
        return (1, 0, 0)
    default_start = 1 if n_layers >= 3 else 0
    default_end = n_layers - 1 if n_layers >= 3 else n_layers
    raw_start = model.get("loop_start_layer")
    raw_end = model.get("loop_end_layer")
    start = default_start if raw_start is None else int(raw_start)
    end = default_end if raw_end is None else int(raw_end)
    return (loop_count, start, end)


def count_parameters(config: FitConfig | Mapping[str, Any]) -> dict[str, Any]:
    """Compute exact parameter counts matching ``DecoderOnlyLM`` to the single integer."""
    cfg = _coerce_config_dict(config)
    model = cfg["model"]
    tok = cfg["data"]["tokenizer"]

    vocab_size = int(tok["vocab_size"])
    d_model = int(model["d_model"])
    n_layers = int(model["n_layers"])
    n_heads = int(model["n_heads"])
    n_kv_heads = int(model["n_kv_heads"])
    head_dim = int(model["head_dim"])
    mlp_hidden_dim = int(model["mlp_hidden_dim"])
    mlp_type = str(model["mlp_type"])
    norm_type = str(model["norm_type"])
    qk_norm = bool(model["qk_norm"])
    tie_embeddings = bool(model["tie_embeddings"])

    loop_count, loop_start, loop_end = _resolve_loop_span(model)
    loop_step_embedding = bool(model.get("loop_step_embedding", True))
    loop_gate = bool(model.get("loop_gate", False))
    mtp_num_predict = max(1, int(model.get("mtp_num_predict", 1)))
    n_mtp = max(0, mtp_num_predict - 1)

    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim

    embed_tokens = vocab_size * d_model
    lm_head = 0 if tie_embeddings else vocab_size * d_model

    per_layer_attn_q = d_model * q_dim
    per_layer_attn_k = d_model * kv_dim
    per_layer_attn_v = d_model * kv_dim
    per_layer_attn_o = q_dim * d_model
    per_layer_qk_norm = 2 * head_dim if qk_norm else 0

    if mlp_type in ("swiglu", "geglu"):
        per_layer_mlp_gate = d_model * mlp_hidden_dim
        per_layer_mlp_up = d_model * mlp_hidden_dim
        per_layer_mlp_down = mlp_hidden_dim * d_model
    elif mlp_type == "relu2":
        per_layer_mlp_gate = 0
        per_layer_mlp_up = d_model * mlp_hidden_dim
        per_layer_mlp_down = mlp_hidden_dim * d_model
    else:
        raise ValueError(f"Unsupported mlp_type {mlp_type!r}")

    single_norm = _norm_param_count(norm_type, d_model)
    per_layer_norms = 2 * single_norm
    final_norm = single_norm

    per_layer_2d = (
        per_layer_attn_q
        + per_layer_attn_k
        + per_layer_attn_v
        + per_layer_attn_o
        + per_layer_mlp_gate
        + per_layer_mlp_up
        + per_layer_mlp_down
    )
    per_layer_total = per_layer_2d + per_layer_qk_norm + per_layer_norms

    attn_q = n_layers * per_layer_attn_q
    attn_k = n_layers * per_layer_attn_k
    attn_v = n_layers * per_layer_attn_v
    attn_o = n_layers * per_layer_attn_o
    qk_norm_total = n_layers * per_layer_qk_norm
    attn_matrices = attn_q + attn_k + attn_v + attn_o
    attn_total = attn_matrices + qk_norm_total

    mlp_gate = n_layers * per_layer_mlp_gate
    mlp_up = n_layers * per_layer_mlp_up
    mlp_down = n_layers * per_layer_mlp_down
    mlp_total = mlp_gate + mlp_up + mlp_down

    layer_norms_total = n_layers * per_layer_norms
    norms_total = layer_norms_total + final_norm

    # Looped Transformer controls (step embeddings + optional residual gates)
    loop_step_params = (loop_count - 1) * d_model if (loop_count > 1 and loop_step_embedding) else 0
    loop_gate_params = (loop_count - 1) if (loop_count > 1 and loop_gate) else 0
    loop_total = loop_step_params + loop_gate_params

    # Sequential MTP modules (each has norm_h, norm_e, proj[2d->d], 1 TransformerBlock, final_norm)
    per_mtp_proj = 2 * d_model * d_model
    per_mtp_norms = 3 * single_norm
    per_mtp_2d = per_mtp_proj + per_layer_2d
    per_mtp_total = per_mtp_proj + per_layer_total + per_mtp_norms
    mtp_matrix_2d = n_mtp * per_mtp_2d
    mtp_total = n_mtp * per_mtp_total

    matrix_2d = attn_matrices + mlp_total + mtp_matrix_2d
    non_embedding = attn_total + mlp_total + norms_total + lm_head + loop_total + mtp_total
    total = embed_tokens + non_embedding
    other_params = total - matrix_2d

    core_layers = max(0, loop_end - loop_start) if loop_count > 1 else 0
    effective_depth = n_layers + (loop_count - 1) * core_layers

    breakdown: dict[str, Any] = {
        "embedding": {
            "total": embed_tokens,
            "embed_tokens": embed_tokens,
        },
        "attention": {
            "total": attn_total,
            "q_proj": attn_q,
            "k_proj": attn_k,
            "v_proj": attn_v,
            "o_proj": attn_o,
            "qk_norm": qk_norm_total,
        },
        "mlp": {
            "total": mlp_total,
            "gate_proj": mlp_gate,
            "up_proj": mlp_up,
            "down_proj": mlp_down,
        },
        "norms": {
            "total": norms_total,
            "layer_norms": layer_norms_total,
            "final_norm": final_norm,
        },
        "lm_head": {
            "total": lm_head,
        },
    }
    if loop_total > 0:
        breakdown["loop_controls"] = {
            "total": loop_total,
            "step_embed": loop_step_params,
            "gates": loop_gate_params,
        }
    if mtp_total > 0:
        breakdown["mtp_heads"] = {
            "total": mtp_total,
            "count": n_mtp,
            "proj": n_mtp * per_mtp_proj,
            "blocks": n_mtp * per_layer_total,
            "norms": n_mtp * per_mtp_norms,
        }

    return {
        "total": total,
        "non_embedding": non_embedding,
        "matrix_2d": matrix_2d,
        "other_params": other_params,
        "tied_embeddings": tie_embeddings,
        "vocab_size": vocab_size,
        "per_layer": per_layer_total,
        "loop_count": loop_count,
        "effective_depth": effective_depth,
        "mtp_num_predict": mtp_num_predict,
        "breakdown": breakdown,
    }


def estimate_flops_per_token(config: FitConfig | Mapping[str, Any]) -> dict[str, Any]:
    """Compute nominal 6N vs exact forward+backward FLOPs/token (including loops, MTP, attention & LM head)."""
    cfg = _coerce_config_dict(config)
    params = count_parameters(cfg)
    model = cfg["model"]
    tok = cfg["data"]["tokenizer"]
    packing = cfg["data"]["packing"]
    sched = cfg["optimizer"]["schedule"]

    vocab_size = int(tok["vocab_size"])
    d_model = int(model["d_model"])
    n_layers = int(model["n_layers"])
    n_heads = int(model["n_heads"])
    n_kv_heads = int(model["n_kv_heads"])
    head_dim = int(model["head_dim"])
    mlp_hidden_dim = int(model["mlp_hidden_dim"])
    mlp_type = str(model["mlp_type"])
    seq_len = int(packing["seq_len"])
    total_tokens = int(sched["total_tokens"])

    loop_count, loop_start, loop_end = _resolve_loop_span(model)
    core_layers = max(0, loop_end - loop_start) if loop_count > 1 else 0
    effective_trunk_layers = n_layers + (loop_count - 1) * core_layers
    n_mtp = max(0, max(1, int(model.get("mtp_num_predict", 1))) - 1)

    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    per_layer_attn_2d = 2 * d_model * q_dim + 2 * d_model * kv_dim
    per_layer_mlp_2d = (3 if mlp_type in ("swiglu", "geglu") else 2) * d_model * mlp_hidden_dim
    per_layer_2d = per_layer_attn_2d + per_layer_mlp_2d

    trunk_linear_2d = effective_trunk_layers * per_layer_2d
    mtp_linear_2d = n_mtp * (2 * d_model * d_model + per_layer_2d)
    linear_flops_per_tok = 6 * (trunk_linear_2d + mtp_linear_2d)

    lm_head_linear = (1 + n_mtp) * vocab_size * d_model
    lm_head_flops_per_tok = 6 * lm_head_linear
    # Causal self-attention across executed trunk layers + MTP blocks
    attention_flops_per_tok = 6 * (effective_trunk_layers + n_mtp) * d_model * seq_len
    exact_flops_per_tok = linear_flops_per_tok + lm_head_flops_per_tok + attention_flops_per_tok

    approx_6n_total = 6 * int(params["total"])
    approx_6n_non_embed = 6 * int(params["non_embedding"])

    return {
        "seq_len": seq_len,
        "effective_depth": effective_trunk_layers,
        "approx_6n_total": approx_6n_total,
        "approx_6n_non_embed": approx_6n_non_embed,
        "linear_flops_per_tok": linear_flops_per_tok,
        "lm_head_flops_per_tok": lm_head_flops_per_tok,
        "attention_flops_per_tok": attention_flops_per_tok,
        "exact_flops_per_tok": exact_flops_per_tok,
        "total_training_flops_exact": exact_flops_per_tok * total_tokens,
        "total_training_flops_6n": approx_6n_total * total_tokens,
    }


def _resolve_estimate_micro_batch(cfg: dict[str, Any], micro_batch_size: int | None) -> int:
    if micro_batch_size is not None:
        return max(1, int(micro_batch_size))
    raw_mbs = cfg["optimizer"]["batch"]["micro_batch_size"]
    if isinstance(raw_mbs, int):
        return max(1, raw_mbs)
    seq_len = int(cfg["data"]["packing"]["seq_len"])
    target_tokens = int(cfg["optimizer"]["batch"]["target_tokens_per_step"])
    return min(4, max(1, target_tokens // seq_len))


def estimate_vram(
    config: FitConfig | Mapping[str, Any],
    *,
    micro_batch_size: int | None = None,
    gpu_vram_gb: float = 16.0,
) -> dict[str, Any]:
    """Estimate static + activation VRAM breakdown against physical ceiling and 88% safety mark."""
    cfg = _coerce_config_dict(config)
    params = count_parameters(cfg)
    model = cfg["model"]
    prec = cfg["precision_and_kernels"]
    opt = cfg["optimizer"]
    tok = cfg["data"]["tokenizer"]
    packing = cfg["data"]["packing"]

    vocab_size = int(tok["vocab_size"])
    seq_len = int(packing["seq_len"])
    d_model = int(model["d_model"])
    n_layers = int(model["n_layers"])
    n_heads = int(model["n_heads"])
    n_kv_heads = int(model["n_kv_heads"])
    head_dim = int(model["head_dim"])
    mlp_hidden_dim = int(model["mlp_hidden_dim"])

    mbs = _resolve_estimate_micro_batch(cfg, micro_batch_size)
    compute_dtype = str(prec["compute_dtype"])
    bytes_per_elem = 2 if compute_dtype == "bfloat16" else 4
    fp8_backend = str(prec["fp8_backend"])

    total_params = int(params["total"])
    matrix_2d = int(params["matrix_2d"])
    other_params = int(params["other_params"])

    # Weights & gradients
    weights_bytes = total_params * bytes_per_elem
    gradients_bytes = total_params * bytes_per_elem

    # Optimizer states: NorMuon/Muon stores 1 momentum buffer + per-neuron variance (~1.1x param);
    # AdamW stores fp32 master copy (if bf16) + m + v (8..12 bytes); AdamW 8-bit stores ~2 bytes/param.
    opt_2d_plugin = str(opt["matrix_2d"]["plugin"])
    if opt_2d_plugin == "normuon":
        opt_2d_bytes = int(matrix_2d * (bytes_per_elem + 0.25))
    elif opt_2d_plugin == "muon":
        opt_2d_bytes = matrix_2d * bytes_per_elem
    elif opt_2d_plugin == "adamw_8bit":
        opt_2d_bytes = matrix_2d * 2
    elif opt_2d_plugin == "lion":
        opt_2d_bytes = matrix_2d * bytes_per_elem
    else:
        opt_2d_bytes = matrix_2d * (12 if compute_dtype == "bfloat16" else 8)

    opt_other_plugin = str(opt["other_params"]["plugin"])
    if opt_other_plugin == "adamw_8bit":
        opt_other_bytes = other_params * (4 if compute_dtype == "bfloat16" else 2)
    elif opt_other_plugin == "lion":
        opt_other_bytes = other_params * bytes_per_elem
    else:
        opt_other_bytes = other_params * (12 if compute_dtype == "bfloat16" else 8)
    optimizer_bytes = opt_2d_bytes + opt_other_bytes

    # Logits memory: chunked CE avoids materializing [B, S, V] FP32 logits
    fused_ce = str(prec["fused_kernels"]["fused_linear_ce"])
    force_eager = bool(prec["force_eager_parity"])
    if force_eager or fused_ce == "eager":
        logits_bytes = mbs * seq_len * vocab_size * 4
    else:
        chunk_tokens = min(1024, mbs * seq_len)
        logits_bytes = chunk_tokens * vocab_size * 4

    # Activation memory per layer across checkpointing modes
    ckpt_mode = str(prec["grad_checkpointing"])
    if ckpt_mode == "auto":
        effective_ckpt = "selective"
    else:
        effective_ckpt = ckpt_mode

    bs = mbs * seq_len
    per_layer_boundary = bs * d_model * bytes_per_elem
    per_layer_attn_proj = bs * (2 * n_heads + 2 * n_kv_heads) * head_dim * bytes_per_elem
    per_layer_mlp = bs * (3 * mlp_hidden_dim + d_model) * bytes_per_elem
    per_layer_full = per_layer_boundary + per_layer_attn_proj + per_layer_mlp

    loop_count, loop_start, loop_end = _resolve_loop_span(model)
    core_layers = max(0, loop_end - loop_start) if loop_count > 1 else 0
    n_mtp = max(0, max(1, int(model.get("mtp_num_predict", 1))) - 1)
    effective_layers = n_layers + (loop_count - 1) * core_layers + n_mtp

    if effective_ckpt == "none":
        activations_bytes = effective_layers * per_layer_full
    elif effective_ckpt == "selective":
        # Store block boundaries + MLP intermediates or recompute attention; ~40% of uncheckpointed
        activations_bytes = (
            effective_layers * (per_layer_boundary + per_layer_mlp // 2) + per_layer_full
        )
    else:  # full
        # Store 1 hidden state per layer boundary + 1 active layer workspace
        activations_bytes = effective_layers * per_layer_boundary + per_layer_full

    cuda_overhead_bytes = int(0.45 * _BYTES_PER_GB)
    total_bytes = (
        weights_bytes
        + gradients_bytes
        + optimizer_bytes
        + logits_bytes
        + activations_bytes
        + cuda_overhead_bytes
    )

    total_gb = total_bytes / _BYTES_PER_GB
    safety_limit_gb = gpu_vram_gb * 0.88

    components = [
        {"name": "Weights", "bytes": weights_bytes, "gb": round(weights_bytes / _BYTES_PER_GB, 4)},
        {
            "name": "Gradients",
            "bytes": gradients_bytes,
            "gb": round(gradients_bytes / _BYTES_PER_GB, 4),
        },
        {
            "name": "Optimizer States",
            "bytes": optimizer_bytes,
            "gb": round(optimizer_bytes / _BYTES_PER_GB, 4),
        },
        {"name": "Logits", "bytes": logits_bytes, "gb": round(logits_bytes / _BYTES_PER_GB, 4)},
        {
            "name": "Activations",
            "bytes": activations_bytes,
            "gb": round(activations_bytes / _BYTES_PER_GB, 4),
        },
        {
            "name": "CUDA Context",
            "bytes": cuda_overhead_bytes,
            "gb": round(cuda_overhead_bytes / _BYTES_PER_GB, 4),
        },
    ]

    alignment_dims = {
        "vocab_size": vocab_size,
        "d_model": d_model,
        "head_dim": head_dim,
        "mlp_hidden_dim": mlp_hidden_dim,
    }
    fp8_aligned = all(val % 16 == 0 for val in alignment_dims.values())

    return {
        "gpu_vram_gb": round(gpu_vram_gb, 3),
        "safety_limit_gb": round(safety_limit_gb, 3),
        "total_bytes": total_bytes,
        "total_gb": round(total_gb, 4),
        "fits_safety": total_gb <= safety_limit_gb,
        "fits_physical": total_gb <= gpu_vram_gb,
        "micro_batch_size": mbs,
        "effective_grad_checkpointing": effective_ckpt,
        "compute_dtype": compute_dtype,
        "fp8_backend": fp8_backend,
        "vocab_fp8_aligned": vocab_size % 16 == 0,
        "all_dims_fp8_aligned": fp8_aligned,
        "components": components,
    }


def analyze_config(
    config: FitConfig | Mapping[str, Any],
    *,
    micro_batch_size: int | None = None,
    gpu_vram_gb: float = 16.0,
) -> dict[str, Any]:
    """Return combined parameter, FLOPs/token, and VRAM budget analysis for a FIT config."""
    return {
        "parameters": count_parameters(config),
        "flops": estimate_flops_per_token(config),
        "vram": estimate_vram(config, micro_batch_size=micro_batch_size, gpu_vram_gb=gpu_vram_gb),
    }
