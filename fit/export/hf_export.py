"""HuggingFace LlamaForCausalLM / Qwen2ForCausalLM safetensors exporter and loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from fit.config.composer import compose, load_config
from fit.config.schema import FitConfig
from fit.core import lineage
from fit.core.progress import ProgressCallback, ProgressTracker
from fit.modeling.transformer import DecoderOnlyLM


def iter_hf_safetensors_files(folder: Path) -> list[Path]:
    """Return ordered safetensors files supporting single and sharded HF checkpoints."""
    root = Path(folder).resolve()
    single = root / "model.safetensors"
    if single.is_file():
        return [single]
    index_file = root / "model.safetensors.index.json"
    if index_file.is_file():
        index_data = json.loads(index_file.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map") or {}
        seen: list[Path] = []
        seen_names: set[str] = set()
        for rel_name in weight_map.values():
            clean = str(rel_name)
            if clean in seen_names:
                continue
            seen_names.add(clean)
            shard = (root / clean).resolve()
            if not shard.is_relative_to(root):
                raise ValueError(f"Refusing safetensors shard outside model folder: {shard}")
            if not shard.is_file():
                raise FileNotFoundError(f"Missing referenced safetensors shard: {shard}")
            seen.append(shard)
        if seen:
            return seen
    shards = sorted(root.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {root}")
    return shards


def load_hf_safetensors(folder: Path, *, device: str = "cpu") -> dict[str, torch.Tensor]:
    """Load single or sharded HuggingFace safetensors tensors into one state dict."""
    merged: dict[str, torch.Tensor] = {}
    for shard in iter_hf_safetensors_files(folder):
        merged.update(load_file(str(shard), device=device))
    return merged


def _fit_to_hf_state_dict(
    fit_sd: dict[str, torch.Tensor],
    cfg: FitConfig,
    *,
    on_layer: Any = None,
) -> dict[str, torch.Tensor]:
    hf_sd: dict[str, torch.Tensor] = {}
    hf_sd["model.embed_tokens.weight"] = fit_sd["embed_tokens.weight"].contiguous().clone()

    n_layers = int(cfg.model.n_layers)
    for idx in range(n_layers):
        p_in = f"layers.{idx}."
        p_out = f"model.layers.{idx}."
        mapping = {
            f"{p_in}norm1.weight": f"{p_out}input_layernorm.weight",
            f"{p_in}norm1.bias": f"{p_out}input_layernorm.bias",
            f"{p_in}norm1.alpha": f"{p_out}input_layernorm.alpha",
            f"{p_in}norm2.weight": f"{p_out}post_attention_layernorm.weight",
            f"{p_in}norm2.bias": f"{p_out}post_attention_layernorm.bias",
            f"{p_in}norm2.alpha": f"{p_out}post_attention_layernorm.alpha",
            f"{p_in}attn.q_proj.weight": f"{p_out}self_attn.q_proj.weight",
            f"{p_in}attn.q_proj.bias": f"{p_out}self_attn.q_proj.bias",
            f"{p_in}attn.k_proj.weight": f"{p_out}self_attn.k_proj.weight",
            f"{p_in}attn.k_proj.bias": f"{p_out}self_attn.k_proj.bias",
            f"{p_in}attn.v_proj.weight": f"{p_out}self_attn.v_proj.weight",
            f"{p_in}attn.v_proj.bias": f"{p_out}self_attn.v_proj.bias",
            f"{p_in}attn.o_proj.weight": f"{p_out}self_attn.o_proj.weight",
            f"{p_in}attn.q_norm.weight": f"{p_out}self_attn.q_norm.weight",
            f"{p_in}attn.k_norm.weight": f"{p_out}self_attn.k_norm.weight",
            f"{p_in}mlp.gate_proj.weight": f"{p_out}mlp.gate_proj.weight",
            f"{p_in}mlp.up_proj.weight": f"{p_out}mlp.up_proj.weight",
            f"{p_in}mlp.down_proj.weight": f"{p_out}mlp.down_proj.weight",
        }
        for src_k, dst_k in mapping.items():
            if src_k in fit_sd:
                hf_sd[dst_k] = fit_sd[src_k].contiguous().clone()
        if on_layer is not None:
            on_layer(idx + 1, n_layers)

    hf_sd["model.norm.weight"] = fit_sd["final_norm.weight"].contiguous().clone()
    if "final_norm.bias" in fit_sd:
        hf_sd["model.norm.bias"] = fit_sd["final_norm.bias"].contiguous().clone()
    if "final_norm.alpha" in fit_sd:
        hf_sd["model.norm.alpha"] = fit_sd["final_norm.alpha"].contiguous().clone()

    # When tie_embeddings=True, omit lm_head.weight from safetensors to avoid shared-memory errors.
    if not cfg.model.tie_embeddings and "lm_head.weight" in fit_sd:
        hf_sd["lm_head.weight"] = fit_sd["lm_head.weight"].contiguous().clone()

    return hf_sd


def _hf_to_fit_state_dict(
    hf_sd: dict[str, torch.Tensor], cfg: FitConfig
) -> dict[str, torch.Tensor]:
    fit_sd: dict[str, torch.Tensor] = {}
    fit_sd["embed_tokens.weight"] = hf_sd["model.embed_tokens.weight"].contiguous().clone()

    for idx in range(int(cfg.model.n_layers)):
        p_in = f"model.layers.{idx}."
        p_out = f"layers.{idx}."
        mapping = {
            f"{p_in}input_layernorm.weight": f"{p_out}norm1.weight",
            f"{p_in}input_layernorm.bias": f"{p_out}norm1.bias",
            f"{p_in}input_layernorm.alpha": f"{p_out}norm1.alpha",
            f"{p_in}post_attention_layernorm.weight": f"{p_out}norm2.weight",
            f"{p_in}post_attention_layernorm.bias": f"{p_out}norm2.bias",
            f"{p_in}post_attention_layernorm.alpha": f"{p_out}norm2.alpha",
            f"{p_in}self_attn.q_proj.weight": f"{p_out}attn.q_proj.weight",
            f"{p_in}self_attn.q_proj.bias": f"{p_out}attn.q_proj.bias",
            f"{p_in}self_attn.k_proj.weight": f"{p_out}attn.k_proj.weight",
            f"{p_in}self_attn.k_proj.bias": f"{p_out}attn.k_proj.bias",
            f"{p_in}self_attn.v_proj.weight": f"{p_out}attn.v_proj.weight",
            f"{p_in}self_attn.v_proj.bias": f"{p_out}attn.v_proj.bias",
            f"{p_in}self_attn.o_proj.weight": f"{p_out}attn.o_proj.weight",
            f"{p_in}self_attn.q_norm.weight": f"{p_out}attn.q_norm.weight",
            f"{p_in}self_attn.k_norm.weight": f"{p_out}attn.k_norm.weight",
            f"{p_in}mlp.gate_proj.weight": f"{p_out}mlp.gate_proj.weight",
            f"{p_in}mlp.up_proj.weight": f"{p_out}mlp.up_proj.weight",
            f"{p_in}mlp.down_proj.weight": f"{p_out}mlp.down_proj.weight",
        }
        for src_k, dst_k in mapping.items():
            if src_k in hf_sd:
                fit_sd[dst_k] = hf_sd[src_k].contiguous().clone()

    fit_sd["final_norm.weight"] = hf_sd["model.norm.weight"].contiguous().clone()
    if "model.norm.bias" in hf_sd:
        fit_sd["final_norm.bias"] = hf_sd["model.norm.bias"].contiguous().clone()
    if "model.norm.alpha" in hf_sd:
        fit_sd["final_norm.alpha"] = hf_sd["model.norm.alpha"].contiguous().clone()

    if not cfg.model.tie_embeddings:
        if "lm_head.weight" in hf_sd:
            fit_sd["lm_head.weight"] = hf_sd["lm_head.weight"].contiguous().clone()
        else:
            fit_sd["lm_head.weight"] = hf_sd["model.embed_tokens.weight"].contiguous().clone()

    return fit_sd


def export_hf(
    checkpoint_dir: Path,
    tokenizer_path: Path,
    output_dir: Path,
    *,
    architecture: Literal["llama", "qwen2"] = "llama",
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Export a FIT checkpoint to HuggingFace `safetensors` + `config.json` + `tokenizer.json`."""
    tracker = ProgressTracker(step_total=1, eta_scope="job")

    def _emit(payload: dict[str, Any]) -> None:
        if progress_cb is not None:
            progress_cb(payload)

    ckpt_dir = Path(checkpoint_dir).resolve()
    tok_path = Path(tokenizer_path).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(ckpt_dir / "config.resolved.yaml")
    n_layers = int(cfg.model.n_layers)
    total_steps = n_layers + 4
    _emit(
        tracker.start_phase(
            "export_hf",
            f"Exporting HuggingFace ({architecture})",
            total=total_steps,
            unit="steps",
            message=f"Loading checkpoint weights from {ckpt_dir.name}…",
        )
    )
    fit_sd: dict[str, torch.Tensor] = torch.load(
        ckpt_dir / "model.pt", map_location="cpu", weights_only=True
    )
    _emit(
        tracker.update(
            1,
            total_steps,
            unit="steps",
            message=f"Converting {n_layers} layers to HuggingFace tensor layout…",
            force=True,
        )
    )
    hf_sd = _fit_to_hf_state_dict(
        fit_sd,
        cfg,
        on_layer=lambda cur, tot: _emit(
            tracker.update(
                1 + cur,
                total_steps,
                unit="steps",
                message=f"Mapped layer {cur}/{tot}…",
            )
        ),
    )

    tok = Tokenizer.from_file(str(tok_path))
    specials = cfg.data.tokenizer.special_tokens
    bos_tok = specials[0] if len(specials) > 0 else "<|bos|>"
    eos_tok = specials[1] if len(specials) > 1 else "<|eos|>"
    pad_tok = specials[2] if len(specials) > 2 else "<|pad|>"
    unk_tok = specials[3] if len(specials) > 3 else "<|unk|>"
    bos_id = int(tok.token_to_id(bos_tok) or 0)
    eos_id = int(tok.token_to_id(eos_tok) or 1)
    pad_id = int(tok.token_to_id(pad_tok) or 2)

    arch_class = "LlamaForCausalLM" if architecture == "llama" else "Qwen2ForCausalLM"
    hf_config: dict[str, Any] = {
        "architectures": [arch_class],
        "model_type": architecture,
        "vocab_size": int(cfg.data.tokenizer.vocab_size),
        "hidden_size": int(cfg.model.d_model),
        "intermediate_size": int(cfg.model.mlp_hidden_dim),
        "num_hidden_layers": int(cfg.model.n_layers),
        "num_attention_heads": int(cfg.model.n_heads),
        "num_key_value_heads": int(cfg.model.n_kv_heads),
        "head_dim": int(cfg.model.head_dim),
        "hidden_act": "silu" if cfg.model.mlp_type == "swiglu" else cfg.model.mlp_type,
        "max_position_embeddings": int(cfg.data.packing.seq_len),
        "rms_norm_eps": float(cfg.model.norm_eps),
        "rope_theta": float(cfg.model.rope_theta),
        "tie_word_embeddings": bool(cfg.model.tie_embeddings),
        "attention_bias": bool("layers.0.attn.q_proj.bias" in fit_sd),
        "mlp_bias": False,
        "torch_dtype": cfg.precision_and_kernels.compute_dtype,
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
        "fit_metadata": {
            "presets": cfg.presets.model_dump(mode="json"),
            "model": cfg.model.model_dump(mode="json"),
            "packing": {
                "seq_len": int(cfg.data.packing.seq_len),
                "doc_boundary_mask": bool(cfg.data.packing.doc_boundary_mask),
            },
            "tokenizer": {
                "special_tokens": list(specials),
                "vocab_size": int(cfg.data.tokenizer.vocab_size),
            },
            "precision_and_kernels": {
                "compute_dtype": cfg.precision_and_kernels.compute_dtype,
            },
        },
    }

    _emit(
        tracker.update(
            n_layers + 2,
            total_steps,
            unit="steps",
            message="Writing model.safetensors…",
            force=True,
        )
    )
    save_file(
        hf_sd,
        str(out_dir / "model.safetensors"),
        metadata={"format": "pt", "fit_source_checkpoint": str(ckpt_dir)},
    )
    _emit(
        tracker.update(
            n_layers + 3,
            total_steps,
            unit="steps",
            message="Writing config.json, tokenizer.json, and hashing exported files…",
            force=True,
        )
    )
    (out_dir / "config.json").write_text(
        json.dumps(hf_config, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    tok.save(str(out_dir / "tokenizer.json"))
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "bos_token": bos_tok,
                "eos_token": eos_tok,
                "pad_token": pad_tok,
                "unk_token": unk_tok,
                "model_max_length": int(cfg.data.packing.seq_len),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (out_dir / "special_tokens_map.json").write_text(
        json.dumps(
            {
                "bos_token": bos_tok,
                "eos_token": eos_tok,
                "pad_token": pad_tok,
                "unk_token": unk_tok,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    files = {}
    for p in sorted(out_dir.iterdir()):
        if p.is_file():
            files[p.name] = {
                "sha256": lineage.sha256(p),
                "bytes": p.stat().st_size,
            }

    _emit(tracker.complete(f"Exported HuggingFace {arch_class} to {out_dir.name}"))
    return {
        "output_dir": str(out_dir),
        "architecture": arch_class,
        "tie_word_embeddings": bool(cfg.model.tie_embeddings),
        "files": files,
    }


def load_hf_to_fit(hf_dir: Path, *, device: str = "cpu") -> tuple[DecoderOnlyLM, FitConfig]:
    """Load an HF safetensors export directory back into a FIT `DecoderOnlyLM` + `FitConfig`."""
    folder = Path(hf_dir).resolve()
    hf_cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    meta = hf_cfg.get("fit_metadata", {})

    if meta:
        presets = meta.get("presets", {"model": "custom", "language": "custom"})
        overrides: dict[str, Any] = {
            "experiment": {"device": device},
            "model": meta["model"],
            "data": {
                "tokenizer": meta["tokenizer"],
                "packing": {
                    "seq_len": meta["packing"]["seq_len"],
                    "shard_tokens": max(int(meta["packing"]["seq_len"]) * 2, 4096),
                    "val_splits": [],
                    "val_holdout_mb": 0.0,
                },
            },
            "precision_and_kernels": {
                "compute_dtype": meta.get("precision_and_kernels", {}).get(
                    "compute_dtype", "float32"
                ),
                "fp8_backend": "none",
            },
            "telemetry_and_watchdog": {"eval_val_splits": []},
        }
        cfg = compose(
            presets.get("model", "custom"),
            presets.get("language", "custom"),
            overrides,
        )
    else:
        n_heads = int(hf_cfg["num_attention_heads"])
        d_model = int(hf_cfg["hidden_size"])
        head_dim = int(hf_cfg.get("head_dim", d_model // n_heads))
        seq_len = int(hf_cfg.get("max_position_embeddings", 2048))
        cfg = compose(
            "custom",
            "custom",
            {
                "experiment": {"device": device},
                "model": {
                    "d_model": d_model,
                    "n_layers": int(hf_cfg["num_hidden_layers"]),
                    "n_heads": n_heads,
                    "n_kv_heads": int(hf_cfg.get("num_key_value_heads", n_heads)),
                    "head_dim": head_dim,
                    "mlp_hidden_dim": int(hf_cfg["intermediate_size"]),
                    "norm_eps": float(hf_cfg.get("rms_norm_eps", 1e-6)),
                    "rope_theta": float(hf_cfg.get("rope_theta", 500000.0)),
                    "tie_embeddings": bool(hf_cfg.get("tie_word_embeddings", True)),
                    "qk_norm": False,
                },
                "data": {
                    "tokenizer": {"vocab_size": int(hf_cfg["vocab_size"])},
                    "packing": {
                        "seq_len": seq_len,
                        "shard_tokens": max(seq_len * 2, 4096),
                        "val_splits": [],
                        "val_holdout_mb": 0.0,
                    },
                },
                "precision_and_kernels": {
                    "compute_dtype": str(hf_cfg.get("torch_dtype", "float32")),
                    "fp8_backend": "none",
                },
                "telemetry_and_watchdog": {"eval_val_splits": []},
            },
        )

    hf_sd = load_hf_safetensors(folder, device=device)
    fit_sd = _hf_to_fit_state_dict(hf_sd, cfg)
    model = DecoderOnlyLM(cfg)
    model.load_state_dict(fit_sd)
    model.to(device=torch.device(device))
    model.to_compute_dtype()
    model.eval()
    return model, cfg


__all__ = ["export_hf", "iter_hf_safetensors_files", "load_hf_safetensors", "load_hf_to_fit"]
