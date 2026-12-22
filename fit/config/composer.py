"""Deterministic two-axis preset composer: base_defaults -> model -> language -> overrides."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from fit.config.schema import FitConfig

PRESETS_DIR = Path(__file__).resolve().parent / "presets"
MODEL_PRESETS_DIR = PRESETS_DIR / "models"
LANGUAGE_PRESETS_DIR = PRESETS_DIR / "languages"

MODEL_PRESETS: tuple[str, ...] = (
    "5m_starter",
    "50m_micro",
    "125m_nano",
    "340m_deep_thin",
    "500m_dense",
    "800m_dense",
    "1b_dense",
    "1_5b_dense",
    "3b_dense",
    "7b_dense",
)
LANGUAGE_PRESETS: tuple[str, ...] = ("en", "th", "th_en")


def list_model_presets() -> list[str]:
    """Return sorted available model preset names."""
    return sorted(p.stem for p in MODEL_PRESETS_DIR.glob("*.yaml"))


def list_language_presets() -> list[str]:
    """Return sorted available language preset names."""
    return sorted(p.stem for p in LANGUAGE_PRESETS_DIR.glob("*.yaml"))


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Deterministically deep-merge two mappings without mutating inputs.

    Nested mappings merge recursively; lists, scalars, and None replace prior values.
    """
    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if key in merged and isinstance(merged[key], Mapping) and isinstance(value, Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_yaml_mapping(path: Path) -> dict[str, Any]:
    """Load a UTF-8 YAML file and verify its top-level value is a mapping."""
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise TypeError(f"Expected YAML mapping at top level of {path}, got {type(data).__name__}")
    return data


def load_model_preset(name: str) -> dict[str, Any]:
    """Load a named model preset YAML."""
    available = list_model_presets()
    if name not in available:
        raise ValueError(f"Unknown model preset {name!r}. Available: {available} (or 'custom')")
    return load_yaml_mapping(MODEL_PRESETS_DIR / f"{name}.yaml")


def load_language_preset(name: str) -> dict[str, Any]:
    """Load a named language preset YAML."""
    available = list_language_presets()
    if name not in available:
        raise ValueError(f"Unknown language preset {name!r}. Available: {available} (or 'custom')")
    return load_yaml_mapping(LANGUAGE_PRESETS_DIR / f"{name}.yaml")


def base_defaults() -> dict[str, Any]:
    """Return fresh base configuration defaults matching the FIT reference schema."""
    return {
        "project": {
            "name": "fit_project",
            "workspace_dir": "./projects/fit_project",
        },
        "presets": {
            "model": "340m_deep_thin",
            "language": "th",
        },
        "experiment": {
            "run_name": "fit_run_r01",
            "seed": 1337,
            "mode": "scratch",
            "parent_checkpoint": None,
            "device": "cuda:0",
            "verbosity": 2,
        },
        "data": {
            "sources": [],
            "cleaners": [],
            "tokenizer": {
                "plugin": "byte_level_bpe",
                "pre_tokenizer": "thai_native",
                "vocab_size": 32768,
                "sample_gb": 2.0,
                "special_tokens": ["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>"],
                "language_sampling_weights": None,
                "byte_fallback": True,
            },
            "packing": {
                "plugin": "bos_best_fit",
                "seq_len": 2048,
                "shard_tokens": 100_000_000,
                "dtype": "uint16",
                "doc_boundary_mask": True,
                "val_holdout_mb": 16.0,
                "val_splits": ["th"],
            },
            "curriculum": [],
        },
        "model": {
            "d_model": 960,
            "n_layers": 30,
            "n_heads": 15,
            "n_kv_heads": 5,
            "head_dim": 64,
            "mlp_type": "swiglu",
            "mlp_hidden_dim": 2688,
            "norm_type": "rmsnorm",
            "norm_eps": 1.0e-6,
            "norm_placement": "pre",
            "qk_norm": True,
            "pos_emb": "rope",
            "rope_theta": 500000.0,
            "tie_embeddings": True,
            "z_loss_weight": 1.0e-4,
            "init_scheme": "depth_scaled",
            "loop_count": 1,
            "loop_start_layer": None,
            "loop_end_layer": None,
            "loop_gate": False,
            "loop_step_embedding": True,
            "mtp_num_predict": 1,
            "mtp_loss_weight": 0.3,
        },
        "precision_and_kernels": {
            "compute_dtype": "bfloat16",
            "fp8_backend": "torchao_mxfp8",
            "fused_kernels": {
                "liger_rmsnorm": True,
                "liger_rope": True,
                "liger_swiglu": True,
                "fused_linear_ce": "liger_cute",
            },
            "force_eager_parity": False,
            "torch_compile": {
                "enabled": True,
                "mode": "default",
                "dynamic": False,
            },
            "grad_checkpointing": "auto",
        },
        "optimizer": {
            "width_auto_scale": True,
            "matrix_2d": {
                "plugin": "normuon",
                "lr": 0.02,
                "momentum": 0.95,
                "ortho_method": "polar_express",
                "ortho_steps": 5,
                "cautious_wd": True,
                "weight_decay": 0.01,
                "qk_clip": {
                    "enabled": True,
                    "tau": 100.0,
                    "alpha": 0.5,
                },
            },
            "other_params": {
                "plugin": "adamw_8bit",
                "lr": 3.0e-4,
                "betas": [0.9, 0.95],
                "weight_decay": 0.0,
            },
            "schedule": {
                "plugin": "wsd",
                "total_tokens": 7_000_000_000,
                "warmup_tokens": 100_000_000,
                "decay_fraction": 0.10,
                "min_lr_ratio": 0.01,
            },
            "batch": {
                "target_tokens_per_step": 262144,
                "micro_batch_size": "auto",
                "grad_clip_norm": 1.0,
            },
        },
        "telemetry_and_watchdog": {
            "log_t0_every_steps": 1,
            "log_t1_every_steps": 25,
            "eager_probe_t2_every_steps": 250,
            "val_eval_every_steps": 500,
            "samples_every_steps": 500,
            "checkpoint_every_tokens": 250_000_000,
            "keep_rolling_checkpoints": 3,
            "flight_recorder_steps": 50,
            "spike_sigma_threshold": 3.0,
            "max_consecutive_nans": 3,
            "thermal_pause_c": 83,
            "thermal_resume_c": 72,
            "eval_val_splits": ["th"],
            "probe_prompts": [],
        },
    }


def compose(
    model: str,
    language: str,
    overrides: dict[str, Any] | None = None,
) -> FitConfig:
    """Compose and strictly validate a full FitConfig.

    Deterministic merge order:
    base_defaults -> model_preset -> language_preset -> preset metadata -> overrides.
    """
    if overrides is not None and not isinstance(overrides, Mapping):
        raise TypeError(f"overrides must be a mapping or None, got {type(overrides).__name__}")

    merged = base_defaults()

    if model != "custom":
        merged = deep_merge(merged, load_model_preset(model))

    if language != "custom":
        merged = deep_merge(merged, load_language_preset(language))

    project_slug = f"fit_{language}_{model}"
    preset_identity: dict[str, Any] = {
        "project": {
            "name": project_slug,
            "workspace_dir": f"./projects/{project_slug}",
        },
        "presets": {
            "model": model,
            "language": language,
        },
        "experiment": {
            "run_name": f"{project_slug}_normuon_mxfp8_r01",
        },
    }
    merged = deep_merge(merged, preset_identity)

    if overrides:
        merged = deep_merge(merged, overrides)

    resolved = FitConfig.model_validate(merged)
    if (resolved.presets.model, resolved.presets.language) != (model, language):
        raise ValueError("Preset identities must match the selected model and language")
    return resolved


def dump_yaml(config: FitConfig) -> str:
    """Serialize a FitConfig to readable UTF-8 YAML preserving key order."""
    return yaml.safe_dump(
        config.model_dump(mode="json"),
        sort_keys=False,
        allow_unicode=True,
    )


def compose_to_yaml(
    model: str,
    language: str,
    overrides: dict[str, Any] | None = None,
) -> str:
    """Compose a FitConfig and serialize it to UTF-8 YAML."""
    return dump_yaml(compose(model=model, language=language, overrides=overrides))


def load_config(path: Path) -> FitConfig:
    """Load and strictly validate a resolved YAML configuration file."""
    return FitConfig.model_validate(load_yaml_mapping(path))


_DRIFT_FIELDS: tuple[tuple[str, str], ...] = (
    ("model.d_model", "d_model"),
    ("model.n_layers", "n_layers"),
    ("model.n_heads", "n_heads"),
    ("model.n_kv_heads", "n_kv_heads"),
    ("model.head_dim", "head_dim"),
    ("model.mlp_hidden_dim", "mlp_hidden_dim"),
    ("model.mlp_type", "mlp_type"),
    ("model.norm_type", "norm_type"),
    ("model.tie_embeddings", "tie_embeddings"),
    ("model.loop_count", "loop_count"),
    ("model.mtp_num_predict", "mtp_num_predict"),
    ("data.tokenizer.vocab_size", "vocab_size"),
    ("data.packing.seq_len", "seq_len"),
)


def _get_nested(obj: Any, dotted: str) -> Any:
    cur = obj
    for part in dotted.split("."):
        cur = getattr(cur, part)
    return cur


def detect_preset_drift(cfg: FitConfig, *, actual_params: int | None = None) -> dict[str, Any]:
    """Compare resolved model dimensions and parameter count against the named preset."""
    model_preset = cfg.presets.model
    lang_preset = cfg.presets.language
    if actual_params is None:
        from fit.modeling.calculator import analyze_config

        actual_params = int(analyze_config(cfg, gpu_vram_gb=16.0)["parameters"]["total"])

    if not model_preset or model_preset == "custom" or model_preset not in list_model_presets():
        return {
            "preset": model_preset or "custom",
            "modified": False,
            "display_label": model_preset or "custom",
            "diffs": [],
            "preset_params": None,
            "actual_params": actual_params,
        }

    ref_lang = lang_preset if lang_preset in list_language_presets() else "en"
    ref_cfg = compose(model_preset, ref_lang)
    from fit.modeling.calculator import analyze_config

    preset_params = int(analyze_config(ref_cfg, gpu_vram_gb=16.0)["parameters"]["total"])
    diffs: list[dict[str, Any]] = []
    for dotted, label in _DRIFT_FIELDS:
        expected = _get_nested(ref_cfg, dotted)
        actual = _get_nested(cfg, dotted)
        if expected != actual:
            diffs.append(
                {
                    "field": label,
                    "path": dotted,
                    "preset_value": expected,
                    "actual_value": actual,
                }
            )
    if actual_params != preset_params:
        diffs.append(
            {
                "field": "total_params",
                "path": "parameters.total",
                "preset_value": preset_params,
                "actual_value": actual_params,
            }
        )
    modified = len(diffs) > 0
    return {
        "preset": model_preset,
        "modified": modified,
        "display_label": f"{model_preset} (modified)" if modified else model_preset,
        "diffs": diffs,
        "preset_params": preset_params,
        "actual_params": actual_params,
    }
