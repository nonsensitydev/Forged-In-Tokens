"""Configuration composition, YAML persistence, Pydantic validation, and parameter/VRAM math."""

from __future__ import annotations

import difflib
from typing import Any

import yaml
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ValidationError

from fit.cli import _compose
from fit.config.composer import detect_preset_drift, load_config
from fit.config.schema import FitConfig
from fit.core import hardware
from fit.modeling.calculator import analyze_config

router = APIRouter(prefix="/api/config", tags=["config"])


def simple_llm_overrides(language: str, device: str = "cpu") -> dict[str, Any]:
    """Return a fast, validated custom configuration for training a small starter LLM locally."""
    val_splits = ["th", "en", "code_switch"] if language == "th_en" else [language]
    use_bf16 = device.startswith("cuda:")
    return {
        "experiment": {
            "run_name": f"simple_llm_{language}_r01",
            "device": device,
            "verbosity": 2,
        },
        "data": {
            "tokenizer": {
                "vocab_size": 4096,
            },
            "packing": {
                "seq_len": 256,
                "shard_tokens": 65536,
                "val_holdout_mb": 0.5,
                "val_splits": val_splits,
            },
            "curriculum": [],
        },
        "model": {
            "d_model": 128,
            "n_layers": 4,
            "n_heads": 4,
            "n_kv_heads": 2,
            "head_dim": 32,
            "mlp_hidden_dim": 384,
            "tie_embeddings": True,
        },
        "precision_and_kernels": {
            "compute_dtype": "bfloat16" if use_bf16 else "float32",
            "fp8_backend": "none",
            "torch_compile": {"enabled": False},
            "grad_checkpointing": "none",
        },
        "optimizer": {
            "width_auto_scale": False,
            "matrix_2d": {"plugin": "normuon", "lr": 0.015},
            "other_params": {
                "plugin": "adamw" if not use_bf16 else "adamw_8bit",
                "lr": 1e-3,
            },
            "schedule": {
                "plugin": "wsd",
                "total_tokens": 102400,
                "warmup_tokens": 4096,
                "decay_fraction": 0.15,
            },
            "batch": {
                "target_tokens_per_step": 1024,
                "micro_batch_size": 2,
            },
        },
        "telemetry_and_watchdog": {
            "log_t0_every_steps": 1,
            "log_t1_every_steps": 5,
            "eager_probe_t2_every_steps": 10,
            "val_eval_every_steps": 10,
            "samples_every_steps": 10,
            "checkpoint_every_tokens": 10240,
            "eval_val_splits": val_splits,
        },
    }


def _gpu_vram_gb(device: str) -> float:
    hw = hardware.probe(device, live=False)
    total = hw.get("total_bytes")
    return float(total) / (1024**3) if total else 16.0


def _changed_line_numbers(old_yaml: str, new_yaml: str) -> list[int]:
    if not old_yaml.strip():
        return []
    old_lines = old_yaml.splitlines()
    new_lines = new_yaml.splitlines()
    matcher = difflib.SequenceMatcher(a=old_lines, b=new_lines)
    changed: list[int] = []
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            changed.extend(range(j1 + 1, j2 + 1))
    return changed


def _format_validation_errors(exc: ValidationError) -> list[dict[str, str]]:
    return [
        {
            "loc": ".".join(str(part) for part in err.get("loc", ())),
            "msg": str(err.get("msg", "")),
        }
        for err in exc.errors()
    ]


class ComposeRequest(BaseModel):
    model: str = "340m_deep_thin"
    language: str = "th_en"
    overrides: dict[str, Any] | None = None
    previous_yaml: str | None = None
    simple_llm: bool = False


class UpdateConfigRequest(BaseModel):
    yaml_text: str | None = None
    config: dict[str, Any] | None = None


@router.get("")
def get_config(request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    yaml_path = proj / "fit.yaml"
    yaml_text = yaml_path.read_text(encoding="utf-8")
    cfg = load_config(yaml_path)
    dev = cfg.experiment.device
    analysis = analyze_config(cfg, gpu_vram_gb=_gpu_vram_gb(dev))
    return {
        "project_dir": str(proj),
        "config": cfg.model_dump(mode="json"),
        "yaml": yaml_text,
        "calculator": analysis,
        "preset_drift": detect_preset_drift(cfg, actual_params=int(analysis["parameters"]["total"])),
        "simple_llm_template": simple_llm_overrides(
            cfg.presets.language if cfg.presets.language != "custom" else "th_en", dev
        ),
    }


@router.put("")
def update_config(req: UpdateConfigRequest, request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    if req.yaml_text is not None:
        raw = yaml.safe_load(req.yaml_text)
    elif req.config is not None:
        raw = req.config
    else:
        raise HTTPException(status_code=400, detail="Provide either yaml_text or config")

    if not isinstance(raw, dict):
        raise HTTPException(status_code=422, detail="Config must parse to a YAML mapping")

    try:
        cfg = FitConfig.model_validate(raw)
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Configuration validation failed",
                "errors": _format_validation_errors(exc),
            },
        ) from exc

    yaml_text = yaml.safe_dump(
        cfg.model_dump(mode="json"), allow_unicode=True, sort_keys=False, width=120
    )
    (proj / "fit.yaml").write_text(yaml_text, encoding="utf-8", newline="\n")
    analysis = analyze_config(cfg, gpu_vram_gb=_gpu_vram_gb(cfg.experiment.device))
    return {
        "config": cfg.model_dump(mode="json"),
        "yaml": yaml_text,
        "calculator": analysis,
    }


@router.post("/compose")
def compose_config(req: ComposeRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    overrides = dict(req.overrides or {})
    if state.active_project is not None:
        cur_yaml = state.active_project / "fit.yaml"
        if cur_yaml.is_file():
            try:
                cur_raw = yaml.safe_load(cur_yaml.read_text(encoding="utf-8"))
                if isinstance(cur_raw, dict):
                    if "sources" in cur_raw.get("data", {}) and "data" not in overrides:
                        overrides.setdefault("data", {})
                    if (
                        isinstance(cur_raw.get("data"), dict)
                        and cur_raw["data"].get("sources")
                        and "sources" not in overrides.get("data", {})
                    ):
                        overrides.setdefault("data", {})["sources"] = cur_raw["data"]["sources"]
            except yaml.YAMLError:
                pass

    model_name = req.model
    if req.simple_llm:
        model_name = "custom"
        dev = state.active_device()
        base_simple = simple_llm_overrides(
            req.language if req.language != "custom" else "th_en", dev
        )
        from fit.config.composer import deep_merge

        overrides = deep_merge(base_simple, overrides)
        if overrides.get("data", {}).get("sources"):
            overrides["data"]["curriculum"] = []

    try:
        resolved = _compose(model_name, req.language, overrides)
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Composed configuration invalid",
                "errors": _format_validation_errors(exc),
            },
        ) from exc

    yaml_text = yaml.safe_dump(resolved, allow_unicode=True, sort_keys=False, width=120)
    changed_lines = _changed_line_numbers(req.previous_yaml or "", yaml_text)
    analysis = analyze_config(resolved, gpu_vram_gb=_gpu_vram_gb(resolved["experiment"]["device"]))
    return {
        "config": resolved,
        "yaml": yaml_text,
        "calculator": analysis,
        "changed_lines": changed_lines,
    }


@router.post("/validate")
def validate_config(req: UpdateConfigRequest) -> dict[str, Any]:
    try:
        if req.yaml_text is not None:
            raw = yaml.safe_load(req.yaml_text)
        elif req.config is not None:
            raw = req.config
        else:
            return {"valid": False, "errors": [{"loc": "root", "msg": "Missing config payload"}]}
        if not isinstance(raw, dict):
            return {"valid": False, "errors": [{"loc": "root", "msg": "Expected YAML mapping"}]}
        cfg = FitConfig.model_validate(raw)
        analysis = analyze_config(cfg, gpu_vram_gb=_gpu_vram_gb(cfg.experiment.device))
        yaml_out = yaml.safe_dump(
            cfg.model_dump(mode="json"), allow_unicode=True, sort_keys=False, width=120
        )
        return {
            "valid": True,
            "errors": [],
            "config": cfg.model_dump(mode="json"),
            "yaml": yaml_out,
            "calculator": analysis,
        }
    except ValidationError as exc:
        return {"valid": False, "errors": _format_validation_errors(exc)}
    except yaml.YAMLError as exc:
        return {"valid": False, "errors": [{"loc": "yaml", "msg": str(exc)}]}


@router.post("/calculate")
def calculate_config(req: UpdateConfigRequest) -> dict[str, Any]:
    raw = yaml.safe_load(req.yaml_text) if req.yaml_text is not None else req.config
    if not isinstance(raw, dict):
        raise HTTPException(status_code=400, detail="Expected mapping")
    cfg = FitConfig.model_validate(raw)
    return analyze_config(cfg, gpu_vram_gb=_gpu_vram_gb(cfg.experiment.device))
