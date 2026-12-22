"""Native FIT LoRA/QLoRA adapter -> Hugging Face PEFT safetensors exporter.

Converts FIT adapter-only checkpoints (``adapter_config.json`` + ``adapter_weights.pt``)
trained from unmodified imported Hugging Face parents (such as Qwen3) into standard
PEFT ``adapter_config.json`` + ``adapter_model.safetensors`` artifacts without altering
existing checkpoints or silently discarding unsupported FIT gates/architecture changes.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import torch
import yaml
from safetensors import safe_open
from safetensors.torch import save_file

from fit.core import lineage
from fit.export.hf_export import iter_hf_safetensors_files
from fit.modeling.hf_backbones import HYBRID_TEXT_TYPES
from fit.posttrain.checkpoints import resolve_checkpoint

SUPPORTED_STANDARD_MODEL_TYPES: frozenset[str] = frozenset({"qwen3", "qwen2", "llama", "mistral"})
SUPPORTED_HYBRID_MODEL_TYPES: frozenset[str] = frozenset(HYBRID_TEXT_TYPES)
SUPPORTED_PEFT_MODEL_TYPES: frozenset[str] = (
    SUPPORTED_STANDARD_MODEL_TYPES | SUPPORTED_HYBRID_MODEL_TYPES
)

_STANDARD_LAYER_PROJECTIONS: dict[str, tuple[str, str]] = {
    "attn.q_proj": ("self_attn.q_proj", "q_proj"),
    "attn.k_proj": ("self_attn.k_proj", "k_proj"),
    "attn.v_proj": ("self_attn.v_proj", "v_proj"),
    "attn.o_proj": ("self_attn.o_proj", "o_proj"),
    "mlp.gate_proj": ("mlp.gate_proj", "gate_proj"),
    "mlp.up_proj": ("mlp.up_proj", "up_proj"),
    "mlp.down_proj": ("mlp.down_proj", "down_proj"),
}

_HYBRID_FULL_ATTN_PROJECTIONS: dict[str, str] = {
    "self_attn.q_proj": "q_proj",
    "self_attn.k_proj": "k_proj",
    "self_attn.v_proj": "v_proj",
    "self_attn.o_proj": "o_proj",
}

_HYBRID_LINEAR_ATTN_PROJECTIONS: dict[str, str] = {
    "linear_attn.in_proj_qkv": "in_proj_qkv",
    "linear_attn.in_proj_z": "in_proj_z",
    "linear_attn.in_proj_a": "in_proj_a",
    "linear_attn.in_proj_b": "in_proj_b",
    "linear_attn.out_proj": "out_proj",
}

_HYBRID_MLP_PROJECTIONS: dict[str, str] = {
    "mlp.gate_proj": "gate_proj",
    "mlp.up_proj": "up_proj",
    "mlp.down_proj": "down_proj",
}

_HYBRID_ALL_PROJECTIONS: dict[str, str] = {
    **_HYBRID_FULL_ATTN_PROJECTIONS,
    **_HYBRID_LINEAR_ATTN_PROJECTIONS,
    **_HYBRID_MLP_PROJECTIONS,
}

_ARCH_COMPARE_KEYS: tuple[str, ...] = (
    "vocab_size",
    "d_model",
    "n_layers",
    "n_heads",
    "n_kv_heads",
    "head_dim",
    "mlp_hidden_dim",
    "norm_eps",
    "rope_theta",
    "tie_embeddings",
    "qk_norm",
    "attention_bias",
    "o_proj_bias",
    "sliding_window",
    "layer_types",
    "rope_scaling",
    "hybrid_text",
)

_ARCH_DEFAULTS: dict[str, Any] = {
    "o_proj_bias": False,
    "sliding_window": None,
    "layer_types": None,
    "rope_scaling": None,
    "hybrid_text": None,
}

_DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}

_STANDARD_KEY_RE = re.compile(r"^layers\.(\d+)\.([a-z0-9_]+\.[a-z0-9_]+)\.(lora_[AB])$")
_HYBRID_KEY_RE = re.compile(r"^layers\.(\d+)\.decoder\.([a-z0-9_]+\.[a-z0-9_]+)\.(lora_[AB])$")
_LM_HEAD_KEY_RE = re.compile(r"^lm_head\.(lora_[AB])$")
_HEX_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


class UnsupportedPEFTExportError(ValueError):
    """Raised when a FIT adapter checkpoint contains gates or architecture changes unsupported by PEFT."""


def _is_real_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _read_json_dict(path: Path, *, required: bool = False) -> dict[str, Any] | None:
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"Required metadata file not found: {path}")
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to parse JSON file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def _read_yaml_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Failed to parse YAML file {path}: {exc}") from exc
    if data is None:
        return None
    if not isinstance(data, dict):
        raise TypeError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


def load_adapter_weights_secure(weights_path: Path | str) -> dict[str, torch.Tensor]:
    """Load FIT ``adapter_weights.pt`` strictly using ``torch.load(..., weights_only=True)``."""
    path = Path(weights_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Adapter weights file not found: {path}")
    try:
        raw = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(
            f"Secure weights_only loading failed for {path}: {exc}"
        ) from exc

    if not isinstance(raw, Mapping):
        raise TypeError(
            f"Expected a tensor mapping in {path}, got {type(raw).__name__}"
        )

    state_dict: dict[str, torch.Tensor] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise TypeError(f"Adapter state dict contains non-string key: {key!r}")
        if not isinstance(value, torch.Tensor):
            raise TypeError(
                f"Adapter state dict entry {key!r} is {type(value).__name__}, expected torch.Tensor"
            )
        if value.is_meta or value.layout != torch.strided:
            raise ValueError(f"Adapter tensor {key!r} must be a materialized dense CPU tensor")
        state_dict[key] = value.detach().cpu()

    if not state_dict:
        raise ValueError(f"Adapter weights file contains no tensors: {path}")
    return state_dict


def map_fit_adapter_key_to_peft(
    fit_key: str,
    *,
    model_type: str = "qwen3",
    language_model_prefix: bool = False,
) -> tuple[str, str, int | None, str, str]:
    """Map one FIT adapter tensor key to PEFT safetensors naming.

    Returns ``(peft_key, fit_module_path, layer_index, target_leaf, ab_kind)``.
    Raises ``UnsupportedPEFTExportError`` on gates, Loop/MTP tensors, or unknown keys.
    """
    mtype = model_type.lower()
    if mtype not in SUPPORTED_PEFT_MODEL_TYPES:
        raise UnsupportedPEFTExportError(
            f"Unsupported model_type {model_type!r} for PEFT export. "
            f"Supported: {sorted(SUPPORTED_PEFT_MODEL_TYPES)}."
        )

    if fit_key == "script_gate" or fit_key.startswith("script_gate."):
        raise UnsupportedPEFTExportError(
            f"Adapter contains unsupported FIT ScriptGate tensor {fit_key!r}; "
            "PEFT LoRA cannot represent ScriptGate logit penalties (refusing to discard)."
        )
    if fit_key in ("loop_gates", "loop_step_embed") or fit_key.startswith("loop_"):
        raise UnsupportedPEFTExportError(
            f"Adapter contains unsupported FIT Looped Transformer tensor {fit_key!r}; "
            "PEFT LoRA cannot represent recurrent loop gates/embeddings (refusing to discard)."
        )
    if fit_key == "mtp_heads" or fit_key.startswith("mtp_heads."):
        raise UnsupportedPEFTExportError(
            f"Adapter contains unsupported FIT Multi-Token Prediction tensor {fit_key!r}; "
            "PEFT LoRA cannot represent MTP heads (refusing to discard)."
        )

    lm_match = _LM_HEAD_KEY_RE.fullmatch(fit_key)
    if lm_match:
        ab_kind = lm_match.group(1)
        return (
            f"base_model.model.lm_head.{ab_kind}.weight",
            "lm_head",
            None,
            "lm_head",
            ab_kind,
        )

    if mtype in SUPPORTED_STANDARD_MODEL_TYPES:
        match = _STANDARD_KEY_RE.fullmatch(fit_key)
        if not match:
            raise UnsupportedPEFTExportError(
                f"Unsupported or unrecognized FIT adapter key {fit_key!r} for model_type={mtype!r} "
                "(refusing to discard)."
            )
        layer_idx = int(match.group(1))
        fit_subpath = match.group(2)
        ab_kind = match.group(3)
        mapped = _STANDARD_LAYER_PROJECTIONS.get(fit_subpath)
        if mapped is None:
            raise UnsupportedPEFTExportError(
                f"Unsupported FIT layer module {fit_subpath!r} in adapter key {fit_key!r} "
                "(refusing to discard)."
            )
        hf_subpath, leaf = mapped
        peft_key = f"base_model.model.model.layers.{layer_idx}.{hf_subpath}.{ab_kind}.weight"
        return peft_key, f"layers.{layer_idx}.{fit_subpath}", layer_idx, leaf, ab_kind

    # Hybrid Qwen3.5 text / conditional-generation backbone
    match = _HYBRID_KEY_RE.fullmatch(fit_key)
    if not match:
        raise UnsupportedPEFTExportError(
            f"Unsupported or unrecognized hybrid FIT adapter key {fit_key!r} for model_type={mtype!r} "
            "(refusing to discard)."
        )
    layer_idx = int(match.group(1))
    hf_subpath = match.group(2)
    ab_kind = match.group(3)
    leaf = _HYBRID_ALL_PROJECTIONS.get(hf_subpath)
    if leaf is None:
        raise UnsupportedPEFTExportError(
            f"Unsupported hybrid FIT layer module {hf_subpath!r} in adapter key {fit_key!r} "
            "(refusing to discard)."
        )
    prefix = "model.language_model.layers" if language_model_prefix else "model.layers"
    peft_key = f"base_model.model.{prefix}.{layer_idx}.{hf_subpath}.{ab_kind}.weight"
    return peft_key, f"layers.{layer_idx}.decoder.{hf_subpath}", layer_idx, leaf, ab_kind


def _infer_project_dir(ckpt_dir: Path) -> Path | None:
    for ancestor in ckpt_dir.parents:
        if (ancestor / "fit.yaml").is_file() or (ancestor / "fit.db").is_file():
            return ancestor
    return None


def _resolve_adapter_checkpoint_dir(
    *,
    checkpoint_path: Path | str | None,
    project_dir: Path | str | None,
    checkpoint_id: str | None,
) -> tuple[Path, Path | None]:
    has_path = checkpoint_path is not None and bool(str(checkpoint_path).strip())
    has_id = checkpoint_id is not None and bool(str(checkpoint_id).strip())
    if has_path and has_id:
        raise ValueError("Specify either checkpoint_path or checkpoint_id, not both.")
    if not has_path and not has_id:
        raise ValueError("Specify checkpoint_path or checkpoint_id (with project_dir).")

    proj = Path(project_dir).resolve() if project_dir is not None and str(project_dir).strip() else None

    if has_id:
        if proj is None:
            raise ValueError("project_dir is required when resolving a checkpoint by checkpoint_id.")
        info = resolve_checkpoint(proj, checkpoint_id=str(checkpoint_id).strip())
        return info.path.resolve(), proj

    assert checkpoint_path is not None
    raw = Path(str(checkpoint_path).strip())
    if raw.is_absolute():
        ckpt_dir = raw.resolve()
    elif proj is not None:
        ckpt_dir = (proj / raw).resolve()
    else:
        ckpt_dir = raw.resolve()

    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Adapter checkpoint directory not found: {ckpt_dir}")
    return ckpt_dir, proj or _infer_project_dir(ckpt_dir)


def _resolve_parent_checkpoint_dir(
    ckpt_dir: Path,
    adapter_cfg: dict[str, Any],
    posttrain_meta: dict[str, Any] | None,
    *,
    project_dir: Path | None,
    explicit_parent_path: Path | str | None,
) -> Path:
    adapter_parent_id = adapter_cfg.get("parent_checkpoint_id")
    meta_parent_id = (posttrain_meta or {}).get("parent_checkpoint_id")
    if (
        isinstance(adapter_parent_id, str)
        and adapter_parent_id.strip()
        and isinstance(meta_parent_id, str)
        and meta_parent_id.strip()
        and adapter_parent_id.strip() != meta_parent_id.strip()
    ):
        raise ValueError(
            f"Inconsistent parent_checkpoint_id between adapter_config.json ({adapter_parent_id!r}) "
            f"and posttrain_meta.json ({meta_parent_id!r})."
        )
    expected_parent_id = (
        adapter_parent_id.strip()
        if isinstance(adapter_parent_id, str) and adapter_parent_id.strip()
        else (
            meta_parent_id.strip()
            if isinstance(meta_parent_id, str) and meta_parent_id.strip()
            else None
        )
    )

    if explicit_parent_path is not None and str(explicit_parent_path).strip():
        raw = Path(str(explicit_parent_path).strip())
        parent_dir = (
            raw.resolve()
            if raw.is_absolute() or project_dir is None
            else (project_dir / raw).resolve()
        )
        if not parent_dir.is_dir():
            raise FileNotFoundError(f"Parent checkpoint directory not found: {parent_dir}")
        return parent_dir

    raw_paths: list[str] = []
    for candidate in (
        adapter_cfg.get("parent_checkpoint_path"),
        (posttrain_meta or {}).get("parent_checkpoint_path"),
    ):
        if isinstance(candidate, str) and candidate.strip() and candidate.strip() not in raw_paths:
            raw_paths.append(candidate.strip())

    for raw_str in raw_paths:
        raw = Path(raw_str)
        candidates = [raw.resolve()] if raw.is_absolute() else []
        if not raw.is_absolute():
            if project_dir is not None:
                candidates.append((project_dir / raw).resolve())
            candidates.append((ckpt_dir / raw).resolve())
        for cand in candidates:
            if cand.is_dir():
                return cand

    if expected_parent_id and project_dir is not None:
        try:
            info = resolve_checkpoint(project_dir, checkpoint_id=expected_parent_id)
            return info.path.resolve()
        except FileNotFoundError:
            pass

    # Portable sibling lookup under checkpoints/ if project_dir was not registered in fit.db
    if expected_parent_id:
        for search_root in (ckpt_dir.parent.parent, ckpt_dir.parent):
            if not search_root.is_dir():
                continue
            for manifest_file in sorted(search_root.glob("*/pretrained_manifest.json")):
                cand_dir = manifest_file.parent.resolve()
                cand_meta = _read_json_dict(cand_dir / "posttrain_meta.json")
                cand_state = _read_json_dict(cand_dir / "trainer_state.json")
                cand_id = (cand_meta or {}).get("checkpoint_id") or (cand_state or {}).get(
                    "checkpoint_id"
                )
                if cand_id == expected_parent_id:
                    return cand_dir

    raise FileNotFoundError(
        "Could not locate imported parent checkpoint for this FIT adapter. "
        f"parent_checkpoint_id={expected_parent_id!r}, "
        f"parent_checkpoint_path={adapter_cfg.get('parent_checkpoint_path')!r}. "
        "Pass --project or --parent-checkpoint explicitly."
    )


def _check_arch_dict_for_unsupported_changes(data: Any, *, source: str) -> None:
    if not isinstance(data, Mapping):
        return
    loop_count = data.get("loop_count")
    if loop_count is not None:
        if not _is_real_int(loop_count):
            raise UnsupportedPEFTExportError(f"Invalid loop_count={loop_count!r} in {source}.")
        if loop_count > 1:
            raise UnsupportedPEFTExportError(
                f"Unsupported Looped Transformer architecture change (loop_count={loop_count}) "
                f"found in {source}; PEFT LoRA cannot represent looped layers (refusing to discard)."
            )
    mtp_num = data.get("mtp_num_predict")
    if mtp_num is not None:
        if not _is_real_int(mtp_num):
            raise UnsupportedPEFTExportError(f"Invalid mtp_num_predict={mtp_num!r} in {source}.")
        if mtp_num > 1:
            raise UnsupportedPEFTExportError(
                f"Unsupported Multi-Token Prediction architecture change "
                f"(mtp_num_predict={mtp_num}) found in {source}; "
                "PEFT LoRA cannot represent MTP heads (refusing to discard)."
            )


def _check_discouraged_scripts(meta: Mapping[str, Any] | None, *, source: str) -> None:
    if not meta:
        return
    scripts = meta.get("discouraged_scripts")
    if scripts:
        raise UnsupportedPEFTExportError(
            f"Unsupported FIT ScriptGate (discouraged_scripts={scripts!r}) enabled in {source}; "
            "PEFT LoRA cannot represent ScriptGate logit penalties (refusing to discard)."
        )


def _check_fit_yaml_architecture(
    yaml_cfg: dict[str, Any] | None,
    *,
    expected_n_layers: int,
    source: str,
) -> None:
    if not yaml_cfg:
        return
    model_cfg = yaml_cfg.get("model")
    if not isinstance(model_cfg, Mapping):
        return
    _check_arch_dict_for_unsupported_changes(model_cfg, source=f"{source} [model]")

    checks = (
        ("norm_type", "rmsnorm"),
        ("mlp_type", "swiglu"),
        ("norm_placement", "pre"),
        ("pos_emb", "rope"),
    )
    for field, expected in checks:
        val = model_cfg.get(field)
        if val is not None and str(val) != expected:
            raise UnsupportedPEFTExportError(
                f"Unsupported FIT architecture override {field}={val!r} (expected {expected!r}) "
                f"in {source}; standard HF PEFT base model does not match."
            )

    cfg_layers = model_cfg.get("n_layers")
    if cfg_layers is not None and _is_real_int(cfg_layers) and cfg_layers != expected_n_layers:
        raise UnsupportedPEFTExportError(
            f"Layer count mismatch in {source}: config has n_layers={cfg_layers}, "
            f"imported parent has n_layers={expected_n_layers}."
        )


def _detect_hybrid_language_model_prefix(manifest: dict[str, Any]) -> bool:
    model_type = str(manifest.get("model_type") or "").lower()
    if model_type == "qwen3_5_text":
        return False

    architectures = manifest.get("architectures") or []
    if isinstance(architectures, list):
        arch_names = {str(a) for a in architectures}
        if "Qwen3_5ForConditionalGeneration" in arch_names:
            return True
        if "Qwen3_5ForCausalLM" in arch_names:
            return False

    hf_dir_raw = manifest.get("hf_dir")
    if isinstance(hf_dir_raw, str) and hf_dir_raw.strip():
        hf_dir = Path(hf_dir_raw)
        if hf_dir.is_dir():
            try:
                shards = iter_hf_safetensors_files(hf_dir)
                for shard in shards:
                    with safe_open(str(shard), framework="pt", device="cpu") as f:
                        for key in f.keys():  # noqa: SIM118
                            if key.startswith("model.language_model.layers."):
                                return True
                            if key.startswith("model.layers."):
                                return False
            except (OSError, ValueError, FileNotFoundError):
                pass

    raise UnsupportedPEFTExportError(
        "Cannot determine whether qwen3_5 parent uses 'model.language_model.layers.' or "
        "'model.layers.' prefix (missing architectures and unreachable hf_dir)."
    )


def _resolve_base_repo_and_revision(
    manifest: dict[str, Any],
    *,
    base_model_name_or_path: str | None,
    revision: str | None,
) -> tuple[str, str | None]:
    manifest_repo_raw = manifest.get("source_repo")
    manifest_repo = (
        manifest_repo_raw.strip()
        if isinstance(manifest_repo_raw, str) and manifest_repo_raw.strip()
        else None
    )

    if base_model_name_or_path is not None:
        resolved_repo = base_model_name_or_path.strip()
        if not resolved_repo:
            raise ValueError("base_model_name_or_path must be a non-empty repository ID or path.")
    elif manifest_repo is not None:
        resolved_repo = manifest_repo
    else:
        raise ValueError(
            "Imported parent checkpoint has no source_repo in pretrained_manifest.json "
            "(e.g., imported from a local directory). Provide base_model_name_or_path / --base-repo explicitly."
        )

    if revision is not None:
        resolved_rev = revision.strip()
        if not resolved_rev:
            raise ValueError("revision must be a non-empty string when specified.")
        return resolved_repo, resolved_rev

    for field in ("source_revision", "revision"):
        val = manifest.get(field)
        if isinstance(val, str) and val.strip():
            return resolved_repo, val.strip()

    # If imported from HF Hub cache (snapshots/<40-hex-sha>) and base repo was not overridden
    if (
        manifest.get("source_kind") == "hf_hub"
        and manifest_repo is not None
        and resolved_repo == manifest_repo
    ):
        hf_dir_raw = manifest.get("hf_dir")
        if isinstance(hf_dir_raw, str) and hf_dir_raw.strip():
            hf_path = Path(hf_dir_raw)
            if hf_path.parent.name == "snapshots" and _HEX_SHA_RE.fullmatch(hf_path.name):
                return resolved_repo, hf_path.name

    return resolved_repo, None


def _expected_standard_proj_shape(
    leaf: str,
    hf_arch: Mapping[str, Any],
) -> tuple[int, int]:
    d_model = int(hf_arch["d_model"])
    n_heads = int(hf_arch["n_heads"])
    n_kv_heads = int(hf_arch["n_kv_heads"])
    head_dim = int(hf_arch["head_dim"])
    mlp_hidden_dim = int(hf_arch["mlp_hidden_dim"])
    vocab_size = int(hf_arch["vocab_size"])
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim

    shapes: dict[str, tuple[int, int]] = {
        "q_proj": (q_dim, d_model),
        "k_proj": (kv_dim, d_model),
        "v_proj": (kv_dim, d_model),
        "o_proj": (d_model, q_dim),
        "gate_proj": (mlp_hidden_dim, d_model),
        "up_proj": (mlp_hidden_dim, d_model),
        "down_proj": (d_model, mlp_hidden_dim),
        "lm_head": (vocab_size, d_model),
    }
    if leaf not in shapes:
        raise UnsupportedPEFTExportError(f"Unexpected projection module {leaf!r}.")
    return shapes[leaf]


def _validate_and_prepare(
    *,
    checkpoint_path: Path | str | None,
    project_dir: Path | str | None,
    checkpoint_id: str | None,
    parent_checkpoint_path: Path | str | None,
    base_model_name_or_path: str | None,
    revision: str | None,
    dtype: Literal["auto", "float32", "bfloat16", "float16"] = "auto",
) -> dict[str, Any]:
    if dtype != "auto" and dtype not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype {dtype!r}. Choose from: auto, float32, bfloat16, float16.")

    ckpt_dir, resolved_project = _resolve_adapter_checkpoint_dir(
        checkpoint_path=checkpoint_path,
        project_dir=project_dir,
        checkpoint_id=checkpoint_id,
    )

    if (ckpt_dir / "model.pt").is_file():
        raise ValueError(
            f"Checkpoint {ckpt_dir} contains full/merged weights (model.pt), not a LoRA adapter-only checkpoint."
        )

    adapter_cfg = _read_json_dict(ckpt_dir / "adapter_config.json", required=True)
    assert adapter_cfg is not None
    weights_path = ckpt_dir / "adapter_weights.pt"
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Missing adapter_weights.pt in {ckpt_dir}; expected a FIT LoRA/QLoRA adapter checkpoint."
        )

    posttrain_meta = _read_json_dict(ckpt_dir / "posttrain_meta.json", required=False)
    ckpt_yaml = _read_yaml_dict(ckpt_dir / "config.resolved.yaml")

    # Reject non-LoRA methods and explicit non-adapter checkpoints
    method = str(adapter_cfg.get("method") or "").strip().lower()
    if method not in {"lora", "qlora"}:
        raise UnsupportedPEFTExportError(
            f"Unsupported FIT adapter method {method!r}; only 'lora' and 'qlora' can be exported to PEFT."
        )
    if posttrain_meta is not None:
        if posttrain_meta.get("adapter_only") is False:
            raise ValueError(
                f"Checkpoint {ckpt_dir} has posttrain_meta.adapter_only=false; expected an adapter-only checkpoint."
            )
        stage = str(posttrain_meta.get("stage") or "").strip().lower()
        if stage in {"arch_adapt", "pruned", "qat"}:
            raise UnsupportedPEFTExportError(
                f"Checkpoint stage {stage!r} involves architecture/quantization changes unsupported by PEFT LoRA export."
            )
        if posttrain_meta.get("vocab_resized") is True:
            raise UnsupportedPEFTExportError(
                "Checkpoint has vocab_resized=true; PEFT LoRA export does not support resized vocabularies."
            )

    # Check gates and architecture adaptation metadata on the adapter checkpoint
    _check_discouraged_scripts(adapter_cfg, source="adapter_config.json")
    _check_discouraged_scripts(posttrain_meta, source="posttrain_meta.json")
    _check_arch_dict_for_unsupported_changes(
        adapter_cfg.get("arch_adapt"), source="adapter_config.json [arch_adapt]"
    )
    if posttrain_meta is not None:
        _check_arch_dict_for_unsupported_changes(
            posttrain_meta.get("arch_adapt"), source="posttrain_meta.json [arch_adapt]"
        )
        _check_arch_dict_for_unsupported_changes(
            posttrain_meta.get("hf_arch"), source="posttrain_meta.json [hf_arch]"
        )

    # Validate LoRA hyperparameters
    rank = adapter_cfg.get("rank")
    if not _is_real_int(rank) or rank < 1:
        raise ValueError(f"Invalid LoRA rank in adapter_config.json: {rank!r}")
    alpha = adapter_cfg.get("alpha")
    if not _is_real_number(alpha) or float(alpha) <= 0.0:
        raise ValueError(f"Invalid LoRA alpha in adapter_config.json: {alpha!r}")
    dropout = adapter_cfg.get("dropout", 0.0)
    if not _is_real_number(dropout) or float(dropout) < 0.0 or float(dropout) >= 1.0:
        raise ValueError(f"Invalid LoRA dropout in adapter_config.json: {dropout!r}")

    # Resolve and validate imported HF parent checkpoint
    parent_dir = _resolve_parent_checkpoint_dir(
        ckpt_dir,
        adapter_cfg,
        posttrain_meta,
        project_dir=resolved_project,
        explicit_parent_path=parent_checkpoint_path,
    )
    if (parent_dir / "adapter_config.json").is_file() or (parent_dir / "adapter_weights.pt").is_file():
        raise UnsupportedPEFTExportError(
            f"Parent checkpoint {parent_dir} is itself an adapter checkpoint; "
            "chained/stacked FIT adapters cannot be exported directly as a single PEFT adapter."
        )
    if (parent_dir / "model.pt").is_file():
        raise UnsupportedPEFTExportError(
            f"Parent checkpoint {parent_dir} contains modified/standalone FIT weights (model.pt) "
            "instead of an unmodified imported HF pretrained parent."
        )

    manifest = _read_json_dict(parent_dir / "pretrained_manifest.json", required=False)
    if manifest is None or manifest.get("kind") != "pretrained_hf":
        raise UnsupportedPEFTExportError(
            f"Parent checkpoint {parent_dir} is not an imported Hugging Face pretrained checkpoint "
            "(missing valid pretrained_manifest.json with kind='pretrained_hf')."
        )

    parent_meta = _read_json_dict(parent_dir / "posttrain_meta.json", required=False)
    parent_state = _read_json_dict(parent_dir / "trainer_state.json", required=False)
    parent_yaml = _read_yaml_dict(parent_dir / "config.resolved.yaml")

    expected_parent_id = adapter_cfg.get("parent_checkpoint_id") or (posttrain_meta or {}).get(
        "parent_checkpoint_id"
    )
    actual_parent_id = (parent_meta or {}).get("checkpoint_id") or (parent_state or {}).get(
        "checkpoint_id"
    )
    if (
        isinstance(expected_parent_id, str)
        and expected_parent_id.strip()
        and isinstance(actual_parent_id, str)
        and actual_parent_id.strip()
        and expected_parent_id.strip() != actual_parent_id.strip()
    ):
        raise ValueError(
            f"Parent checkpoint ID mismatch: adapter expects {expected_parent_id!r}, "
            f"resolved parent directory {parent_dir} has {actual_parent_id!r}."
        )

    _check_discouraged_scripts(parent_meta, source="parent posttrain_meta.json")
    if parent_meta is not None:
        if parent_meta.get("vocab_resized") is True:
            raise UnsupportedPEFTExportError("Parent checkpoint has vocab_resized=true.")
        _check_arch_dict_for_unsupported_changes(
            parent_meta.get("arch_adapt"), source="parent posttrain_meta.json [arch_adapt]"
        )

    model_type = str(manifest.get("model_type") or "").strip().lower()
    if model_type not in SUPPORTED_PEFT_MODEL_TYPES:
        raise UnsupportedPEFTExportError(
            f"Unsupported parent model_type {model_type!r} for PEFT export. "
            f"Supported: {sorted(SUPPORTED_PEFT_MODEL_TYPES)}."
        )

    parent_hf_arch = manifest.get("hf_arch")
    if not isinstance(parent_hf_arch, Mapping):
        raise TypeError(f"Parent pretrained_manifest.json is missing hf_arch: {parent_dir}")
    _check_arch_dict_for_unsupported_changes(
        parent_hf_arch, source="parent pretrained_manifest.json [hf_arch]"
    )

    n_layers = int(parent_hf_arch["n_layers"])
    _check_fit_yaml_architecture(
        ckpt_yaml, expected_n_layers=n_layers, source="adapter config.resolved.yaml"
    )
    _check_fit_yaml_architecture(
        parent_yaml, expected_n_layers=n_layers, source="parent config.resolved.yaml"
    )

    if posttrain_meta is not None:
        meta_vocab = posttrain_meta.get("vocab_size")
        if meta_vocab is not None and int(meta_vocab) != int(parent_hf_arch["vocab_size"]):
            raise UnsupportedPEFTExportError(
                f"Adapter vocab_size ({meta_vocab}) differs from imported parent vocab_size "
                f"({parent_hf_arch['vocab_size']})."
            )
        meta_hf_arch = posttrain_meta.get("hf_arch")
        if isinstance(meta_hf_arch, Mapping):
            for key in _ARCH_COMPARE_KEYS:
                default_val = _ARCH_DEFAULTS.get(key)
                a_val = meta_hf_arch.get(key, default_val)
                p_val = parent_hf_arch.get(key, default_val)
                if a_val != p_val:
                    raise UnsupportedPEFTExportError(
                        f"Architecture mismatch between adapter and imported parent on {key!r}: "
                        f"adapter={a_val!r} vs parent={p_val!r}."
                    )

    resolved_base_repo, resolved_revision = _resolve_base_repo_and_revision(
        manifest,
        base_model_name_or_path=base_model_name_or_path,
        revision=revision,
    )

    language_model_prefix = (
        _detect_hybrid_language_model_prefix(manifest)
        if model_type in SUPPORTED_HYBRID_MODEL_TYPES
        else False
    )

    # Secure weights_only loading of adapter_weights.pt
    fit_sd = load_adapter_weights_secure(weights_path)

    # Map every tensor key and verify completeness (reject any unsupported/orphan/bad-shape tensors)
    mapped_pairs: dict[str, dict[str, tuple[str, torch.Tensor, int | None, str]]] = {}
    layer_targets: dict[int, set[str]] = {}
    non_layer_targets: set[str] = set()
    all_target_leaves: set[str] = set()

    hybrid_layer_types: list[str] | None = None
    if model_type in SUPPORTED_HYBRID_MODEL_TYPES:
        hybrid_text = parent_hf_arch.get("hybrid_text")
        if isinstance(hybrid_text, Mapping) and isinstance(hybrid_text.get("layer_types"), list):
            hybrid_layer_types = [str(lt) for lt in hybrid_text["layer_types"]]

    for fit_key, tensor in fit_sd.items():
        peft_key, fit_mod_path, layer_idx, leaf, ab_kind = map_fit_adapter_key_to_peft(
            fit_key,
            model_type=model_type,
            language_model_prefix=language_model_prefix,
        )
        if not tensor.is_floating_point():
            raise ValueError(
                f"Adapter tensor {fit_key!r} has non-floating dtype {tensor.dtype}; expected float tensor."
            )
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Adapter tensor {fit_key!r} contains non-finite (NaN/Inf) values.")
        if layer_idx is not None:
            if not (0 <= layer_idx < n_layers):
                raise UnsupportedPEFTExportError(
                    f"Adapter key {fit_key!r} references layer {layer_idx}, "
                    f"outside parent n_layers={n_layers}."
                )
            if hybrid_layer_types is not None and layer_idx < len(hybrid_layer_types):
                lt = hybrid_layer_types[layer_idx]
                if ".self_attn." in fit_mod_path and lt != "full_attention":
                    raise UnsupportedPEFTExportError(
                        f"Adapter key {fit_key!r} targets self_attn on {lt!r} layer {layer_idx}."
                    )
                if ".linear_attn." in fit_mod_path and lt != "linear_attention":
                    raise UnsupportedPEFTExportError(
                        f"Adapter key {fit_key!r} targets linear_attn on {lt!r} layer {layer_idx}."
                    )
            layer_targets.setdefault(layer_idx, set()).add(leaf)
        else:
            if leaf == "lm_head" and bool(parent_hf_arch.get("tie_embeddings", False)):
                raise UnsupportedPEFTExportError(
                    "Adapter contains lm_head LoRA weights, but imported parent has tie_embeddings=true."
                )
            non_layer_targets.add(leaf)

        all_target_leaves.add(leaf)
        slot = mapped_pairs.setdefault(fit_mod_path, {})
        if ab_kind in slot:
            raise ValueError(f"Duplicate {ab_kind} tensor for module {fit_mod_path!r}")
        slot[ab_kind] = (peft_key, tensor, layer_idx, leaf)

    peft_tensors: dict[str, torch.Tensor] = {}
    target_dtype = _DTYPE_MAP[dtype] if dtype != "auto" else None
    source_dtypes: set[str] = set()

    for fit_mod_path in sorted(mapped_pairs.keys()):
        pair = mapped_pairs[fit_mod_path]
        if "lora_A" not in pair or "lora_B" not in pair:
            missing = "lora_B" if "lora_A" in pair else "lora_A"
            raise ValueError(
                f"Incomplete LoRA adapter pair for {fit_mod_path!r}: missing {missing}."
            )
        peft_a_key, tensor_a, _layer_idx, leaf = pair["lora_A"]
        peft_b_key, tensor_b, _, _ = pair["lora_B"]

        if tensor_a.ndim != 2 or tensor_b.ndim != 2:
            raise ValueError(
                f"Expected 2D LoRA tensors for {fit_mod_path!r}, got "
                f"lora_A={tuple(tensor_a.shape)}, lora_B={tuple(tensor_b.shape)}."
            )
        if int(tensor_a.shape[0]) != int(rank) or int(tensor_b.shape[1]) != int(rank):
            raise ValueError(
                f"LoRA rank mismatch for {fit_mod_path!r}: adapter_config rank={rank}, "
                f"got lora_A={tuple(tensor_a.shape)}, lora_B={tuple(tensor_b.shape)}."
            )

        if model_type in SUPPORTED_STANDARD_MODEL_TYPES:
            exp_out, exp_in = _expected_standard_proj_shape(leaf, parent_hf_arch)
            if int(tensor_a.shape[1]) != exp_in or int(tensor_b.shape[0]) != exp_out:
                raise UnsupportedPEFTExportError(
                    f"LoRA shape mismatch against parent {model_type} architecture for {fit_mod_path!r}: "
                    f"expected lora_A=({rank}, {exp_in}) and lora_B=({exp_out}, {rank}), "
                    f"got lora_A={tuple(tensor_a.shape)} and lora_B={tuple(tensor_b.shape)}."
                )

        out_a = (
            tensor_a.to(dtype=target_dtype).contiguous()
            if target_dtype is not None
            else tensor_a.contiguous()
        )
        out_b = (
            tensor_b.to(dtype=target_dtype).contiguous()
            if target_dtype is not None
            else tensor_b.contiguous()
        )
        source_dtypes.add(str(out_a.dtype).removeprefix("torch."))
        source_dtypes.add(str(out_b.dtype).removeprefix("torch."))
        peft_tensors[peft_a_key] = out_a
        peft_tensors[peft_b_key] = out_b

    # Validate layer target consistency so PEFT config faithfully reproduces adapted modules
    layers_to_transform: list[int] | None = None
    layers_pattern: str | None = None
    if model_type in SUPPORTED_STANDARD_MODEL_TYPES and layer_targets:
        unique_target_sets = {frozenset(s) for s in layer_targets.values()}
        if len(unique_target_sets) > 1:
            raise UnsupportedPEFTExportError(
                "Inconsistent target_modules across layers in FIT adapter; "
                "standard PEFT target_modules cannot represent heterogeneous per-layer target sets."
            )
        adapted_layers = sorted(layer_targets.keys())
        if adapted_layers != list(range(n_layers)):
            layers_to_transform = adapted_layers
            layers_pattern = "layers"
    elif model_type in SUPPORTED_HYBRID_MODEL_TYPES and layer_targets and hybrid_layer_types:
        by_type: dict[str, set[frozenset[str]]] = {}
        for idx, leaves in layer_targets.items():
            lt = hybrid_layer_types[idx]
            by_type.setdefault(lt, set()).add(frozenset(leaves))
        for lt, sets_found in by_type.items():
            if len(sets_found) > 1:
                raise UnsupportedPEFTExportError(
                    f"Inconsistent target_modules across hybrid {lt!r} layers in FIT adapter."
                )
        adapted_layers = sorted(layer_targets.keys())
        if adapted_layers != list(range(n_layers)):
            # Allow only when every adapted layer matches a clean subset of layers
            layers_to_transform = adapted_layers
            layers_pattern = "layers"

    alpha_float = float(alpha)
    peft_alpha: int | float = int(alpha_float) if alpha_float.is_integer() else alpha_float
    sorted_targets = sorted(all_target_leaves)

    peft_config: dict[str, Any] = {
        "alpha_pattern": {},
        "auto_mapping": None,
        "base_model_name_or_path": resolved_base_repo,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "layers_pattern": layers_pattern,
        "layers_to_transform": layers_to_transform,
        "lora_alpha": peft_alpha,
        "lora_dropout": float(dropout),
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": int(rank),
        "rank_pattern": {},
        "revision": resolved_revision,
        "target_modules": sorted_targets,
        "task_type": "CAUSAL_LM",
        "use_dora": False,
        "use_rslora": False,
    }

    sorted_peft_tensors = {k: peft_tensors[k] for k in sorted(peft_tensors.keys())}
    param_count = sum(int(t.numel()) for t in sorted_peft_tensors.values())
    effective_dtype = ",".join(sorted(source_dtypes))

    return {
        "checkpoint_dir": ckpt_dir,
        "parent_checkpoint_dir": parent_dir,
        "project_dir": resolved_project,
        "model_type": model_type,
        "method": method,
        "base_model_name_or_path": resolved_base_repo,
        "revision": resolved_revision,
        "peft_config": peft_config,
        "peft_tensors": sorted_peft_tensors,
        "tensor_count": len(sorted_peft_tensors),
        "adapted_module_count": len(mapped_pairs),
        "parameter_count": param_count,
        "dtype": effective_dtype,
        "n_layers": n_layers,
        "adapted_layers": sorted(layer_targets.keys()),
        "non_layer_targets": sorted(non_layer_targets),
    }


def inspect_fit_adapter_for_peft(
    checkpoint_path: Path | str | None = None,
    *,
    project_dir: Path | str | None = None,
    checkpoint_id: str | None = None,
    parent_checkpoint_path: Path | str | None = None,
    base_model_name_or_path: str | None = None,
    revision: str | None = None,
    dtype: Literal["auto", "float32", "bfloat16", "float16"] = "auto",
) -> dict[str, Any]:
    """Validate a FIT adapter checkpoint for PEFT export without writing any files."""
    prepared = _validate_and_prepare(
        checkpoint_path=checkpoint_path,
        project_dir=project_dir,
        checkpoint_id=checkpoint_id,
        parent_checkpoint_path=parent_checkpoint_path,
        base_model_name_or_path=base_model_name_or_path,
        revision=revision,
        dtype=dtype,
    )
    return {
        "valid": True,
        "source_checkpoint_dir": str(prepared["checkpoint_dir"]),
        "parent_checkpoint_dir": str(prepared["parent_checkpoint_dir"]),
        "model_type": prepared["model_type"],
        "source_method": prepared["method"],
        "base_model_name_or_path": prepared["base_model_name_or_path"],
        "revision": prepared["revision"],
        "r": prepared["peft_config"]["r"],
        "lora_alpha": prepared["peft_config"]["lora_alpha"],
        "lora_dropout": prepared["peft_config"]["lora_dropout"],
        "target_modules": prepared["peft_config"]["target_modules"],
        "layers_to_transform": prepared["peft_config"]["layers_to_transform"],
        "tensor_count": prepared["tensor_count"],
        "adapted_module_count": prepared["adapted_module_count"],
        "parameter_count": prepared["parameter_count"],
        "dtype": prepared["dtype"],
    }


def _assert_safe_output_dir(
    out_dir: Path,
    *,
    ckpt_dir: Path,
    parent_dir: Path,
) -> None:
    if out_dir.exists() or out_dir.is_symlink():
        raise FileExistsError(
            f"Refusing to clobber existing output path: {out_dir}. Choose a new output directory."
        )
    for protected_name, protected_path in (
        ("source adapter checkpoint", ckpt_dir),
        ("parent checkpoint", parent_dir),
    ):
        if (
            out_dir == protected_path
            or out_dir.is_relative_to(protected_path)
            or protected_path.is_relative_to(out_dir)
        ):
            raise ValueError(
                f"Refusing to write PEFT export at {out_dir}, which overlaps the "
                f"{protected_name} directory ({protected_path})."
            )


def export_peft_adapter(
    checkpoint_path: Path | str | None = None,
    output_dir: Path | str | None = None,
    *,
    project_dir: Path | str | None = None,
    checkpoint_id: str | None = None,
    parent_checkpoint_path: Path | str | None = None,
    base_model_name_or_path: str | None = None,
    revision: str | None = None,
    dtype: Literal["auto", "float32", "bfloat16", "float16"] = "auto",
) -> dict[str, Any]:
    """Export a FIT LoRA/QLoRA adapter checkpoint to Hugging Face PEFT safetensors format.

    Writes ``adapter_config.json`` and ``adapter_model.safetensors`` atomically into
    ``output_dir`` (which must be explicitly specified and must not already exist).
    """
    if output_dir is None or not str(output_dir).strip():
        raise ValueError("Explicit output_dir is required.")
    raw_out = Path(str(output_dir).strip())
    if raw_out.is_symlink():
        raise FileExistsError(
            f"Refusing to clobber existing symlink output path: {raw_out}. Choose a new output directory."
        )
    out_dir = raw_out.resolve()
    if out_dir.exists() or out_dir.is_symlink():
        raise FileExistsError(
            f"Refusing to clobber existing output path: {out_dir}. Choose a new output directory."
        )

    prepared = _validate_and_prepare(
        checkpoint_path=checkpoint_path,
        project_dir=project_dir,
        checkpoint_id=checkpoint_id,
        parent_checkpoint_path=parent_checkpoint_path,
        base_model_name_or_path=base_model_name_or_path,
        revision=revision,
        dtype=dtype,
    )
    ckpt_dir: Path = prepared["checkpoint_dir"]
    parent_dir: Path = prepared["parent_checkpoint_dir"]
    _assert_safe_output_dir(out_dir, ckpt_dir=ckpt_dir, parent_dir=parent_dir)

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir.parent / f".tmp_peft_{out_dir.name}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=False, exist_ok=False)

    try:
        safetensors_meta: dict[str, str] = {
            "format": "pt",
            "fit_exporter": "fit.posttrain.peft_export",
            "fit_source_method": str(prepared["method"]),
            "fit_model_type": str(prepared["model_type"]),
            "base_model_name_or_path": str(prepared["base_model_name_or_path"]),
        }
        if prepared["revision"] is not None:
            safetensors_meta["revision"] = str(prepared["revision"])

        weights_out = tmp_dir / "adapter_model.safetensors"
        save_file(
            prepared["peft_tensors"],
            str(weights_out),
            metadata=safetensors_meta,
        )

        config_out = tmp_dir / "adapter_config.json"
        config_out.write_text(
            json.dumps(
                prepared["peft_config"],
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )

        tmp_dir.rename(out_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    files: dict[str, dict[str, Any]] = {}
    for file_path in sorted(out_dir.iterdir()):
        if file_path.is_file():
            files[file_path.name] = {
                "sha256": lineage.sha256(file_path),
                "bytes": int(file_path.stat().st_size),
            }

    return {
        "output_dir": str(out_dir),
        "adapter_config_path": str(out_dir / "adapter_config.json"),
        "adapter_model_path": str(out_dir / "adapter_model.safetensors"),
        "source_checkpoint_dir": str(ckpt_dir),
        "parent_checkpoint_dir": str(parent_dir),
        "model_type": prepared["model_type"],
        "source_method": prepared["method"],
        "base_model_name_or_path": prepared["base_model_name_or_path"],
        "revision": prepared["revision"],
        "r": prepared["peft_config"]["r"],
        "lora_alpha": prepared["peft_config"]["lora_alpha"],
        "lora_dropout": prepared["peft_config"]["lora_dropout"],
        "target_modules": prepared["peft_config"]["target_modules"],
        "layers_to_transform": prepared["peft_config"]["layers_to_transform"],
        "tensor_count": prepared["tensor_count"],
        "adapted_module_count": prepared["adapted_module_count"],
        "parameter_count": prepared["parameter_count"],
        "dtype": prepared["dtype"],
        "files": files,
    }


__all__ = [
    "SUPPORTED_HYBRID_MODEL_TYPES",
    "SUPPORTED_PEFT_MODEL_TYPES",
    "SUPPORTED_STANDARD_MODEL_TYPES",
    "UnsupportedPEFTExportError",
    "export_peft_adapter",
    "inspect_fit_adapter_for_peft",
    "load_adapter_weights_secure",
    "map_fit_adapter_key_to_peft",
]
