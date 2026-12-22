"""Model Surgery: Depth Up-Scaling (DUS), Vocab Resize, and Continual Pretraining (CPT) loader."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

import torch
from pydantic import Field, field_validator

from fit.config.composer import dump_yaml, load_config
from fit.core import lineage
from fit.core.progress import ProgressCallback, ProgressTracker
from fit.core.registry import SURGERY_REGISTRY, StrictParams
from fit.telemetry.storage import TelemetryStorage


class DUSParams(StrictParams):
    target_n_layers: int = Field(gt=1)
    layer_map: list[int] | None = None
    residual_scale: float = Field(default=1.0, gt=0.0, le=2.0)


class VocabResizeParams(StrictParams):
    new_vocab_size: int = Field(gt=0)
    init_method: str = Field(default="mean")
    noise_std: float = Field(default=0.0, ge=0.0)

    @field_validator("new_vocab_size")
    @classmethod
    def _check_alignment(cls, val: int) -> int:
        if val % 16 != 0:
            raise ValueError(f"new_vocab_size must be divisible by 16, got {val}")
        return val


class CPTLoadParams(StrictParams):
    source_path: str
    reset_step: bool = True


def compute_dus_layer_map(src_n_layers: int, target_n_layers: int) -> list[int]:
    """Compute Solar/DUS layer-cloning index map expanding `src_n_layers` -> `target_n_layers`."""
    if src_n_layers < 2:
        raise ValueError(f"Source model must have >= 2 layers for DUS, got {src_n_layers}")
    if target_n_layers <= src_n_layers:
        raise ValueError(
            f"DUS target_n_layers ({target_n_layers}) must be > src_n_layers ({src_n_layers})"
        )
    extra = target_n_layers - src_n_layers
    if extra <= src_n_layers - 2:
        prefix_end = (src_n_layers + extra) // 2
        suffix_start = src_n_layers - (target_n_layers - prefix_end)
        return list(range(prefix_end)) + list(range(suffix_start, src_n_layers))

    # For large expansions (> 2x-2), keep layer 0 & layer N-1 as bookends and cycle interior
    interior = list(range(1, src_n_layers - 1))
    needed_mid = target_n_layers - 2
    mid = [interior[i % len(interior)] for i in range(needed_mid)]
    return [0, *mid, src_n_layers - 1]


def _dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _write_atomic_surgery_checkpoint(
    *,
    output_dir: Path,
    state_dict: dict[str, torch.Tensor],
    cfg_dict: dict[str, Any],
    provenance: dict[str, Any],
    parent_state: dict[str, Any],
    checkpoint_id: str,
    run_id: str,
    phase: str,
    storage: TelemetryStorage | None = None,
    project_dir: Path | None = None,
) -> dict[str, Any]:
    from fit.config.schema import FitConfig

    cfg = FitConfig.model_validate(cfg_dict)
    output_dir = Path(output_dir).resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = output_dir.parent / f".tmp_surgery_{os.getpid()}_{uuid.uuid4().hex[:6]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        torch.save(state_dict, tmp_dir / "model.pt")
        (tmp_dir / "config.resolved.yaml").write_text(dump_yaml(cfg), encoding="utf-8")
        (tmp_dir / "surgery_provenance.json").write_text(
            json.dumps(provenance, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        trainer_state = {
            "checkpoint_id": checkpoint_id,
            "run_id": run_id,
            "parent_id": parent_state.get("checkpoint_id"),
            "step": int(parent_state.get("step", 0)) if phase != "cpt" else 0,
            "tokens_seen": int(parent_state.get("tokens_seen", 0)) if phase != "cpt" else 0,
            "wall_time_s": float(parent_state.get("wall_time_s", 0.0)) if phase != "cpt" else 0.0,
            "phase": phase,
            "val_bpb": parent_state.get("val_bpb", {}),
        }
        (tmp_dir / "trainer_state.json").write_text(
            json.dumps(trainer_state, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        if output_dir.exists():
            shutil.rmtree(output_dir)
        tmp_dir.rename(output_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    model_sha = lineage.sha256(output_dir / "model.pt")
    provenance_out = {
        **provenance,
        "checkpoint_id": checkpoint_id,
        "output_dir": str(output_dir),
        "model_pt_sha256": model_sha,
    }
    (output_dir / "surgery_provenance.json").write_text(
        json.dumps(provenance_out, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    if storage is not None:
        rel_path = (
            output_dir.relative_to(project_dir.resolve()).as_posix()
            if project_dir is not None and output_dir.is_relative_to(project_dir.resolve())
            else str(output_dir)
        )
        storage.record_checkpoint(
            checkpoint_id=checkpoint_id,
            run_id=run_id,
            step=int(trainer_state["step"]),
            tokens_seen=int(trainer_state["tokens_seen"]),
            phase=phase,
            path=rel_path,
            parent_id=parent_state.get("checkpoint_id"),
            val_bpb=trainer_state.get("val_bpb") or {},
            disk_bytes=_dir_size(output_dir),
            is_milestone=True,
        )

    return provenance_out


def depth_upscale(
    source_checkpoint_dir: Path,
    output_dir: Path,
    target_n_layers: int,
    *,
    layer_map: list[int] | None = None,
    residual_scale: float = 1.0,
    storage: TelemetryStorage | None = None,
    project_dir: Path | None = None,
    run_id: str | None = None,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Perform Depth Up-Scaling (DUS) cloning middle blocks into a deeper FIT checkpoint."""
    tracker = ProgressTracker(step_total=1, eta_scope="job")

    def _emit(payload: dict[str, Any]) -> None:
        if progress_cb is not None:
            progress_cb(payload)

    _emit(
        tracker.start_phase(
            "surgery",
            "Depth Up-Scaling (DUS)",
            total=max(1, int(target_n_layers) + 2),
            unit="steps",
            message="Loading source checkpoint weights…",
        )
    )
    src_dir = Path(source_checkpoint_dir).resolve()
    src_cfg = load_config(src_dir / "config.resolved.yaml")
    src_sd: dict[str, torch.Tensor] = torch.load(
        src_dir / "model.pt", map_location="cpu", weights_only=True
    )
    src_state = (
        json.loads((src_dir / "trainer_state.json").read_text(encoding="utf-8"))
        if (src_dir / "trainer_state.json").exists()
        else {}
    )

    src_n_layers = int(src_cfg.model.n_layers)
    resolved_map = (
        list(layer_map)
        if layer_map is not None
        else compute_dus_layer_map(src_n_layers, target_n_layers)
    )
    if len(resolved_map) != target_n_layers:
        raise ValueError(
            f"layer_map length ({len(resolved_map)}) must equal target_n_layers ({target_n_layers})"
        )
    for idx in resolved_map:
        if not (0 <= idx < src_n_layers):
            raise ValueError(f"layer_map index {idx} out of range [0, {src_n_layers})")

    new_sd: dict[str, torch.Tensor] = {}
    for key, tensor in src_sd.items():
        if not key.startswith("layers."):
            new_sd[key] = tensor.clone()

    total_steps = int(target_n_layers) + 2
    _emit(
        tracker.update(
            1,
            total_steps,
            unit="steps",
            message=f"Cloning {src_n_layers} layers → {target_n_layers} layers…",
            force=True,
        )
    )

    for target_idx, src_idx in enumerate(resolved_map):
        src_prefix = f"layers.{src_idx}."
        dst_prefix = f"layers.{target_idx}."
        for key, tensor in src_sd.items():
            if key.startswith(src_prefix):
                suffix = key[len(src_prefix) :]
                cloned = tensor.clone()
                if residual_scale != 1.0 and (
                    suffix == "attn.o_proj.weight" or suffix == "mlp.down_proj.weight"
                ):
                    cloned = (cloned.float() * float(residual_scale)).to(dtype=tensor.dtype)
                new_sd[dst_prefix + suffix] = cloned
        _emit(
            tracker.update(
                target_idx + 2,
                total_steps,
                unit="steps",
                message=f"Cloned layer {target_idx + 1}/{target_n_layers} (from L{src_idx})…",
            )
        )

    cfg_dict = src_cfg.model_dump(mode="python")
    cfg_dict["presets"]["model"] = "custom"
    cfg_dict["model"]["n_layers"] = int(target_n_layers)
    cfg_dict["experiment"]["mode"] = "dus"
    cfg_dict["experiment"]["parent_checkpoint"] = str(src_dir)

    ckpt_id = f"ckpt_dus_{target_n_layers}L_{uuid.uuid4().hex[:8]}"
    effective_run_id = run_id or str(src_state.get("run_id") or f"dus_{uuid.uuid4().hex[:8]}")

    provenance = {
        "surgery": "depth_upscale",
        "source_checkpoint_dir": str(src_dir),
        "source_checkpoint_id": src_state.get("checkpoint_id"),
        "source_model_pt_sha256": lineage.sha256(src_dir / "model.pt"),
        "src_n_layers": src_n_layers,
        "target_n_layers": int(target_n_layers),
        "layer_map": resolved_map,
        "residual_scale": float(residual_scale),
    }
    _emit(
        tracker.update(
            total_steps - 1,
            total_steps,
            unit="steps",
            message=f"Saving atomic DUS checkpoint {ckpt_id} and computing SHA-256…",
            force=True,
        )
    )
    out = _write_atomic_surgery_checkpoint(
        output_dir=output_dir,
        state_dict=new_sd,
        cfg_dict=cfg_dict,
        provenance=provenance,
        parent_state=src_state,
        checkpoint_id=ckpt_id,
        run_id=effective_run_id,
        phase="dus",
        storage=storage,
        project_dir=project_dir,
    )
    _emit(tracker.complete(f"DUS expanded model to {target_n_layers} layers ({ckpt_id})"))
    return out


def vocab_resize(
    source_checkpoint_dir: Path,
    output_dir: Path,
    new_vocab_size: int,
    *,
    init_method: str = "mean",
    noise_std: float = 0.0,
    storage: TelemetryStorage | None = None,
    project_dir: Path | None = None,
    run_id: str | None = None,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Resize embeddings/LM-head with FP8 mod-16 alignment and mean initialization."""
    if new_vocab_size % 16 != 0:
        raise ValueError(f"new_vocab_size must be divisible by 16, got {new_vocab_size}")
    tracker = ProgressTracker(step_total=1, eta_scope="job")

    def _emit(payload: dict[str, Any]) -> None:
        if progress_cb is not None:
            progress_cb(payload)

    _emit(
        tracker.start_phase(
            "surgery",
            "Vocabulary Resize",
            total=4,
            unit="steps",
            message="Loading source checkpoint weights…",
        )
    )
    src_dir = Path(source_checkpoint_dir).resolve()
    src_cfg = load_config(src_dir / "config.resolved.yaml")
    src_sd: dict[str, torch.Tensor] = torch.load(
        src_dir / "model.pt", map_location="cpu", weights_only=True
    )
    src_state = (
        json.loads((src_dir / "trainer_state.json").read_text(encoding="utf-8"))
        if (src_dir / "trainer_state.json").exists()
        else {}
    )

    old_vocab = int(src_cfg.data.tokenizer.vocab_size)
    _emit(
        tracker.update(
            1,
            4,
            unit="steps",
            message=f"Resizing embeddings ({old_vocab:,} → {new_vocab_size:,})…",
            force=True,
        )
    )
    new_sd = {k: v.clone() for k, v in src_sd.items()}

    def _resize_matrix(mat: torch.Tensor) -> torch.Tensor:
        old_v, dim = mat.shape
        copy_n = min(old_v, new_vocab_size)
        out = torch.empty((new_vocab_size, dim), dtype=mat.dtype)
        out[:copy_n].copy_(mat[:copy_n])
        if new_vocab_size > old_v:
            if init_method == "mean":
                fill_vec = mat.float().mean(dim=0, keepdim=True).expand(new_vocab_size - old_v, dim)
            else:
                fill_vec = torch.zeros((new_vocab_size - old_v, dim), dtype=torch.float32)
            if noise_std > 0.0:
                fill_vec = fill_vec + torch.randn_like(fill_vec) * float(noise_std)
            out[old_v:].copy_(fill_vec.to(dtype=mat.dtype))
        return out

    new_sd["embed_tokens.weight"] = _resize_matrix(src_sd["embed_tokens.weight"])
    _emit(
        tracker.update(
            2,
            4,
            unit="steps",
            message="Resized input embedding matrix; checking LM head…",
            force=True,
        )
    )
    if "lm_head.weight" in src_sd:
        new_sd["lm_head.weight"] = _resize_matrix(src_sd["lm_head.weight"])

    cfg_dict = src_cfg.model_dump(mode="python")
    cfg_dict["data"]["tokenizer"]["vocab_size"] = int(new_vocab_size)

    ckpt_id = f"ckpt_vocab_{new_vocab_size}_{uuid.uuid4().hex[:8]}"
    effective_run_id = run_id or str(src_state.get("run_id") or f"vocab_{uuid.uuid4().hex[:8]}")

    provenance = {
        "surgery": "vocab_resize",
        "source_checkpoint_dir": str(src_dir),
        "source_checkpoint_id": src_state.get("checkpoint_id"),
        "source_model_pt_sha256": lineage.sha256(src_dir / "model.pt"),
        "old_vocab_size": old_vocab,
        "new_vocab_size": int(new_vocab_size),
        "init_method": init_method,
        "noise_std": float(noise_std),
    }
    _emit(
        tracker.update(
            3,
            4,
            unit="steps",
            message=f"Writing resized checkpoint {ckpt_id} and computing SHA-256…",
            force=True,
        )
    )
    out = _write_atomic_surgery_checkpoint(
        output_dir=output_dir,
        state_dict=new_sd,
        cfg_dict=cfg_dict,
        provenance=provenance,
        parent_state=src_state,
        checkpoint_id=ckpt_id,
        run_id=effective_run_id,
        phase="vocab_resize",
        storage=storage,
        project_dir=project_dir,
    )
    _emit(tracker.complete(f"Vocabulary resized to {new_vocab_size:,} ({ckpt_id})"))
    return out


def cpt_load(
    source_path: Path,
    output_dir: Path,
    *,
    target_config: dict[str, Any] | None = None,
    storage: TelemetryStorage | None = None,
    project_dir: Path | None = None,
    run_id: str | None = None,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Load a local FIT checkpoint or HF safetensors model into a CPT-ready FIT checkpoint."""
    tracker = ProgressTracker(step_total=1, eta_scope="job")

    def _emit(payload: dict[str, Any]) -> None:
        if progress_cb is not None:
            progress_cb(payload)

    src = Path(source_path).resolve()
    _emit(
        tracker.start_phase(
            "surgery",
            "CPT Checkpoint Import",
            total=3,
            unit="steps",
            message=f"Loading source weights from {src.name}…",
        )
    )
    if (src / "model.pt").is_file():
        cfg = (
            load_config(src / "config.resolved.yaml").model_dump(mode="python")
            if target_config is None
            else dict(target_config)
        )
        sd = torch.load(src / "model.pt", map_location="cpu", weights_only=True)
        _emit(
            tracker.update(
                1,
                3,
                unit="steps",
                message="Loaded FIT checkpoint; hashing source model.pt…",
                force=True,
            )
        )
        src_sha = lineage.sha256(src / "model.pt")
        src_kind = "fit_checkpoint"
        src_state = (
            json.loads((src / "trainer_state.json").read_text(encoding="utf-8"))
            if (src / "trainer_state.json").exists()
            else {}
        )
    elif (src / "model.safetensors").is_file():
        from fit.export.hf_export import load_hf_to_fit

        model, hf_cfg = load_hf_to_fit(src)
        cfg = hf_cfg.model_dump(mode="python") if target_config is None else dict(target_config)
        sd = model.state_dict()
        _emit(
            tracker.update(
                1,
                3,
                unit="steps",
                message="Converted HuggingFace safetensors; hashing source weights…",
                force=True,
            )
        )
        src_sha = lineage.sha256(src / "model.safetensors")
        src_kind = "hf_safetensors"
        src_state = {}
    else:
        raise FileNotFoundError(
            f"Source {src} must contain either model.pt (FIT) or model.safetensors (HF)"
        )

    cfg["experiment"]["mode"] = "cpt"
    cfg["experiment"]["parent_checkpoint"] = str(src)
    ckpt_id = f"ckpt_cpt_{uuid.uuid4().hex[:8]}"
    effective_run_id = run_id or f"cpt_{uuid.uuid4().hex[:8]}"
    provenance = {
        "surgery": "cpt_load",
        "source_kind": src_kind,
        "source_path": str(src),
        "source_sha256": src_sha,
    }
    _emit(
        tracker.update(
            2,
            3,
            unit="steps",
            message=f"Writing CPT checkpoint {ckpt_id}…",
            force=True,
        )
    )
    out = _write_atomic_surgery_checkpoint(
        output_dir=output_dir,
        state_dict=sd,
        cfg_dict=cfg,
        provenance=provenance,
        parent_state=src_state,
        checkpoint_id=ckpt_id,
        run_id=effective_run_id,
        phase="cpt",
        storage=storage,
        project_dir=project_dir,
    )
    _emit(tracker.complete(f"Imported CPT checkpoint {ckpt_id}"))
    return out


def register_builtin_surgeries() -> None:
    """Register all 3 model surgery plugins into SURGERY_REGISTRY (idempotent)."""
    entries = (
        (
            "depth_upscale",
            depth_upscale,
            DUSParams,
            "Solar-style Depth Up-Scaling (DUS) cloning middle Transformer blocks with provenance.",
        ),
        (
            "cpt_load",
            cpt_load,
            CPTLoadParams,
            "Continual Pretraining loader importing local FIT checkpoints or HF safetensors.",
        ),
        (
            "vocab_resize",
            vocab_resize,
            VocabResizeParams,
            "Vocabulary & embedding matrix resize preserving mod-16 FP8 alignment and mean-init.",
        ),
    )
    for name, factory, params, desc in entries:
        if name not in SURGERY_REGISTRY:
            SURGERY_REGISTRY.register(name, factory, params, desc, hardware=("cpu", "cuda"))


register_builtin_surgeries()

__all__ = [
    "CPTLoadParams",
    "DUSParams",
    "VocabResizeParams",
    "compute_dus_layer_map",
    "cpt_load",
    "depth_upscale",
    "register_builtin_surgeries",
    "vocab_resize",
]
