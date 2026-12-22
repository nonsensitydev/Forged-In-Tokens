"""FIT checkpoint discovery, loading, device/dtype resolution, and non-destructive branching."""

from __future__ import annotations

import json
import os
import shutil
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from tokenizers import Tokenizer

from fit.config.composer import dump_yaml, load_config
from fit.config.schema import FitConfig
from fit.core import lineage
from fit.core.storage_paths import resolve_storage_paths
from fit.modeling.kernels import KernelDispatch
from fit.modeling.transformer import DecoderOnlyLM
from fit.posttrain.template import ChatTemplateConfig, normalize_template
from fit.telemetry import storage


@dataclass(slots=True)
class CheckpointInfo:
    """Normalized metadata for a FIT pretrained or post-trained checkpoint."""

    id: str
    run_id: str
    parent_id: str | None
    step: int
    tokens_seen: int
    phase: str
    stage: str
    path: Path
    rel_path: str
    created_at: str
    posttrain_meta: dict[str, Any] | None = None
    capabilities: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        caps = self.capabilities or inspect_checkpoint_capabilities(self.path, self.posttrain_meta)
        return {
            "id": self.id,
            "run_id": self.run_id,
            "parent_id": self.parent_id,
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "phase": self.phase,
            "stage": self.stage,
            "path": self.rel_path,
            "abs_path": str(self.path),
            "created_at": self.created_at,
            "posttrain_meta": self.posttrain_meta,
            "capabilities": caps,
            "mtp_capable": bool(caps.get("mtp_capable")),
            "mtp_num_predict": int(caps.get("mtp_num_predict") or 1),
            "mtp_source": caps.get("mtp_source"),
            "model_type": caps.get("model_type"),
            "is_hybrid": bool(caps.get("is_hybrid")),
            "default_chat_preset": caps.get("default_chat_preset") or "auto_chat",
        }


@dataclass(slots=True)
class LoadedCheckpoint:
    """Loaded DecoderOnlyLM model, tokenizer, config, and resolved checkpoint metadata."""

    model: DecoderOnlyLM
    tokenizer: Tokenizer
    tokenizer_path: Path
    config: FitConfig
    device: torch.device
    compute_dtype: torch.dtype
    checkpoint_dir: Path
    checkpoint_id: str
    posttrain_meta: dict[str, Any] | None
    pretrained_manifest: dict[str, Any] | None = None
    adapter_config: dict[str, Any] | None = None


def _dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def resolve_device_and_dtype(
    requested_device: str | None,
    cfg: FitConfig,
    *,
    requested_dtype: str | None = None,
) -> tuple[torch.device, str]:
    """Resolve effective torch.device and compute_dtype ('float32' or 'bfloat16')."""
    dev_str = (requested_device or "auto").strip()
    if not dev_str or dev_str == "auto":
        cfg_dev = cfg.experiment.device
        if cfg_dev.startswith("cuda") and torch.cuda.is_available():
            dev_str = cfg_dev
        elif torch.cuda.is_available() and cfg_dev != "cpu":
            dev_str = "cuda:0"
        else:
            dev_str = "cpu"
    device = torch.device(dev_str)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device {dev_str!r}, but CUDA is not available.")

    dt_req = (requested_dtype or "auto").strip().lower()
    if dt_req in ("float32", "fp32"):
        compute_dtype_name = "float32"
    elif dt_req in ("bfloat16", "bf16"):
        compute_dtype_name = "bfloat16"
    else:
        if device.type == "cpu":
            compute_dtype_name = "float32"
        else:
            compute_dtype_name = str(cfg.precision_and_kernels.compute_dtype)

    return device, compute_dtype_name


def resolve_project_tokenizer(
    project_dir: Path,
    *,
    project_config: FitConfig | None = None,
    checkpoint_dir: Path | None = None,
    tokenizer_path: Path | str | None = None,
) -> Path:
    """Resolve the existing project tokenizer.json without modifying or resizing vocabulary."""
    proj = Path(project_dir).resolve()
    expected = None
    if checkpoint_dir is not None:
        binding = _read_trainer_state(checkpoint_dir).get("validation_binding") or {}
        metadata = _read_posttrain_meta(checkpoint_dir) or {}
        expected = metadata.get("tokenizer_sha256") or binding.get("tokenizer_sha256")

    def matches(path: Path) -> bool:
        return path.is_file() and (not expected or lineage.sha256(path) == expected)

    if tokenizer_path is not None and str(tokenizer_path).strip():
        cand = Path(tokenizer_path)
        if not cand.is_absolute():
            cand = (proj / cand).resolve()
        if cand.is_dir():
            cand = cand / "tokenizer.json"
        if not matches(cand):
            raise FileNotFoundError(f"Tokenizer missing or does not match checkpoint: {cand}")
        return cand

    if checkpoint_dir is not None:
        ckpt_tok = Path(checkpoint_dir) / "tokenizer.json"
        if matches(ckpt_tok):
            return ckpt_tok.resolve()

    db_path = proj / "fit.db"
    if db_path.is_file():
        with closing(storage.TelemetryStorage(db_path)) as store:
            rows = store.conn.execute(
                "SELECT path FROM artifacts WHERE kind = 'tokenizer' ORDER BY created_at DESC"
            ).fetchall()
            for row in rows:
                p = Path(row["path"])
                if not p.is_absolute():
                    p = (proj / p).resolve()
                tok_file = p / "tokenizer.json" if p.is_dir() else p
                if matches(tok_file):
                    return tok_file.resolve()

    # Filesystem fallback (supports projects with custom storage buckets or exported tokenizers)
    cfg = project_config or (load_config(proj / "fit.yaml") if (proj / "fit.yaml").is_file() else None)
    paths = resolve_storage_paths(proj, cfg)
    search_roots = [
        paths["artifacts_dir"] / "tokenizer",
        proj / "artifacts" / "tokenizer",
        paths["exports_dir"],
        proj / "exports",
    ]
    for root in search_roots:
        if root.is_dir():
            candidates = sorted(
                root.rglob("tokenizer.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for candidate in candidates:
                if matches(candidate):
                    return candidate.resolve()

    raise FileNotFoundError(
        f"No tokenizer.json found in project {proj}. Run tokenizer preparation or provide tokenizer_path."
    )


def _read_posttrain_meta(ckpt_dir: Path) -> dict[str, Any] | None:
    meta_path = ckpt_dir / "posttrain_meta.json"
    if not meta_path.is_file():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _read_trainer_state(ckpt_dir: Path) -> dict[str, Any]:
    state_path = ckpt_dir / "trainer_state.json"
    if not state_path.is_file():
        return {}
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _read_pretrained_manifest(ckpt_dir: Path) -> dict[str, Any] | None:
    manifest_path = ckpt_dir / "pretrained_manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _read_adapter_config(ckpt_dir: Path) -> dict[str, Any] | None:
    cfg_path = ckpt_dir / "adapter_config.json"
    if not cfg_path.is_file():
        return None
    try:
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _is_valid_checkpoint_dir(path: Path) -> bool:
    return (
        (path / "model.pt").is_file()
        or (path / "pretrained_manifest.json").is_file()
        or ((path / "adapter_config.json").is_file() and (path / "adapter_weights.pt").is_file())
    )


def _checkpoint_mtime_ns(path: Path) -> int:
    for name in ("model.pt", "adapter_weights.pt", "pretrained_manifest.json"):
        cand = path / name
        if cand.is_file():
            return cand.stat().st_mtime_ns
    return path.stat().st_mtime_ns


def _infer_stage(phase: str, posttrain_meta: dict[str, Any] | None) -> str:
    if posttrain_meta and posttrain_meta.get("stage"):
        return str(posttrain_meta["stage"])
    low = phase.lower()
    for tag in ("pretrained_hf", "arch_adapt", "qlora", "lora", "qat", "pruned", "sft", "dpo"):
        if low.startswith(tag):
            return tag
    return "pretrained"


def inspect_checkpoint_capabilities(
    ckpt_dir: Path,
    posttrain_meta: dict[str, Any] | None = None,
    *,
    _depth: int = 0,
) -> dict[str, Any]:
    """Inspect a checkpoint directory for architecture, chat template, and MTP capabilities."""
    pt_meta = posttrain_meta if posttrain_meta is not None else _read_posttrain_meta(ckpt_dir)
    manifest = _read_pretrained_manifest(ckpt_dir)
    adapter_cfg = _read_adapter_config(ckpt_dir)

    hf_arch: dict[str, Any] = {}
    if manifest and isinstance(manifest.get("hf_arch"), dict):
        hf_arch = dict(manifest["hf_arch"])
    elif pt_meta and isinstance(pt_meta.get("hf_arch"), dict):
        hf_arch = dict(pt_meta["hf_arch"])

    parent_caps: dict[str, Any] | None = None
    if _depth < 2 and adapter_cfg and not hf_arch:
        raw_parent = adapter_cfg.get("parent_checkpoint_path")
        if raw_parent:
            p_dir = Path(str(raw_parent))
            if p_dir.is_dir():
                parent_caps = inspect_checkpoint_capabilities(p_dir, _depth=_depth + 1)

    cfg_model: dict[str, Any] = {}
    cfg_tok: dict[str, Any] = {}
    cfg_pack: dict[str, Any] = {}
    cfg_path = ckpt_dir / "config.resolved.yaml"
    if cfg_path.is_file():
        try:
            raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            if isinstance(raw_cfg, dict):
                cfg_model = raw_cfg.get("model") or {}
                data_sec = raw_cfg.get("data") or {}
                cfg_tok = data_sec.get("tokenizer") or {}
                cfg_pack = data_sec.get("packing") or {}
        except (OSError, yaml.YAMLError):
            pass

    hybrid_text = hf_arch.get("hybrid_text") if isinstance(hf_arch.get("hybrid_text"), dict) else {}
    native_mtp_available = bool(hf_arch.get("native_mtp_available"))
    hybrid_mtp_layers = int(hybrid_text.get("mtp_num_hidden_layers") or 0)
    hf_mtp_predict = int(hf_arch.get("mtp_num_predict") or 0)
    adapter_arch = (
        adapter_cfg.get("arch_adapt")
        if (adapter_cfg and isinstance(adapter_cfg.get("arch_adapt"), dict))
        else {}
    )
    adapter_mtp_predict = int(adapter_arch.get("mtp_num_predict") or 0)
    cfg_mtp_predict = int(cfg_model.get("mtp_num_predict") or 1)

    mtp_num_predict = max(
        1,
        hf_mtp_predict,
        adapter_mtp_predict,
        cfg_mtp_predict,
        (1 + hybrid_mtp_layers) if (native_mtp_available or hybrid_mtp_layers > 0) else 1,
    )
    mtp_source: str | None = None
    if native_mtp_available:
        mtp_source = "native_hf_mtp"
    elif adapter_mtp_predict > 1:
        mtp_source = "arch_adapt_mtp"
    elif cfg_mtp_predict > 1 or hf_mtp_predict > 1:
        mtp_source = "fit_mtp_heads"
    elif hybrid_mtp_layers > 0:
        mtp_source = "hf_config_mtp_declared"

    mtp_capable = bool(
        native_mtp_available or hybrid_mtp_layers > 0 or mtp_num_predict > 1
    )
    if not mtp_capable and parent_caps and parent_caps.get("mtp_capable"):
        mtp_capable = True
        mtp_num_predict = max(mtp_num_predict, int(parent_caps.get("mtp_num_predict") or 1))
        mtp_source = str(parent_caps.get("mtp_source") or "parent_mtp")

    model_type = (
        (manifest or {}).get("model_type")
        or (pt_meta or {}).get("model_type")
        or (parent_caps.get("model_type") if parent_caps else None)
        or ("qwen3_5" if hybrid_text else "fit_decoder")
    )
    is_hybrid = bool(
        hybrid_text
        or str(model_type or "").lower() in ("qwen3_5", "qwen3_5_text")
        or (parent_caps.get("is_hybrid") if parent_caps else False)
    )

    saved_preset = None
    if pt_meta and isinstance(pt_meta.get("chat_template"), dict):
        saved_preset = pt_meta["chat_template"].get("preset")
    if saved_preset:
        default_chat_preset = str(saved_preset)
    elif str(model_type or "").lower() in ("qwen3_5", "qwen3_5_text"):
        default_chat_preset = "qwen35_chat"
    else:
        default_chat_preset = "auto_chat"

    return {
        "mtp_capable": mtp_capable,
        "mtp_num_predict": int(mtp_num_predict),
        "mtp_max_draft_steps": max(0, int(mtp_num_predict) - 1),
        "mtp_source": mtp_source,
        "native_mtp_available": native_mtp_available,
        "mtp_num_hidden_layers": hybrid_mtp_layers,
        "model_type": str(model_type) if model_type else "fit_decoder",
        "is_hybrid": is_hybrid,
        "default_chat_preset": default_chat_preset,
        "has_model_pt": (ckpt_dir / "model.pt").is_file(),
        "has_pretrained_manifest": manifest is not None,
        "has_adapter": adapter_cfg is not None,
        "vocab_size": int(
            hf_arch.get("vocab_size")
            or (pt_meta or {}).get("vocab_size")
            or cfg_tok.get("vocab_size")
            or 0
        ),
        "n_layers": int(hf_arch.get("n_layers") or cfg_model.get("n_layers") or 0),
        "d_model": int(hf_arch.get("d_model") or cfg_model.get("d_model") or 0),
        "seq_len": int(cfg_pack.get("seq_len") or hf_arch.get("max_seq_len") or 0),
    }


def list_project_checkpoints(project_dir: Path, *, project_config: FitConfig | None = None) -> list[CheckpointInfo]:
    """List all FIT checkpoints registered in fit.db plus any valid checkpoint dirs on disk."""
    proj = Path(project_dir).resolve()
    cfg = project_config or (load_config(proj / "fit.yaml") if (proj / "fit.yaml").is_file() else None)
    ckpts_root = resolve_storage_paths(proj, cfg)["checkpoints_dir"]

    seen_abs: set[Path] = set()
    results: list[CheckpointInfo] = []

    db_path = proj / "fit.db"
    if db_path.is_file():
        with closing(storage.connect(db_path)) as db:
            rows = db.execute(
                "SELECT * FROM checkpoints ORDER BY created_at ASC, step ASC"
            ).fetchall()
        for row in rows:
            raw_p = Path(row["path"])
            abs_p = raw_p.resolve() if raw_p.is_absolute() else (proj / raw_p).resolve()
            if not _is_valid_checkpoint_dir(abs_p):
                continue
            seen_abs.add(abs_p)
            pt_meta = _read_posttrain_meta(abs_p)
            phase = str(row["phase"] or "")
            rel = abs_p.relative_to(proj).as_posix() if abs_p.is_relative_to(proj) else str(abs_p)
            results.append(
                CheckpointInfo(
                    id=str(row["id"]),
                    run_id=str(row["run_id"]),
                    parent_id=str(row["parent_id"]) if row["parent_id"] else None,
                    step=int(row["step"]),
                    tokens_seen=int(row["tokens_seen"]),
                    phase=phase,
                    stage=_infer_stage(phase, pt_meta),
                    path=abs_p,
                    rel_path=rel,
                    created_at=str(row["created_at"] or ""),
                    posttrain_meta=pt_meta,
                    capabilities=inspect_checkpoint_capabilities(abs_p, pt_meta),
                )
            )

    if ckpts_root.is_dir():
        marker_files = (
            list(ckpts_root.rglob("model.pt"))
            + list(ckpts_root.rglob("pretrained_manifest.json"))
            + list(ckpts_root.rglob("adapter_config.json"))
        )
        for marker in sorted(marker_files):
            abs_p = marker.parent.resolve()
            if abs_p in seen_abs or abs_p.name.startswith(".tmp_"):
                continue
            if not _is_valid_checkpoint_dir(abs_p):
                continue
            if not (abs_p / "config.resolved.yaml").is_file():
                continue
            seen_abs.add(abs_p)
            state = _read_trainer_state(abs_p)
            pt_meta = _read_posttrain_meta(abs_p)
            phase = str(state.get("phase") or (pt_meta or {}).get("stage") or "checkpoint")
            rel = abs_p.relative_to(proj).as_posix() if abs_p.is_relative_to(proj) else str(abs_p)
            ckpt_id = str(state.get("checkpoint_id") or f"{abs_p.parent.name}_{abs_p.name}")
            results.append(
                CheckpointInfo(
                    id=ckpt_id,
                    run_id=str(state.get("run_id") or abs_p.parent.name),
                    parent_id=state.get("parent_id"),
                    step=int(state.get("step") or 0),
                    tokens_seen=int(state.get("tokens_seen") or 0),
                    phase=phase,
                    stage=_infer_stage(phase, pt_meta),
                    path=abs_p,
                    rel_path=rel,
                    created_at=time.strftime(
                        "%Y-%m-%dT%H:%M:%SZ", time.gmtime(_checkpoint_mtime_ns(abs_p) / 1e9)
                    ),
                    posttrain_meta=pt_meta,
                    capabilities=inspect_checkpoint_capabilities(abs_p, pt_meta),
                )
            )

    # A restored directory may have no database row. Merge both sources chronologically.
    results.sort(
        key=lambda item: (
            item.created_at.replace(" ", "T")[:19],
            _checkpoint_mtime_ns(item.path),
            item.step,
        )
    )
    return results


def resolve_checkpoint(
    project_dir: Path,
    *,
    project_config: FitConfig | None = None,
    checkpoint_id: str | None = None,
    checkpoint_path: Path | str | None = None,
) -> CheckpointInfo:
    """Resolve a parent/target checkpoint by ID, path, or latest available in the project."""
    proj = Path(project_dir).resolve()
    all_ckpts = list_project_checkpoints(proj, project_config=project_config)

    if checkpoint_path is not None and str(checkpoint_path).strip():
        raw = Path(checkpoint_path)
        abs_p = raw.resolve() if raw.is_absolute() else (proj / raw).resolve()
        if not _is_valid_checkpoint_dir(abs_p):
            raise FileNotFoundError(
                f"Checkpoint weights (model.pt, adapter_weights.pt, or pretrained_manifest.json) not found in {abs_p}"
            )
        for item in all_ckpts:
            if item.path == abs_p:
                return item
        state = _read_trainer_state(abs_p)
        pt_meta = _read_posttrain_meta(abs_p)
        phase = str(state.get("phase") or (pt_meta or {}).get("stage") or "checkpoint")
        rel = abs_p.relative_to(proj).as_posix() if abs_p.is_relative_to(proj) else str(abs_p)
        return CheckpointInfo(
            id=str(state.get("checkpoint_id") or f"{abs_p.parent.name}_{abs_p.name}"),
            run_id=str(state.get("run_id") or abs_p.parent.name),
            parent_id=state.get("parent_id"),
            step=int(state.get("step") or 0),
            tokens_seen=int(state.get("tokens_seen") or 0),
            phase=phase,
            stage=_infer_stage(phase, pt_meta),
            path=abs_p,
            rel_path=rel,
            created_at="",
            posttrain_meta=pt_meta,
        )

    if checkpoint_id:
        for item in all_ckpts:
            if item.id == checkpoint_id:
                return item
        raise FileNotFoundError(f"Checkpoint {checkpoint_id!r} not found in project {proj}")

    if not all_ckpts:
        raise FileNotFoundError(f"No checkpoints found in project {proj}")
    return all_ckpts[-1]


_ARCH_OVERRIDE_KEYS = (
    "loop_count",
    "loop_start_layer",
    "loop_end_layer",
    "loop_gate",
    "loop_step_embedding",
    "mtp_num_predict",
    "mtp_loss_weight",
)


def _is_arch_adapt_param_key(key: str) -> bool:
    return key in ("loop_gates", "loop_step_embed") or key.startswith("mtp_heads.")


def load_model_for_posttrain(
    project_dir: Path,
    *,
    project_config: FitConfig | None = None,
    checkpoint_id: str | None = None,
    checkpoint_path: Path | str | None = None,
    tokenizer_path: Path | str | None = None,
    device: str | None = "auto",
    dtype: str | None = "auto",
    force_eager: bool = False,
    master_weights: bool = False,
    quantize_4bit: bool = False,
    nf4_blocksize: int = 64,
    arch_overrides: dict[str, Any] | None = None,
) -> LoadedCheckpoint:
    """Load a FIT checkpoint, zero-copy HF pretrained checkpoint, or LoRA/QLoRA/ArchAdapt adapter."""
    proj = Path(project_dir).resolve()
    ckpt_info = resolve_checkpoint(
        proj, checkpoint_id=checkpoint_id, checkpoint_path=checkpoint_path, project_config=project_config
    )
    ckpt_dir = ckpt_info.path

    cfg_path = ckpt_dir / "config.resolved.yaml"
    if cfg_path.is_file():
        base_cfg = load_config(cfg_path)
    else:
        base_cfg = project_config or load_config(proj / "fit.yaml")

    adapter_cfg = _read_adapter_config(ckpt_dir)
    if adapter_cfg is not None and not (ckpt_dir / "model.pt").is_file():
        # Load parent base checkpoint first, apply saved ArchAdapt + LoRA/QLoRA wrapper, then load deltas
        parent_id = adapter_cfg.get("parent_checkpoint_id")
        parent_path = adapter_cfg.get("parent_checkpoint_path")
        from fit.posttrain.qlora import LoRAConfig, apply_lora, load_adapter_state_dict

        method_str = str(adapter_cfg.get("method", "lora"))
        saved_arch = adapter_cfg.get("arch_adapt")
        merged_arch: dict[str, Any] = {}
        if isinstance(saved_arch, dict):
            merged_arch.update(saved_arch)
        if arch_overrides:
            merged_arch.update(arch_overrides)

        lora_cfg = LoRAConfig(
            method=method_str,  # type: ignore[arg-type]
            rank=int(adapter_cfg.get("rank", 16)),
            alpha=float(adapter_cfg.get("alpha", 32.0)),
            dropout=float(adapter_cfg.get("dropout", 0.0)),
            target_modules=list(adapter_cfg.get("target_modules") or []),
            nf4_blocksize=int(adapter_cfg.get("nf4_blocksize", 64)),
            arch_adapt=merged_arch or None,
        )
        base_loaded = load_model_for_posttrain(
            proj, project_config=project_config,
            checkpoint_id=str(parent_id) if parent_id else None,
            checkpoint_path=str(parent_path) if parent_path and not parent_id else None,
            tokenizer_path=tokenizer_path or str(ckpt_dir / "tokenizer.json"),
            device=device,
            dtype=dtype,
            force_eager=force_eager,
            master_weights=False,
            quantize_4bit=(
                quantize_4bit
                or lora_cfg.method == "qlora"
                or bool(adapter_cfg.get("quantize_base_4bit"))
            ),
            nf4_blocksize=int(lora_cfg.nf4_blocksize),
            arch_overrides=merged_arch or None,
        )
        apply_lora(base_loaded.model, lora_cfg)
        if scripts := adapter_cfg.get("discouraged_scripts"):
            from fit.posttrain.language import ScriptGate

            base_loaded.model.script_gate = ScriptGate(
                base_loaded.model.d_model, base_loaded.model.vocab_size, scripts
            ).to(base_loaded.device)
        adapter_sd = torch.load(
            ckpt_dir / "adapter_weights.pt", map_location="cpu", weights_only=True
        )
        load_adapter_state_dict(
            base_loaded.model,
            adapter_sd,
            allow_no_lora=(lora_cfg.method == "heads_only"),
        )
        base_loaded.checkpoint_dir = ckpt_dir
        base_loaded.checkpoint_id = ckpt_info.id
        base_loaded.posttrain_meta = ckpt_info.posttrain_meta
        base_loaded.adapter_config = adapter_cfg
        return base_loaded

    tok_file = resolve_project_tokenizer(
        proj, project_config=project_config, checkpoint_dir=ckpt_dir, tokenizer_path=tokenizer_path
    )
    tokenizer = Tokenizer.from_file(str(tok_file))

    manifest = _read_pretrained_manifest(ckpt_dir)
    hf_arch = dict((manifest or {}).get("hf_arch") or {}) if manifest else None
    meta_hf_arch = (ckpt_info.posttrain_meta or {}).get("hf_arch")
    if hf_arch is None and isinstance(meta_hf_arch, dict):
        hf_arch = dict(meta_hf_arch)

    # Apply explicit architecture overrides (e.g. retrofitting Looped Transformer / MTP onto existing models)
    clean_arch_overrides: dict[str, Any] = {}
    if arch_overrides:
        for k in _ARCH_OVERRIDE_KEYS:
            if k in arch_overrides:
                clean_arch_overrides[k] = arch_overrides[k]

    model_vocab_size = int((hf_arch or {}).get("vocab_size", base_cfg.data.tokenizer.vocab_size))
    tok_vocab_size = int(tokenizer.get_vocab_size())
    if tok_vocab_size > model_vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size ({tok_vocab_size}) exceeds checkpoint vocab_size ({model_vocab_size}); "
            "conversational post-training does not resize embeddings."
        )

    # Imported manifests are portable and have a CPU placeholder in fit.yaml.
    if (device or "auto") == "auto" and manifest and torch.cuda.is_available():
        device = "cuda:0"
    torch_device, dtype_name = resolve_device_and_dtype(device, base_cfg, requested_dtype=dtype)
    target_dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float32

    cfg_dict = base_cfg.model_dump(mode="python")
    cfg_dict["experiment"]["device"] = str(torch_device)
    cfg_dict["precision_and_kernels"]["compute_dtype"] = dtype_name
    cfg_dict["precision_and_kernels"]["fp8_backend"] = "none"
    cfg_dict["precision_and_kernels"]["torch_compile"]["enabled"] = False
    if force_eager or torch_device.type == "cpu":
        cfg_dict["precision_and_kernels"]["fused_kernels"]["liger_rmsnorm"] = False
        cfg_dict["precision_and_kernels"]["fused_kernels"]["liger_rope"] = False
        cfg_dict["precision_and_kernels"]["fused_kernels"]["liger_swiglu"] = False

    if clean_arch_overrides:
        if hf_arch is not None:
            hf_arch = {**hf_arch, **clean_arch_overrides}
        else:
            for k, v in clean_arch_overrides.items():
                cfg_dict["model"][k] = v

    eff_cfg = FitConfig.model_validate(cfg_dict)

    dispatch = KernelDispatch.from_config(eff_cfg, torch_device)
    model = DecoderOnlyLM(
        eff_cfg,
        kernel_dispatch=dispatch,
        hf_overrides=hf_arch,
        defer_base_init=manifest is not None and not (ckpt_dir / "model.pt").exists(),
    )

    if (ckpt_dir / "model.pt").is_file():
        state_dict = torch.load(ckpt_dir / "model.pt", map_location="cpu", weights_only=True)
        if "script_gate.mask" in state_dict:
            from fit.posttrain.language import ScriptGate

            model.script_gate = ScriptGate(
                model.d_model, model.vocab_size, ckpt_info.posttrain_meta["discouraged_scripts"]
            )
        emb_weight = state_dict.get("embed_tokens.weight")
        if emb_weight is not None and int(emb_weight.shape[0]) != model.vocab_size:
            raise ValueError(
                f"Checkpoint embed_tokens.weight rows ({emb_weight.shape[0]}) != config vocab_size ({model.vocab_size})"
            )
        if clean_arch_overrides:
            incompatible = model.load_state_dict(state_dict, strict=False)
            bad_missing = [k for k in incompatible.missing_keys if not _is_arch_adapt_param_key(k)]
            bad_unexpected = [
                k for k in incompatible.unexpected_keys if not _is_arch_adapt_param_key(k)
            ]
            if bad_missing or bad_unexpected:
                raise RuntimeError(
                    f"Checkpoint state_dict mismatch during architecture retrofit: "
                    f"missing={bad_missing}, unexpected={bad_unexpected}"
                )
        else:
            model.load_state_dict(state_dict, strict=True)
        if master_weights and torch_device.type == "cuda":
            model.to(device=torch_device, dtype=torch.float32)
        else:
            dispatch.apply_to_model(model)
            if quantize_4bit:
                from fit.posttrain.qlora import DEFAULT_LORA_TARGETS, NF4Linear, _set_submodule

                target_set = set(DEFAULT_LORA_TARGETS)
                for mod_name, mod in list(model.named_modules()):
                    if (
                        not mod_name.startswith("mtp_heads.")
                        and mod_name.rsplit(".", 1)[-1] in target_set
                        and isinstance(mod, torch.nn.Linear)
                    ):
                        _set_submodule(
                            model,
                            mod_name,
                            NF4Linear.from_linear(
                                mod, blocksize=int(nf4_blocksize), absmax_dtype=target_dtype
                            ),
                        )
    elif manifest is not None:
        from fit.posttrain.pretrained import load_hf_into_model

        eff_load_dtype = (
            torch.float32 if (master_weights and torch_device.type == "cuda") else target_dtype
        )
        load_hf_into_model(
            model,
            Path(manifest["hf_dir"]),
            device=torch_device,
            target_dtype=eff_load_dtype,
            quantize_4bit=quantize_4bit,
            nf4_blocksize=nf4_blocksize,
        )
    else:
        raise FileNotFoundError(f"Checkpoint directory has no loadable weights: {ckpt_dir}")

    return LoadedCheckpoint(
        model=model,
        tokenizer=tokenizer,
        tokenizer_path=tok_file,
        config=eff_cfg,
        device=torch_device,
        compute_dtype=model.compute_dtype,
        checkpoint_dir=ckpt_dir,
        checkpoint_id=ckpt_info.id,
        posttrain_meta=ckpt_info.posttrain_meta,
        pretrained_manifest=manifest,
        adapter_config=adapter_cfg,
    )


def register_posttrain_run(
    project_dir: Path,
    *,
    run_id: str,
    run_name: str,
    stage: str,
    cfg: FitConfig,
    parent_checkpoint_id: str,
    device: str,
    env_meta: dict[str, Any] | None = None,
) -> TelemetryContext:
    """Register a post-training run in fit.db and open its TelemetryStorage."""
    proj = Path(project_dir).resolve()
    if Path(run_id).name != run_id or run_id in {"", ".", ".."}:
        raise ValueError("Expected a single run identifier.")
    runs_dir = proj / "runs" / run_id
    runs_dir.mkdir(parents=True, exist_ok=True)
    store = storage.TelemetryStorage(proj / "fit.db", metrics_jsonl_path=runs_dir / "metrics.jsonl")
    proj_id = lineage.register_project(store.conn, proj, cfg.model_dump(mode="python"))
    store.create_run(
        run_id=run_id,
        project_id=proj_id,
        name=run_name,
        mode=stage,
        model_preset=cfg.presets.model,
        language_preset=cfg.presets.language,
        status="running",
        parent_checkpoint_id=parent_checkpoint_id,
        device=device,
        pid=os.getpid(),
        config_yaml=dump_yaml(cfg),
        env=env_meta or {},
    )
    return TelemetryContext(storage=store, project_id=proj_id, run_dir=runs_dir)


@dataclass(slots=True)
class TelemetryContext:
    storage: storage.TelemetryStorage
    project_id: str
    run_dir: Path


def _assert_branch_does_not_overwrite_parent(target_dir: Path, parent_dir: Path) -> None:
    t = target_dir.resolve()
    p = parent_dir.resolve()
    if t == p or t.is_relative_to(p) or p.is_relative_to(t):
        raise ValueError(
            f"Refusing to write post-trained checkpoint into parent checkpoint path ({t} vs {p})"
        )


def save_branched_checkpoint(
    *,
    project_config: FitConfig | None = None,
    project_dir: Path,
    model: DecoderOnlyLM,
    cfg: FitConfig,
    run_id: str,
    stage: str,
    step: int,
    tokens_seen: int,
    parent_checkpoint_id: str,
    parent_checkpoint_dir: Path,
    template: ChatTemplateConfig | dict[str, Any],
    hyperparams: dict[str, Any],
    metrics: dict[str, Any],
    dataset_path: str,
    validation_path: str | None = None,
    tokenizer_path: Path | None = None,
    reference_checkpoint_id: str | None = None,
    reference_checkpoint_path: str | None = None,
    store: storage.TelemetryStorage | None = None,
    is_milestone: bool = True,
    wall_time_s: float = 0.0,
    adapter_only: bool = False,
    adapter_config: dict[str, Any] | None = None,
    hf_arch: dict[str, Any] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> CheckpointInfo:
    """Atomically write a branched post-training checkpoint without ever modifying the parent."""
    proj = Path(project_dir).resolve()
    project_config = project_config or (load_config(proj / "fit.yaml") if (proj / "fit.yaml").is_file() else cfg)
    storage_paths = resolve_storage_paths(proj, project_config)
    run_ckpt_root = Path(storage_paths["checkpoints_dir"]) / run_id
    target_dir = (run_ckpt_root / f"step_{step:08d}").resolve()
    _assert_branch_does_not_overwrite_parent(target_dir, parent_checkpoint_dir)

    run_ckpt_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = run_ckpt_root / f".tmp_{step:08d}_{os.getpid()}"
    if target_dir.exists():
        raise FileExistsError(f"Checkpoint already exists: {target_dir}")
    tmp_dir.mkdir(parents=True, exist_ok=False)
    source_tok = resolve_project_tokenizer(
        proj, project_config=project_config, checkpoint_dir=parent_checkpoint_dir, tokenizer_path=tokenizer_path
    )
    shutil.copyfile(source_tok, tmp_dir / "tokenizer.json")

    ckpt_id = f"ckpt_{run_id}_s{step:08d}"
    tmpl = normalize_template(template)

    saved_adapter_meta: dict[str, Any] | None = None
    arch_summary = (
        model.arch_summary()
        if (getattr(model, "loop_count", 1) > 1 or getattr(model, "mtp_num_predict", 1) > 1)
        else None
    )
    if adapter_only:
        from fit.posttrain.qlora import LoRAConfig, save_adapter_files

        merged_adapter_in = dict(adapter_config or {})
        if arch_summary is not None and not merged_adapter_in.get("arch_adapt"):
            merged_adapter_in["arch_adapt"] = arch_summary
        lora_cfg = LoRAConfig.model_validate(merged_adapter_in)
        saved_adapter_meta = save_adapter_files(
            tmp_dir,
            model,
            lora_cfg,
            parent_checkpoint_id=parent_checkpoint_id,
            parent_checkpoint_path=str(parent_checkpoint_dir.resolve()),
        )
    else:
        # Save weights on CPU so checkpoints are portable across devices
        cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(cpu_sd, tmp_dir / "model.pt")

    effective_hf_arch = (
        dict(hf_arch)
        if hf_arch is not None
        else (dict(getattr(model, "hf_overrides", None) or {}) or None)
    )
    if arch_summary is not None and effective_hf_arch is not None:
        effective_hf_arch.update(arch_summary)

    cfg_dict = cfg.model_dump(mode="python")
    cfg_dict["experiment"]["mode"] = "cpt"
    cfg_dict["experiment"]["parent_checkpoint"] = str(parent_checkpoint_dir.resolve())
    cfg_dict["experiment"]["run_name"] = run_id
    if arch_summary is not None and effective_hf_arch is None:
        cfg_dict["model"].update(arch_summary)
    saved_cfg = FitConfig.model_validate(cfg_dict)
    (tmp_dir / "config.resolved.yaml").write_text(dump_yaml(saved_cfg), encoding="utf-8")
    created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    posttrain_meta = {
        "stage": stage,
        "tokenizer_sha256": lineage.sha256(tmp_dir / "tokenizer.json"),
        "checkpoint_id": ckpt_id,
        "run_id": run_id,
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "parent_checkpoint_id": parent_checkpoint_id,
        "parent_checkpoint_path": str(parent_checkpoint_dir.resolve()),
        "reference_checkpoint_id": reference_checkpoint_id,
        "reference_checkpoint_path": reference_checkpoint_path,
        "chat_template": tmpl.model_dump(mode="json"),
        "discouraged_scripts": model.script_gate.scripts if model.script_gate is not None else [],
        "vocab_size": int(model.vocab_size),
        "vocab_resized": False,
        "adapter_only": bool(adapter_only),
        "adapter_config": saved_adapter_meta,
        "hf_arch": effective_hf_arch,
        "dataset_path": str(dataset_path),
        "validation_path": str(validation_path) if validation_path else None,
        "hyperparams": hyperparams,
        "metrics": metrics,
        "created_at": created_at,
        **(extra_meta or {}),
    }
    (tmp_dir / "posttrain_meta.json").write_text(
        json.dumps(posttrain_meta, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    trainer_state = {
        "checkpoint_id": ckpt_id,
        "run_id": run_id,
        "parent_id": parent_checkpoint_id,
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "wall_time_s": float(wall_time_s),
        "phase": stage,
        "val_bpb": {},
        "posttrain": {
            "stage": stage,
            "parent_checkpoint_id": parent_checkpoint_id,
            "reference_checkpoint_id": reference_checkpoint_id,
        },
    }
    (tmp_dir / "trainer_state.json").write_text(
        json.dumps(trainer_state, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    tmp_dir.rename(target_dir)

    disk_bytes = _dir_size_bytes(target_dir)
    rel_path = (
        target_dir.relative_to(proj).as_posix()
        if target_dir.is_relative_to(proj)
        else str(target_dir)
    )

    if store is not None:
        store.record_checkpoint(
            checkpoint_id=ckpt_id,
            run_id=run_id,
            step=int(step),
            tokens_seen=int(tokens_seen),
            phase=stage,
            path=rel_path,
            parent_id=parent_checkpoint_id,
            val_bpb={k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))},
            disk_bytes=disk_bytes,
            is_milestone=is_milestone,
        )

    return CheckpointInfo(
        id=ckpt_id,
        run_id=run_id,
        parent_id=parent_checkpoint_id,
        step=int(step),
        tokens_seen=int(tokens_seen),
        phase=stage,
        stage=stage,
        path=target_dir,
        rel_path=rel_path,
        created_at=created_at,
        posttrain_meta=posttrain_meta,
    )


def merge_adapter_checkpoint(
    project_dir: Path | str,
    checkpoint_id: str,
    *,
    output_name: str | None = None,
    device: str = "cpu",
    dtype: str = "auto",
) -> CheckpointInfo:
    """Merge a saved LoRA/QLoRA adapter checkpoint into a standalone ``model.pt`` checkpoint."""
    from fit.posttrain.qlora import merge_lora_weights

    proj = Path(project_dir).resolve()
    loaded = load_model_for_posttrain(proj, checkpoint_id=checkpoint_id, device=device, dtype=dtype)
    if loaded.adapter_config is None:
        raise ValueError(f"Checkpoint {checkpoint_id!r} is not a LoRA/QLoRA adapter checkpoint.")
    merged_count = merge_lora_weights(loaded.model)
    run_id = output_name or f"merged_{loaded.checkpoint_id[:18]}_{os.getpid()}"
    tele_ctx = register_posttrain_run(
        proj,
        run_id=run_id,
        run_name=run_id,
        stage="sft",
        cfg=loaded.config,
        parent_checkpoint_id=loaded.checkpoint_id,
        device=str(loaded.device),
        env_meta={"merged_from": loaded.checkpoint_id, "merged_layers": merged_count},
    )
    try:
        ckpt = save_branched_checkpoint(
            project_dir=proj,
            model=loaded.model,
            cfg=loaded.config,
            run_id=run_id,
            stage="sft",
            step=0,
            tokens_seen=0,
            parent_checkpoint_id=loaded.checkpoint_id,
            parent_checkpoint_dir=loaded.checkpoint_dir,
            tokenizer_path=loaded.tokenizer_path,
            template=(loaded.posttrain_meta or {}).get("chat_template") or ChatTemplateConfig(),
            hyperparams={"merged_from": loaded.checkpoint_id, "merged_layers": merged_count},
            metrics={},
            dataset_path=(loaded.posttrain_meta or {}).get("dataset_path") or "",
            store=tele_ctx.storage,
            is_milestone=True,
            adapter_only=False,
            hf_arch=loaded.model.hf_overrides or None,
        )
        tele_ctx.storage.update_run_status(
            run_id, "completed", finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        )
        return ckpt
    finally:
        tele_ctx.storage.close()


__all__ = [
    "CheckpointInfo",
    "LoadedCheckpoint",
    "TelemetryContext",
    "list_project_checkpoints",
    "load_model_for_posttrain",
    "merge_adapter_checkpoint",
    "register_posttrain_run",
    "resolve_checkpoint",
    "resolve_device_and_dtype",
    "resolve_project_tokenizer",
    "save_branched_checkpoint",
]
