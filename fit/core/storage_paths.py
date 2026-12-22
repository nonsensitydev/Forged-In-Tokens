"""Relocatable project storage buckets, drive inspection, and per-action resource estimation."""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from fit.config.schema import FitConfig
from fit.core import hardware
from fit.modeling.calculator import count_parameters, estimate_vram

_BYTES_PER_GB = 1024**3
_BYTES_PER_MB = 1024**2


def _strip_quotes(raw: str | None) -> str:
    text = (raw or "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        text = text[1:-1].strip()
    return text


_GGUF_BPP: dict[str, float] = {
    "F32": 4.0,
    "F16": 2.0,
    "BF16": 2.0,
    "Q8_0": 1.06,
    "Q6_K": 0.82,
    "Q5_K_M": 0.70,
    "Q5_K_S": 0.68,
    "Q4_K_M": 0.58,
    "Q4_K_S": 0.55,
    "Q3_K_M": 0.48,
    "Q2_K": 0.38,
}


def _cfg_dict(config: FitConfig | Mapping[str, Any] | None) -> dict[str, Any]:
    if config is None:
        return {}
    if isinstance(config, FitConfig):
        return config.model_dump(mode="python")
    if isinstance(config, Mapping):
        return dict(config)
    raise TypeError(f"Expected FitConfig or mapping, got {type(config).__name__}")


def _resolve_bucket_path(project_dir: Path, raw: str | None, default: Path) -> Path:
    cleaned = _strip_quotes(raw)
    if not cleaned:
        return default.resolve()
    p = Path(cleaned).expanduser()
    return p.resolve() if p.is_absolute() else (project_dir / p).resolve()


def resolve_storage_paths(
    project_dir: Path, config: FitConfig | Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Resolve effective project storage bucket directories and whether each is customized."""
    proj = Path(project_dir).resolve()
    cfg = _cfg_dict(config)
    storage_cfg = (cfg.get("project") or {}).get("storage") or {}

    default_artifacts = (proj / "artifacts").resolve()
    default_checkpoints = (proj / "checkpoints").resolve()
    default_exports = (proj / "exports").resolve()

    artifacts_raw = _strip_quotes(storage_cfg.get("artifacts_dir"))
    checkpoints_raw = _strip_quotes(storage_cfg.get("checkpoints_dir"))
    exports_raw = _strip_quotes(storage_cfg.get("exports_dir"))
    scratch_raw = _strip_quotes(storage_cfg.get("scratch_dir"))

    artifacts_dir = _resolve_bucket_path(proj, artifacts_raw, default_artifacts)
    checkpoints_dir = _resolve_bucket_path(proj, checkpoints_raw, default_checkpoints)
    exports_dir = _resolve_bucket_path(proj, exports_raw, default_exports)
    default_scratch = (artifacts_dir / ".scratch").resolve()
    scratch_dir = _resolve_bucket_path(proj, scratch_raw, default_scratch)

    return {
        "project_dir": proj,
        "artifacts_dir": artifacts_dir,
        "checkpoints_dir": checkpoints_dir,
        "exports_dir": exports_dir,
        "scratch_dir": scratch_dir,
        "imported_data_dir": (proj / "data" / "imported").resolve(),
        "default_artifacts_dir": default_artifacts,
        "default_checkpoints_dir": default_checkpoints,
        "default_exports_dir": default_exports,
        "default_scratch_dir": default_scratch,
        "artifacts_custom": bool(artifacts_raw),
        "checkpoints_custom": bool(checkpoints_raw),
        "exports_custom": bool(exports_raw),
        "scratch_custom": bool(scratch_raw),
    }


def extract_drive_label(path: Path) -> str:
    """Return Windows drive letter (e.g. 'D:') or POSIX mount point."""
    resolved = Path(path).expanduser()
    if resolved.drive:
        return resolved.drive.rstrip("\\/").upper()
    cur = resolved if resolved.exists() else resolved.parent
    while cur != cur.parent:
        if os.path.ismount(cur):
            return str(cur)
        cur = cur.parent
    return str(cur)


def _nearest_existing_ancestor(path: Path) -> Path | None:
    cur = Path(path).expanduser()
    for candidate in (cur, *cur.parents):
        try:
            if candidate.exists():
                return candidate
        except OSError:
            continue
    return None


def drive_info(path: Path) -> dict[str, Any]:
    """Return drive label and disk free/total/used bytes for a target path."""
    target = Path(path).expanduser()
    drive = extract_drive_label(target)
    anchor = _nearest_existing_ancestor(target)
    free_bytes: int | None = None
    total_bytes: int | None = None
    used_bytes: int | None = None
    if anchor is not None:
        try:
            usage = shutil.disk_usage(anchor)
            free_bytes = int(usage.free)
            total_bytes = int(usage.total)
            used_bytes = int(usage.used)
        except OSError:
            pass
    return {
        "path": str(target),
        "drive": drive,
        "free_bytes": free_bytes,
        "total_bytes": total_bytes,
        "used_bytes": used_bytes,
        "exists": target.exists(),
    }


def dir_size_bytes(path: Path) -> int:
    """Compute total regular file size under `path` safely."""
    target = Path(path)
    if not target.exists():
        return 0
    if target.is_file():
        try:
            return int(target.stat().st_size)
        except OSError:
            return 0
    total = 0
    try:
        for item in target.rglob("*"):
            try:
                if item.is_file():
                    total += int(item.stat().st_size)
            except OSError:
                continue
    except OSError:
        return total
    return total


def list_mounted_drives() -> list[dict[str, Any]]:
    """Enumerate mounted drives/roots with free and total space."""
    entries: list[dict[str, Any]] = []
    if os.name == "nt":
        for code in range(ord("A"), ord("Z") + 1):
            letter = f"{chr(code)}:"
            root = Path(f"{letter}\\")
            try:
                if root.exists():
                    usage = shutil.disk_usage(root)
                    entries.append(
                        {
                            "drive": letter,
                            "path": str(root),
                            "free_bytes": int(usage.free),
                            "total_bytes": int(usage.total),
                            "used_bytes": int(usage.used),
                        }
                    )
            except OSError:
                continue
        return entries

    root = Path("/")
    try:
        usage = shutil.disk_usage(root)
        entries.append(
            {
                "drive": "/",
                "path": "/",
                "free_bytes": int(usage.free),
                "total_bytes": int(usage.total),
                "used_bytes": int(usage.used),
            }
        )
    except OSError:
        pass
    return entries


def _enabled_cleaner_names(cleaners: list[Any]) -> set[str]:
    names: set[str] = set()
    for step in cleaners:
        if isinstance(step, str):
            names.add(step)
        elif hasattr(step, "model_dump"):
            d = step.model_dump()
            if d.get("enabled", True):
                names.add(str(d.get("name", "")))
                routes = d.get("routes")
                if isinstance(routes, dict):
                    for sub in routes.values():
                        if isinstance(sub, list):
                            names |= _enabled_cleaner_names(sub)
        elif isinstance(step, Mapping) and step.get("enabled", True):
            names.add(str(step.get("name", "")))
            routes = step.get("routes")
            if isinstance(routes, Mapping):
                for sub in routes.values():
                    if isinstance(sub, list):
                        names |= _enabled_cleaner_names(sub)
    return names


def _source_footprint(
    project_dir: Path, cfg: FitConfig, parquet_override: str | None = None
) -> dict[str, Any]:
    from fit.data.importer import fast_parquet_stats
    from fit.data.parquet_stream import _resolve_parquet_files
    from fit.data.pipeline import resolve_sources

    if parquet_override and parquet_override.strip():
        raw_sources = [
            {
                "name": "override",
                "parquet_glob": _strip_quotes(parquet_override),
                "text_column": "text",
            }
        ]
    else:
        raw_sources = [s.model_dump() for s in cfg.data.sources]

    if not raw_sources:
        return {
            "source_status": "none",
            "source_files": 0,
            "source_bytes": 0,
            "source_rows": 0,
            "source_drives": [],
            "source_message": "No .parquet source configured yet.",
        }

    try:
        resolved = resolve_sources(raw_sources, project_dir.resolve())
        all_files: list[Path] = []
        drives: set[str] = set()
        for src in resolved:
            matched, _ = _resolve_parquet_files(src["parquet_glob"])
            for fp in matched:
                all_files.append(fp)
                drives.add(extract_drive_label(fp))
        if not all_files:
            return {
                "source_status": "unavailable",
                "source_files": 0,
                "source_bytes": 0,
                "source_rows": 0,
                "source_drives": sorted(drives),
                "source_message": "No .parquet files found at configured source path(s) (is external drive connected?).",
            }
        total_bytes, total_rows = fast_parquet_stats(all_files)
        return {
            "source_status": "ok",
            "source_files": len(all_files),
            "source_bytes": int(total_bytes),
            "source_rows": int(total_rows),
            "source_drives": sorted(drives),
            "source_message": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "source_status": "unavailable",
            "source_files": 0,
            "source_bytes": 0,
            "source_rows": 0,
            "source_drives": [],
            "source_message": str(exc),
        }


def _detect_gpu_vram_gb(cfg: FitConfig, override_gb: float | None) -> float:
    if override_gb is not None and override_gb > 0:
        return float(override_gb)
    dev = cfg.experiment.device
    if dev.startswith("cuda:"):
        try:
            hw = hardware.probe(dev, live=False)
            total_mb = hw.get("vram_total_mb")
            if total_mb:
                return float(total_mb) / 1024.0
        except (OSError, RuntimeError, ValueError):
            return 16.0
    return 16.0


def _drive_fit_status(required_bytes: int, free_bytes: int | None) -> tuple[bool, bool, str | None]:
    if free_bytes is None:
        return True, False, None
    fits = required_bytes <= free_bytes
    tight = fits and required_bytes > int(free_bytes * 0.70)
    return fits, tight, None


def _estimate_prepare(
    project_dir: Path,
    cfg: FitConfig,
    paths: dict[str, Any],
    params: dict[str, Any],
) -> dict[str, Any]:
    until = str(params.get("until") or "pack")
    prune_clean = bool(params.get("prune_clean_after_pack", False))
    parquet_override = params.get("parquet_glob") or params.get("parquet")
    src = _source_footprint(project_dir, cfg, parquet_override=parquet_override)

    source_bytes = int(src["source_bytes"])
    source_rows = int(src["source_rows"])
    cleaners_set = _enabled_cleaner_names(list(cfg.data.cleaners))
    has_dedup = "minhash_lsh" in cleaners_set
    kept_factor = 0.75 if cleaners_set else 1.0
    est_raw_text = int(source_bytes * 2.8)
    kept_text = int(est_raw_text * kept_factor)

    val_holdout_mb = float(cfg.data.packing.val_holdout_mb)
    sample_gb = float(cfg.data.tokenizer.sample_gb)
    dtype_bytes = 2 if cfg.data.packing.dtype == "uint16" else 4

    artifacts_dir: Path = paths["artifacts_dir"]
    art_drive = drive_info(artifacts_dir)
    scratch_dir: Path = paths["scratch_dir"]
    scratch_drive = drive_info(scratch_dir)

    streaming_val_bytes = int(min(max(val_holdout_mb, 2.0), 50.0) * _BYTES_PER_MB)
    streaming_alt_bytes = streaming_val_bytes + 25 * _BYTES_PER_MB

    if until == "tokenizer_streaming":
        peak_disk = streaming_alt_bytes
        final_disk = streaming_alt_bytes
        scratch_bytes = 0
        ram_bytes = int(min(sample_gb, 2.0) * _BYTES_PER_GB * 0.6) + 512 * _BYTES_PER_MB
        note = (
            "Direct Parquet Streaming: builds only tokenizer.json + tiny val_*.bin shards. "
            "Raw .parquet files remain on source drive (0 B unpacked/packed on PC)."
        )
        breakdown = [
            {"label": "Tokenizer & Tax Audit", "bytes": 15 * _BYTES_PER_MB},
            {"label": "Holdout Val Shards (val_*.bin)", "bytes": streaming_val_bytes},
            {"label": "Train Shards & Cleaned JSONL", "bytes": 0},
        ]
    else:
        minhash_bytes = int(source_rows * 650) if has_dedup else 0
        clean_bytes = int(kept_text * 1.05)
        split_db_bytes = int(kept_text * 1.15)
        pack_bytes = int((kept_text / 2.2) * dtype_bytes * 1.18) if until == "pack" else 0
        tok_bytes = 15 * _BYTES_PER_MB if until in ("tokenizer", "pack") else 0

        if until == "clean":
            peak_same = clean_bytes + split_db_bytes + minhash_bytes
            final_disk = clean_bytes + minhash_bytes
            scratch_bytes = split_db_bytes + minhash_bytes
        elif until == "tokenizer":
            peak_same = clean_bytes + split_db_bytes + minhash_bytes + tok_bytes
            final_disk = clean_bytes + minhash_bytes + tok_bytes
            scratch_bytes = split_db_bytes + minhash_bytes
        else:  # pack
            peak_same = clean_bytes + split_db_bytes + minhash_bytes + tok_bytes + pack_bytes
            final_disk = (
                (pack_bytes + tok_bytes + minhash_bytes)
                if prune_clean
                else (clean_bytes + pack_bytes + tok_bytes + minhash_bytes)
            )
            scratch_bytes = split_db_bytes + minhash_bytes

        # If custom scratch_dir is on a different drive, split peak appropriately
        if paths["scratch_custom"] and scratch_drive["drive"] != art_drive["drive"]:
            peak_disk = max(final_disk, clean_bytes + tok_bytes + pack_bytes)
        else:
            peak_disk = max(final_disk, peak_same)

        ram_bytes = int(min(sample_gb, 2.0) * _BYTES_PER_GB * 0.55 + (512 + 256) * _BYTES_PER_MB)
        note = f"Full Pre-Pack writes artifacts to {art_drive['drive']}. " + (
            "Intermediate train.jsonl will be auto-pruned after packing."
            if (until == "pack" and prune_clean)
            else "Switch to Direct Streaming or relocate Artifacts Folder to save PC disk space."
        )
        breakdown = [
            {
                "label": "Cleaned JSONL (train.jsonl + val.jsonl)",
                "bytes": 0 if (until == "pack" and prune_clean) else clean_bytes,
            },
            {"label": "Temporary Holdout DB (split.db, auto-deleted)", "bytes": split_db_bytes},
            {"label": "MinHash LSH SQLite Index", "bytes": minhash_bytes},
            {"label": "Packed Binary Shards (shard_*.bin)", "bytes": pack_bytes},
        ]

    fits_target, tight_target, _ = _drive_fit_status(peak_disk, art_drive["free_bytes"])
    fits_scratch, _, _ = _drive_fit_status(scratch_bytes, scratch_drive["free_bytes"])
    fits = fits_target and fits_scratch
    warning = src["source_message"]
    if not fits_target and art_drive["free_bytes"] is not None:
        warning = (
            f"Peak disk needed ({peak_disk / _BYTES_PER_GB:.2f} GiB) exceeds free space on "
            f"{art_drive['drive']} ({art_drive['free_bytes'] / _BYTES_PER_GB:.2f} GiB free). "
            "Use Direct Parquet Streaming or move Artifacts Folder to another drive."
        )
    elif tight_target and art_drive["free_bytes"] is not None:
        warning = (
            f"Prepare peak ({peak_disk / _BYTES_PER_GB:.2f} GiB) uses >70% of free space on "
            f"{art_drive['drive']} ({art_drive['free_bytes'] / _BYTES_PER_GB:.2f} GiB free)."
        )
    elif (
        until != "tokenizer_streaming"
        and not fits_scratch
        and scratch_drive["free_bytes"] is not None
    ):
        warning = (
            f"Scratch peak ({scratch_bytes / _BYTES_PER_GB:.2f} GiB) exceeds free space on scratch drive "
            f"{scratch_drive['drive']} ({scratch_drive['free_bytes'] / _BYTES_PER_GB:.2f} GiB free)."
        )

    return {
        "action": "prepare",
        "until": until,
        "target_bucket": "artifacts_dir",
        "target_path": str(artifacts_dir),
        "target_drive": art_drive["drive"],
        "target_free_bytes": art_drive["free_bytes"],
        "target_total_bytes": art_drive["total_bytes"],
        "scratch_path": str(scratch_dir),
        "scratch_drive": scratch_drive["drive"],
        "scratch_free_bytes": scratch_drive["free_bytes"],
        "scratch_peak_bytes": int(scratch_bytes),
        "peak_disk_bytes": int(peak_disk),
        "final_disk_bytes": int(final_disk),
        "streaming_alt_bytes": int(streaming_alt_bytes),
        "ram_bytes": int(ram_bytes),
        "vram_bytes": None,
        "gpu_vram_bytes": None,
        "fits_drive": fits,
        "fits_vram": True,
        "tight_drive": tight_target,
        "warning": warning,
        "note": note,
        "source_footprint": src,
        "breakdown": breakdown,
    }


def _estimate_checkpoint_bytes(cfg: FitConfig) -> tuple[int, int, int, int]:
    params = count_parameters(cfg)
    total_params = int(params["total"])
    matrix_2d = int(params["matrix_2d"])
    other_params = int(params["other_params"])
    bytes_per_elem = 2 if cfg.precision_and_kernels.compute_dtype == "bfloat16" else 4
    weights_bytes = total_params * bytes_per_elem

    opt_2d_plugin = cfg.optimizer.matrix_2d.plugin
    if opt_2d_plugin == "normuon":
        opt_2d = int(matrix_2d * (bytes_per_elem + 0.25))
    elif opt_2d_plugin in ("muon", "lion"):
        opt_2d = matrix_2d * bytes_per_elem
    elif opt_2d_plugin == "adamw_8bit":
        opt_2d = matrix_2d * 2
    else:
        opt_2d = matrix_2d * (12 if bytes_per_elem == 2 else 8)

    opt_other_plugin = cfg.optimizer.other_params.plugin
    if opt_other_plugin == "adamw_8bit":
        opt_other = other_params * (4 if bytes_per_elem == 2 else 2)
    elif opt_other_plugin == "lion":
        opt_other = other_params * bytes_per_elem
    else:
        opt_other = other_params * (12 if bytes_per_elem == 2 else 8)

    opt_bytes = opt_2d + opt_other
    per_ckpt = weights_bytes + opt_bytes + 8 * _BYTES_PER_MB
    return total_params, weights_bytes, opt_bytes, per_ckpt


def _estimate_train(
    project_dir: Path,
    cfg: FitConfig,
    paths: dict[str, Any],
    params: dict[str, Any],
    gpu_vram_gb: float,
) -> dict[str, Any]:
    data_mode = str(params.get("data_mode") or "auto")
    total_params, weights_bytes, opt_bytes, per_ckpt = _estimate_checkpoint_bytes(cfg)
    keep_rolling = int(cfg.telemetry_and_watchdog.keep_rolling_checkpoints)
    rolling_budget = per_ckpt * (keep_rolling + 1) + 32 * _BYTES_PER_MB

    ckpt_dir: Path = paths["checkpoints_dir"]
    ckpt_drive = drive_info(ckpt_dir)
    vram_est = estimate_vram(cfg, gpu_vram_gb=gpu_vram_gb)
    vram_bytes = int(vram_est["total_bytes"])
    gpu_vram_bytes = int(gpu_vram_gb * _BYTES_PER_GB)
    fits_vram = bool(vram_est["fits_physical"])

    src = _source_footprint(project_dir, cfg)
    read_drives = (
        src["source_drives"]
        if src["source_drives"]
        else [drive_info(paths["artifacts_dir"])["drive"]]
    )
    ram_bytes = int(weights_bytes * 1.5 + 1.5 * _BYTES_PER_GB)
    fits_drive, tight_drive, _ = _drive_fit_status(rolling_budget, ckpt_drive["free_bytes"])

    warning = None
    if not fits_drive and ckpt_drive["free_bytes"] is not None:
        warning = (
            f"Rolling checkpoints (~{rolling_budget / _BYTES_PER_GB:.2f} GiB) exceed free space on "
            f"{ckpt_drive['drive']} ({ckpt_drive['free_bytes'] / _BYTES_PER_GB:.2f} GiB). "
            "Relocate Checkpoints Folder or reduce keep_rolling_checkpoints."
        )
    elif not fits_vram:
        warning = (
            f"Estimated peak VRAM ({vram_bytes / _BYTES_PER_GB:.2f} GiB) exceeds {gpu_vram_gb:.1f} GiB GPU. "
            "Lower micro_batch_size or enable full grad_checkpointing."
        )

    return {
        "action": "train",
        "data_mode": data_mode,
        "target_bucket": "checkpoints_dir",
        "target_path": str(ckpt_dir),
        "target_drive": ckpt_drive["drive"],
        "target_free_bytes": ckpt_drive["free_bytes"],
        "target_total_bytes": ckpt_drive["total_bytes"],
        "dataset_read_drives": read_drives,
        "dataset_disk_bytes": 0,
        "per_checkpoint_bytes": int(per_ckpt),
        "peak_disk_bytes": int(rolling_budget),
        "final_disk_bytes": int(per_ckpt * min(keep_rolling, 3)),
        "ram_bytes": int(ram_bytes),
        "vram_bytes": int(vram_bytes),
        "gpu_vram_bytes": int(gpu_vram_bytes),
        "fits_drive": fits_drive,
        "fits_vram": fits_vram,
        "tight_drive": tight_drive,
        "warning": warning,
        "note": (
            f"Training writes only checkpoints & metrics to {ckpt_drive['drive']} "
            f"(~{per_ckpt / _BYTES_PER_MB:.1f} MB/ckpt × {keep_rolling} rolling). "
            f"Training data streams directly from {', '.join(read_drives)} (0 B copied to PC)."
        ),
        "breakdown": [
            {"label": f"Model Parameters ({total_params:,})", "bytes": weights_bytes},
            {"label": "Optimizer State per Checkpoint", "bytes": opt_bytes},
            {
                "label": f"Peak Checkpoints ({keep_rolling} rolling + 1 atomic temp)",
                "bytes": rolling_budget,
            },
            {"label": f"Dataset Disk Written on {ckpt_drive['drive']}", "bytes": 0},
        ],
    }


def _estimate_probe(project_dir: Path, cfg: FitConfig, gpu_vram_gb: float) -> dict[str, Any]:
    probes_dir = (project_dir / "probes").resolve()
    p_drive = drive_info(probes_dir)
    vram_est = estimate_vram(cfg, gpu_vram_gb=gpu_vram_gb)
    vram_bytes = int(vram_est["total_bytes"])
    gpu_vram_bytes = int(gpu_vram_gb * _BYTES_PER_GB)
    return {
        "action": "probe",
        "target_bucket": "project_dir",
        "target_path": str(probes_dir),
        "target_drive": p_drive["drive"],
        "target_free_bytes": p_drive["free_bytes"],
        "target_total_bytes": p_drive["total_bytes"],
        "peak_disk_bytes": _BYTES_PER_MB,
        "final_disk_bytes": _BYTES_PER_MB,
        "ram_bytes": 1024 * _BYTES_PER_MB,
        "vram_bytes": vram_bytes,
        "gpu_vram_bytes": gpu_vram_bytes,
        "fits_drive": True,
        "fits_vram": bool(vram_est["fits_physical"]),
        "tight_drive": False,
        "warning": None,
        "note": "Writes only preflight_probe.json (< 1 MB). Runs synthetic steps on GPU/CPU to measure parity and VRAM.",
        "breakdown": [{"label": "Probe JSON Report", "bytes": _BYTES_PER_MB}],
    }


def _estimate_eval(project_dir: Path, cfg: FitConfig, gpu_vram_gb: float) -> dict[str, Any]:
    db_path = (project_dir / "fit.db").resolve()
    p_drive = drive_info(db_path)
    _, weights_bytes, _, _ = _estimate_checkpoint_bytes(cfg)
    vram_bytes = (
        weights_bytes + 512 * _BYTES_PER_MB if cfg.experiment.device.startswith("cuda:") else None
    )
    gpu_vram_bytes = int(gpu_vram_gb * _BYTES_PER_GB) if vram_bytes is not None else None
    return {
        "action": "eval",
        "target_bucket": "project_dir",
        "target_path": str(db_path),
        "target_drive": p_drive["drive"],
        "target_free_bytes": p_drive["free_bytes"],
        "target_total_bytes": p_drive["total_bytes"],
        "peak_disk_bytes": 2 * _BYTES_PER_MB,
        "final_disk_bytes": 2 * _BYTES_PER_MB,
        "ram_bytes": weights_bytes + 512 * _BYTES_PER_MB,
        "vram_bytes": vram_bytes,
        "gpu_vram_bytes": gpu_vram_bytes,
        "fits_drive": True,
        "fits_vram": True
        if vram_bytes is None or gpu_vram_bytes is None
        else vram_bytes <= gpu_vram_bytes,
        "tight_drive": False,
        "warning": None,
        "note": "Reads your .jsonl benchmark file directly (no copy) and logs accuracy rows into fit.db.",
        "breakdown": [{"label": "Benchmark Scores in fit.db", "bytes": 2 * _BYTES_PER_MB}],
    }


def _estimate_surgery(
    project_dir: Path, cfg: FitConfig, paths: dict[str, Any], params: dict[str, Any]
) -> dict[str, Any]:
    op = str(params.get("op") or "dus")
    custom_out = _strip_quotes(params.get("output_dir"))
    base_dir = (
        _resolve_bucket_path(project_dir, custom_out, paths["checkpoints_dir"] / "surgery")
        if custom_out
        else (paths["checkpoints_dir"] / "surgery").resolve()
    )
    d_info = drive_info(base_dir)

    cfg_dump = cfg.model_dump(mode="python")
    old_params = int(count_parameters(cfg_dump)["total"])
    new_cfg = dict(cfg_dump)
    new_cfg["model"] = dict(cfg_dump["model"])
    new_cfg["data"] = dict(cfg_dump["data"])
    new_cfg["data"]["tokenizer"] = dict(cfg_dump["data"]["tokenizer"])
    if op == "dus" and params.get("target_n_layers"):
        new_cfg["model"]["n_layers"] = int(params["target_n_layers"])
    elif op == "vocab_resize" and params.get("new_vocab_size"):
        new_cfg["data"]["tokenizer"]["vocab_size"] = int(params["new_vocab_size"])
    new_params = int(count_parameters(new_cfg)["total"])

    bytes_per_elem = 2 if cfg.precision_and_kernels.compute_dtype == "bfloat16" else 4
    out_bytes = new_params * bytes_per_elem + 8 * _BYTES_PER_MB
    ram_bytes = int((old_params + new_params) * 4 * 1.3) + 256 * _BYTES_PER_MB
    fits_drive, tight_drive, _ = _drive_fit_status(out_bytes, d_info["free_bytes"])
    warning = None
    if not fits_drive and d_info["free_bytes"] is not None:
        warning = f"Output checkpoint (~{out_bytes / _BYTES_PER_GB:.2f} GiB) exceeds free space on {d_info['drive']}."

    return {
        "action": "surgery",
        "op": op,
        "target_bucket": "checkpoints_dir",
        "target_path": str(base_dir),
        "target_drive": d_info["drive"],
        "target_free_bytes": d_info["free_bytes"],
        "target_total_bytes": d_info["total_bytes"],
        "peak_disk_bytes": int(out_bytes),
        "final_disk_bytes": int(out_bytes),
        "ram_bytes": int(ram_bytes),
        "vram_bytes": None,
        "gpu_vram_bytes": None,
        "fits_drive": fits_drive,
        "fits_vram": True,
        "tight_drive": tight_drive,
        "warning": warning,
        "note": f"Writes new {op.upper()} checkpoint ({new_params:,} params) to {d_info['drive']}.",
        "breakdown": [{"label": f"Output Weights ({new_params:,} params)", "bytes": out_bytes}],
    }


def _estimate_export(
    project_dir: Path, cfg: FitConfig, paths: dict[str, Any], params: dict[str, Any]
) -> dict[str, Any]:
    op = str(params.get("op") or "hf")
    custom_out = _strip_quotes(params.get("output_dir"))
    base_dir = (
        _resolve_bucket_path(project_dir, custom_out, paths["exports_dir"])
        if custom_out
        else paths["exports_dir"]
    )
    d_info = drive_info(base_dir)
    total_params, weights_bytes, _, _ = _estimate_checkpoint_bytes(cfg)

    if op == "model_card":
        peak_disk = 256 * 1024
        final_disk = 256 * 1024
        ram_bytes = 128 * _BYTES_PER_MB
        breakdown = [{"label": "MODEL_CARD.md", "bytes": 256 * 1024}]
    elif op == "gguf":
        quants = list(params.get("quantizations") or ["F16", "Q8_0", "Q4_K_M"])
        quant_bytes = sum(int(total_params * _GGUF_BPP.get(str(q).upper(), 1.0)) for q in quants)
        hf_bytes = weights_bytes + 16 * _BYTES_PER_MB
        peak_disk = hf_bytes + quant_bytes
        final_disk = peak_disk
        ram_bytes = int(total_params * 4 * 1.4) + 512 * _BYTES_PER_MB
        breakdown = [
            {"label": "Intermediate HF Weights", "bytes": hf_bytes},
            {"label": f"GGUF Quantizations ({', '.join(quants)})", "bytes": quant_bytes},
        ]
    else:  # hf
        peak_disk = weights_bytes + 16 * _BYTES_PER_MB
        final_disk = peak_disk
        ram_bytes = int(total_params * 4 * 1.3) + 256 * _BYTES_PER_MB
        breakdown = [{"label": "model.safetensors + config + tokenizer", "bytes": peak_disk}]

    fits_drive, tight_drive, _ = _drive_fit_status(peak_disk, d_info["free_bytes"])
    warning = None
    if not fits_drive and d_info["free_bytes"] is not None:
        warning = (
            f"Export ({peak_disk / _BYTES_PER_GB:.2f} GiB) exceeds free space on {d_info['drive']}."
        )

    return {
        "action": "export",
        "op": op,
        "target_bucket": "exports_dir",
        "target_path": str(base_dir),
        "target_drive": d_info["drive"],
        "target_free_bytes": d_info["free_bytes"],
        "target_total_bytes": d_info["total_bytes"],
        "peak_disk_bytes": int(peak_disk),
        "final_disk_bytes": int(final_disk),
        "ram_bytes": int(ram_bytes),
        "vram_bytes": None,
        "gpu_vram_bytes": None,
        "fits_drive": fits_drive,
        "fits_vram": True,
        "tight_drive": tight_drive,
        "warning": warning,
        "note": f"Writes {op.upper()} export artifacts onto {d_info['drive']}.",
        "breakdown": breakdown,
    }


def _estimate_import(
    project_dir: Path, paths: dict[str, Any], params: dict[str, Any]
) -> dict[str, Any]:
    from fit.data.importer import fast_parquet_stats
    from fit.data.parquet_stream import _resolve_parquet_files

    mode = str(params.get("mode") or "direct")
    source_path = _strip_quotes(params.get("source_path"))
    imp_dir: Path = paths["imported_data_dir"]
    imp_drive = drive_info(imp_dir)

    matched_bytes = 0
    matched_files = 0
    source_drive = "-"
    warn = None
    if source_path:
        try:
            p = Path(source_path).expanduser()
            if not p.is_absolute():
                p = project_dir / p
            files, _ = _resolve_parquet_files(str(p))
            matched_files = len(files)
            matched_bytes, _ = fast_parquet_stats(files) if files else (0, 0)
            source_drive = extract_drive_label(files[0] if files else p)
        except Exception as exc:  # noqa: BLE001
            warn = str(exc)

    if mode == "copy":
        fits_drive, tight_drive, _ = _drive_fit_status(matched_bytes, imp_drive["free_bytes"])
        if not fits_drive and imp_drive["free_bytes"] is not None:
            warn = (
                f"Copy requires {matched_bytes / _BYTES_PER_GB:.2f} GiB on {imp_drive['drive']}, "
                f"but only {imp_drive['free_bytes'] / _BYTES_PER_GB:.2f} GiB is free. Use Direct mode!"
            )
        return {
            "action": "import",
            "mode": "copy",
            "target_bucket": "project_dir",
            "target_path": str(imp_dir),
            "target_drive": imp_drive["drive"],
            "target_free_bytes": imp_drive["free_bytes"],
            "target_total_bytes": imp_drive["total_bytes"],
            "peak_disk_bytes": int(matched_bytes),
            "final_disk_bytes": int(matched_bytes),
            "ram_bytes": 128 * _BYTES_PER_MB,
            "vram_bytes": None,
            "gpu_vram_bytes": None,
            "fits_drive": fits_drive,
            "fits_vram": True,
            "tight_drive": tight_drive,
            "warning": warn,
            "note": f"Copies {matched_files} .parquet file(s) from {source_drive} into {imp_drive['drive']}.",
            "breakdown": [{"label": "Copied Parquet Files", "bytes": int(matched_bytes)}],
        }

    return {
        "action": "import",
        "mode": "direct",
        "target_bucket": "external_source",
        "target_path": source_path or "(source folder)",
        "target_drive": imp_drive["drive"],
        "target_free_bytes": imp_drive["free_bytes"],
        "target_total_bytes": imp_drive["total_bytes"],
        "peak_disk_bytes": 0,
        "final_disk_bytes": 0,
        "ram_bytes": 64 * _BYTES_PER_MB,
        "vram_bytes": None,
        "gpu_vram_bytes": None,
        "fits_drive": True,
        "fits_vram": True,
        "tight_drive": False,
        "warning": warn,
        "note": (
            f"Direct mode reads files in-place on {source_drive} (0 B copied to project directory)."
            if source_drive and source_drive != "-"
            else "Direct mode reads files in-place (0 B copied to project directory)."
        ),
        "breakdown": [{"label": "Path Link in fit.yaml", "bytes": 0}],
    }


def estimate_action_resources(
    project_dir: Path,
    cfg: FitConfig,
    action: str,
    params: dict[str, Any] | None = None,
    *,
    gpu_vram_gb: float | None = None,
) -> dict[str, Any]:
    """Return concrete disk, drive, free-space, VRAM, and RAM estimates for any Studio action."""
    proj = Path(project_dir).resolve()
    paths = resolve_storage_paths(proj, cfg)
    opts = dict(params or {})
    vram_gb = _detect_gpu_vram_gb(cfg, gpu_vram_gb)

    if action == "prepare":
        return _estimate_prepare(proj, cfg, paths, opts)
    if action == "train":
        return _estimate_train(proj, cfg, paths, opts, vram_gb)
    if action == "probe":
        return _estimate_probe(proj, cfg, vram_gb)
    if action == "eval":
        return _estimate_eval(proj, cfg, vram_gb)
    if action == "surgery":
        return _estimate_surgery(proj, cfg, paths, opts)
    if action == "export":
        return _estimate_export(proj, cfg, paths, opts)
    if action == "import":
        return _estimate_import(proj, paths, opts)
    if action == "all":
        return {
            "action": "all",
            "prepare": _estimate_prepare(proj, cfg, paths, opts),
            "prepare_streaming": _estimate_prepare(
                proj, cfg, paths, {**opts, "until": "tokenizer_streaming"}
            ),
            "train": _estimate_train(proj, cfg, paths, opts, vram_gb),
            "probe": _estimate_probe(proj, cfg, vram_gb),
            "eval": _estimate_eval(proj, cfg, vram_gb),
            "surgery": _estimate_surgery(proj, cfg, paths, opts),
            "export": _estimate_export(proj, cfg, paths, opts),
        }
    raise ValueError(f"Unsupported estimation action {action!r}")


__all__ = [
    "dir_size_bytes",
    "drive_info",
    "estimate_action_resources",
    "extract_drive_label",
    "list_mounted_drives",
    "resolve_storage_paths",
]
