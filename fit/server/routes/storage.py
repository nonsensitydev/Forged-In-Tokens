"""Storage bucket overview, path relocation, per-action resource estimation, and cleanup API."""

from __future__ import annotations

import shutil
from contextlib import closing
from pathlib import Path
from typing import Any, Literal

import yaml
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from fit.config.composer import load_config
from fit.config.schema import FitConfig
from fit.core import lineage
from fit.core.storage_paths import (
    dir_size_bytes,
    drive_info,
    estimate_action_resources,
    list_mounted_drives,
    resolve_storage_paths,
)
from fit.telemetry import storage as telemetry_storage

router = APIRouter(prefix="/api/storage", tags=["storage"])


class UpdateStoragePathsRequest(BaseModel):
    artifacts_dir: str | None = None
    checkpoints_dir: str | None = None
    exports_dir: str | None = None
    scratch_dir: str | None = None


class EstimateStorageRequest(BaseModel):
    action: str
    params: dict[str, Any] = {}


class CleanupStorageRequest(BaseModel):
    target: Literal["clean_train_jsonl", "temp_scratch"]


def _bucket_entry(
    key: str,
    label: str,
    path: Path,
    default_path: Path,
    is_custom: bool,
    *,
    used_bytes: int | None = None,
) -> dict[str, Any]:
    d = drive_info(path)
    return {
        "key": key,
        "label": label,
        "path": str(path),
        "default_path": str(default_path),
        "is_custom": bool(is_custom),
        "used_bytes": int(dir_size_bytes(path) if used_bytes is None else used_bytes),
        "drive": d["drive"],
        "free_bytes": d["free_bytes"],
        "total_bytes": d["total_bytes"],
        "exists": path.exists(),
    }


def _find_reclaimable_clean_files(proj: Path, cfg: FitConfig) -> tuple[bool, list[Path], int]:
    paths = resolve_storage_paths(proj, cfg)
    db_path = proj / "fit.db"
    has_pack = False
    clean_dirs: list[Path] = []
    if db_path.is_file():
        with closing(telemetry_storage.TelemetryStorage(db_path)) as store:
            pid = lineage.register_project(store.conn, proj, cfg.model_dump(mode="python"))
            packs = store.list_artifacts(pid, kind="pack")
            has_pack = len(packs) > 0
            for art in store.list_artifacts(pid, kind="clean"):
                p = Path(art["path"])
                clean_dirs.append(p if p.is_absolute() else (proj / p).resolve())
    clean_root = Path(paths["artifacts_dir"]) / "clean"
    if clean_root.is_dir():
        for child in clean_root.iterdir():
            if child.is_dir() and child.resolve() not in {d.resolve() for d in clean_dirs}:
                clean_dirs.append(child.resolve())

    candidates: list[Path] = []
    total = 0
    if has_pack:
        for d in clean_dirs:
            f = d / "train.jsonl"
            if f.is_file():
                try:
                    total += int(f.stat().st_size)
                    candidates.append(f)
                except OSError:
                    continue
    return has_pack, candidates, total


def build_storage_overview(proj: Path, cfg: FitConfig) -> dict[str, Any]:
    paths = resolve_storage_paths(proj, cfg)
    artifacts_dir = Path(paths["artifacts_dir"])
    checkpoints_dir = Path(paths["checkpoints_dir"])
    exports_dir = Path(paths["exports_dir"])
    scratch_dir = Path(paths["scratch_dir"])
    imported_dir = Path(paths["imported_data_dir"])

    # Compute core project metadata/jobs size (excluding relocated buckets if custom)
    proj_core_bytes = dir_size_bytes(proj / "jobs") + dir_size_bytes(proj / "runs")
    for fname in ("fit.yaml", "fit.db", "fit.db-wal", "fit.db-shm"):
        fp = proj / fname
        if fp.is_file():
            try:
                proj_core_bytes += int(fp.stat().st_size)
            except OSError:
                pass

    has_pack, _clean_files, reclaimable_clean_bytes = _find_reclaimable_clean_files(proj, cfg)

    buckets = {
        "project": _bucket_entry(
            "project",
            "Project Metadata (fit.yaml / fit.db / logs)",
            proj,
            proj,
            False,
            used_bytes=proj_core_bytes,
        ),
        "artifacts": _bucket_entry(
            "artifacts",
            "Data Artifacts (clean / tokenizer / pack)",
            artifacts_dir,
            Path(paths["default_artifacts_dir"]),
            bool(paths["artifacts_custom"]),
        ),
        "scratch": _bucket_entry(
            "scratch",
            "Temporary Scratch (split.db / minhash LSH)",
            scratch_dir,
            Path(paths["default_scratch_dir"]),
            bool(paths["scratch_custom"]),
        ),
        "checkpoints": _bucket_entry(
            "checkpoints",
            "Model Checkpoints & Surgery Weights",
            checkpoints_dir,
            Path(paths["default_checkpoints_dir"]),
            bool(paths["checkpoints_custom"]),
        ),
        "exports": _bucket_entry(
            "exports",
            "Exported Models (HF / GGUF / Card)",
            exports_dir,
            Path(paths["default_exports_dir"]),
            bool(paths["exports_custom"]),
        ),
        "imported_data": _bucket_entry(
            "imported_data",
            "Copied Parquet Files (only used in Copy mode)",
            imported_dir,
            imported_dir,
            False,
        ),
    }

    # Resolve linked dataset sources so storage UI shows where both project & dataset files live.
    from fit.data.parquet_stream import _resolve_parquet_files
    from fit.data.pipeline import resolve_sources

    dataset_sources: list[dict[str, Any]] = []
    if cfg.data.sources:
        resolved_list = resolve_sources([s.model_dump() for s in cfg.data.sources], proj)
        for src_model, src_res in zip(cfg.data.sources, resolved_list, strict=False):
            glob_str = str(src_res.get("parquet_glob") or src_model.parquet_glob)
            try:
                files, anchor = _resolve_parquet_files(glob_str)
            except OSError:
                files, anchor = [], Path(glob_str)
            total_bytes = 0
            for f in files:
                try:
                    total_bytes += int(f.stat().st_size)
                except OSError:
                    continue
            d = drive_info(anchor)
            dataset_sources.append(
                {
                    "name": src_model.name,
                    "parquet_glob": src_model.parquet_glob,
                    "resolved_path": str(anchor),
                    "drive": d["drive"],
                    "file_count": len(files),
                    "total_bytes": int(total_bytes),
                    "text_column": src_model.text_column,
                    "exists": len(files) > 0,
                }
            )

    return {
        "project_dir": str(proj),
        "drives": list_mounted_drives(),
        "buckets": buckets,
        "dataset_sources": dataset_sources,
        "storage_config": cfg.project.storage.model_dump(mode="json"),
        "reclaimable_clean_bytes": int(reclaimable_clean_bytes),
        "has_pack": bool(has_pack),
    }


@router.get("/overview")
def get_storage_overview(request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    cfg = load_config(proj / "fit.yaml")
    return build_storage_overview(proj, cfg)


@router.put("/paths")
def update_storage_paths(req: UpdateStoragePathsRequest, request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    cfg_path = proj / "fit.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raw = {}
    proj_section = raw.setdefault("project", {})
    storage_section = proj_section.setdefault("storage", {})

    for field in ("artifacts_dir", "checkpoints_dir", "exports_dir", "scratch_dir"):
        if field in req.model_fields_set:
            val = getattr(req, field)
            cleaned = val.strip() if isinstance(val, str) else None
            storage_section[field] = cleaned or None

    try:
        cfg = FitConfig.model_validate(raw)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    dumped = cfg.model_dump(mode="json")
    yaml_text = yaml.safe_dump(dumped, allow_unicode=True, sort_keys=False, width=120)
    cfg_path.write_text(yaml_text, encoding="utf-8", newline="\n")

    return {
        "overview": build_storage_overview(proj, cfg),
        "config": dumped,
        "yaml": yaml_text,
    }


@router.post("/estimate")
def estimate_storage_for_action(req: EstimateStorageRequest, request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    cfg = load_config(proj / "fit.yaml")
    try:
        est = estimate_action_resources(proj, cfg, req.action, req.params)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return est


@router.post("/cleanup")
def cleanup_storage(req: CleanupStorageRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    proj = state.require_project()
    cfg = load_config(proj / "fit.yaml")
    paths = resolve_storage_paths(proj, cfg)
    freed = 0
    removed: list[str] = []

    if req.target == "clean_train_jsonl":
        has_pack, candidates, _ = _find_reclaimable_clean_files(proj, cfg)
        if not has_pack:
            raise HTTPException(
                status_code=400,
                detail="Cannot delete intermediate train.jsonl before packed training shards exist.",
            )
        for fp in candidates:
            try:
                sz = int(fp.stat().st_size)
                fp.unlink()
                freed += sz
                removed.append(str(fp))
            except OSError as exc:
                raise HTTPException(
                    status_code=423, detail=f"Could not remove {fp}: {exc}"
                ) from exc
    else:
        active_jobs = [
            j
            for j in state.supervisor.list_jobs(proj)
            if j.get("alive") and j.get("status") in ("running", "pausing", "queued")
        ]
        if active_jobs:
            raise HTTPException(
                status_code=409,
                detail="Wait for active worker jobs to finish before cleaning temporary scratch.",
            )
        for root_cand in (Path(paths["artifacts_dir"]), Path(paths["scratch_dir"])):
            if not root_cand.is_dir():
                continue
            for item in list(root_cand.rglob("*")):
                if item.is_dir() and (
                    item.name.startswith(".stage-") or item.name.startswith(".scratch-")
                ):
                    freed += dir_size_bytes(item)
                    shutil.rmtree(item, ignore_errors=True)
                    if not item.exists():
                        removed.append(str(item))

    return {
        "target": req.target,
        "freed_bytes": int(freed),
        "removed_paths": removed,
        "overview": build_storage_overview(proj, cfg),
    }
