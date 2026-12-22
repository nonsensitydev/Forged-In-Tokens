"""Data & Parquet Lab API: inspect, probe columns, upload multi-part Parquets, cleaning diffs, and prepare."""

from __future__ import annotations

import difflib
import json
import re
import shutil
from contextlib import closing
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel

from fit.config.composer import load_config
from fit.core import lineage
from fit.data.cleaners import PipelineRunner
from fit.data.importer import (
    DiskSpaceError,
    discover_nested_datasets,
    execute_bulk_dataset_import,
    execute_local_import,
    fast_parquet_stats,
    prepare_local_import,
    recommend_text_column,
    register_source_in_fit_yaml,
    resolve_and_validate_columns,
    strip_outer_quotes,
    suggest_source_name,
)
from fit.data.parquet_stream import (
    _resolve_parquet_files,
    inspect_sources,
    iter_documents,
)
from fit.data.pipeline import resolve_sources
from fit.optim.schedules import CurriculumSchedule
from fit.telemetry import storage

router = APIRouter(prefix="/api/data", tags=["data"])

_UPLOAD_CHUNK_BYTES = 1024 * 1024


class InspectDataRequest(BaseModel):
    parquet_glob: str | None = None
    text_column: str | None = None
    id_column: str | None = None
    async_job: bool = False


class ProbeColumnsRequest(BaseModel):
    parquet_glob: str


class PreviewCleanRequest(BaseModel):
    parquet_glob: str | None = None
    text_column: str | None = None
    id_column: str | None = None
    limit: int = 25


class PrepareDataRequest(BaseModel):
    parquet: str | None = None
    until: str = "pack"
    workers: int = 1
    prune_clean_after_pack: bool = False


class ImportLocalDataRequest(BaseModel):
    source_path: str
    source_name: str = ""
    text_column: str = ""
    id_column: str = ""
    mode: Literal["direct", "copy"] = "direct"
    replace_sources: bool = False
    async_job: bool = False


class ScanDatasetFolderRequest(BaseModel):
    root_path: str


class BulkDatasetItem(BaseModel):
    source_path: str
    source_name: str = ""
    text_column: str = ""
    id_column: str = ""


class BulkImportDatasetsRequest(BaseModel):
    datasets: list[BulkDatasetItem]
    mode: Literal["direct", "copy"] = "direct"
    replace_sources: bool = False


def _unicode_codepoint_ops(raw_text: str, cleaned_text: str | None) -> list[dict[str, Any]]:
    if cleaned_text is None:
        return [{"op": "drop", "raw": raw_text[:200], "cleaned": ""}]
    if raw_text == cleaned_text:
        return []
    ops: list[dict[str, Any]] = []
    sm = difflib.SequenceMatcher(a=raw_text, b=cleaned_text)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        r_seg = raw_text[i1:i2]
        c_seg = cleaned_text[j1:j2]
        ops.append(
            {
                "op": tag,
                "raw": r_seg,
                "cleaned": c_seg,
                "raw_codepoints": [f"U+{ord(ch):04X}" for ch in r_seg[:16]],
                "cleaned_codepoints": [f"U+{ord(ch):04X}" for ch in c_seg[:16]],
            }
        )
    return ops[:24]


def _sanitize_relative_parquet_path(raw_rel: str, fallback_name: str) -> Path:
    normalized = (raw_rel or fallback_name or "part.parquet").replace("\\", "/").strip()
    raw_parts = [p.strip() for p in normalized.split("/") if p.strip() not in ("", ".")]
    safe_parts: list[str] = []
    for part in raw_parts:
        if part == ".." or ":" in part:
            raise HTTPException(
                status_code=400,
                detail=f"Unsafe path segment {part!r} in uploaded file path",
            )
        cleaned = re.sub(r'[<>:"|?*\x00-\x1f]', "_", part).strip()
        if cleaned:
            safe_parts.append(cleaned)
    if not safe_parts:
        safe_parts = ["part.parquet"]
    if not safe_parts[-1].lower().endswith(".parquet"):
        raise HTTPException(
            status_code=400,
            detail=f"Only .parquet files are accepted (got {raw_rel or fallback_name!r})",
        )
    return Path(*safe_parts)


@router.post("/inspect")
def inspect_data(req: InspectDataRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    proj = state.require_project()
    cfg = load_config(proj / "fit.yaml")
    if req.parquet_glob:
        src_entry: dict[str, Any] = {
            "name": "custom_glob",
            "parquet_glob": req.parquet_glob,
            "text_column": req.text_column or "text",
        }
        if req.id_column:
            src_entry["id_column"] = req.id_column
        sources = resolve_sources([src_entry], proj)
    else:
        sources = resolve_sources([s.model_dump() for s in cfg.data.sources], proj)

    if req.async_job:
        params: dict[str, Any] = {}
        if req.parquet_glob:
            params["parquet_glob"] = req.parquet_glob
        if req.text_column:
            params["text_column"] = req.text_column
        if req.id_column:
            params["id_column"] = req.id_column
        job = state.supervisor.launch_job(proj, "inspect", params)
        return {"async": True, "job": job}
    return inspect_sources(sources)


@router.post("/probe-columns")
def probe_columns(req: ProbeColumnsRequest, request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    cleaned_glob = strip_outer_quotes(req.parquet_glob)
    if not cleaned_glob:
        raise HTTPException(status_code=400, detail="parquet_glob must be non-empty")

    resolved = resolve_sources(
        [{"name": "probe", "parquet_glob": cleaned_glob, "text_column": "text"}],
        proj,
    )
    resolved_glob = resolved[0]["parquet_glob"]
    files, anchor = _resolve_parquet_files(resolved_glob)
    if not files:
        raise HTTPException(
            status_code=404,
            detail=f"Matched 0 .parquet files for path/glob {cleaned_glob!r}",
        )
    try:
        columns, string_columns, _chosen_col, _id_col = resolve_and_validate_columns(files, "", "")
        total_file_bytes, total_rows = fast_parquet_stats(files)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to read Parquet schema from {cleaned_glob!r}: {exc}",
        ) from exc

    return {
        "parquet_glob": resolved_glob,
        "file_count": len(files),
        "total_file_bytes": total_file_bytes,
        "total_rows": total_rows,
        "suggested_name": suggest_source_name(cleaned_glob, files, anchor, "local_corpus"),
        "files": [f.as_posix() for f in files[:25]],
        "columns": columns,
        "string_columns": string_columns,
        "recommended_text_column": recommend_text_column(string_columns),
    }


@router.post("/import-local")
def import_local_parquets(req: ImportLocalDataRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    proj = state.require_project()
    if req.mode == "copy" and req.async_job:
        try:
            plan = prepare_local_import(
                proj,
                source_path=req.source_path,
                source_name=req.source_name,
                text_column=req.text_column,
                id_column=req.id_column,
                mode="copy",
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, DiskSpaceError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        job = state.supervisor.launch_job(
            proj,
            "copy_data",
            {
                "source_path": req.source_path,
                "source_name": req.source_name,
                "text_column": req.text_column,
                "id_column": req.id_column,
                "replace_sources": req.replace_sources,
            },
        )
        return {
            "async": True,
            "mode": "copy",
            "job": job,
            "files_matched": len(plan["files"]),
            "total_file_bytes": plan["total_file_bytes"],
            "total_rows": plan["total_rows"],
        }

    try:
        return execute_local_import(
            proj,
            source_path=req.source_path,
            source_name=req.source_name,
            text_column=req.text_column,
            id_column=req.id_column,
            mode=req.mode,
            replace_sources=req.replace_sources,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, DiskSpaceError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/upload-parquets")
async def upload_parquets(
    request: Request,
    files: Annotated[list[UploadFile], File(...)],
    source_name: Annotated[str, Form()] = "imported_corpus",
    text_column: Annotated[str, Form()] = "",
    id_column: Annotated[str, Form()] = "",
    replace_sources: Annotated[bool, Form()] = False,
    relative_paths_json: Annotated[str, Form()] = "[]",
) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    if not files:
        raise HTTPException(status_code=400, detail="Select or drop at least one .parquet file")

    raw_len = request.headers.get("content-length")
    if raw_len and raw_len.isdigit():
        try:
            free_bytes = int(shutil.disk_usage(proj).free)
            if int(raw_len) >= free_bytes:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Upload payload (~{int(raw_len) / 1024**3:.2f} GiB) exceeds free space on project drive "
                        f"({free_bytes / 1024**3:.2f} GiB). Link the folder directly with Zero-Copy mode instead."
                    ),
                )
        except OSError:
            pass

    try:
        parsed_paths = json.loads(relative_paths_json) if relative_paths_json.strip() else []
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid relative_paths_json: {exc}") from exc
    if not isinstance(parsed_paths, list):
        raise HTTPException(status_code=400, detail="relative_paths_json must be a JSON list")

    safe_source = re.sub(r"[^a-zA-Z0-9_-]+", "_", source_name.strip()).strip("_-")
    if not safe_source:
        safe_source = "imported_corpus"

    target_dir = (proj / "data" / "imported" / safe_source).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    created_files: list[Path] = []
    used_destinations: set[Path] = set()
    saved_rel_paths: list[str] = []

    try:
        for idx, upload in enumerate(files):
            raw_rel = (
                str(parsed_paths[idx])
                if idx < len(parsed_paths) and parsed_paths[idx]
                else (upload.filename or f"part_{idx:04d}.parquet")
            )
            rel_path = _sanitize_relative_parquet_path(
                raw_rel, upload.filename or f"part_{idx:04d}.parquet"
            )
            dest = (target_dir / rel_path).resolve()
            if not dest.is_relative_to(target_dir):
                raise HTTPException(status_code=400, detail="Upload destination escaped project")

            if dest in used_destinations:
                stem = dest.stem
                suffix = dest.suffix
                counter = 1
                while dest in used_destinations:
                    dest = dest.with_name(f"{stem}_{counter}{suffix}")
                    counter += 1
            used_destinations.add(dest)

            dest.parent.mkdir(parents=True, exist_ok=True)
            bytes_written = 0
            with dest.open("wb") as out:
                while True:
                    chunk = await upload.read(_UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    out.write(chunk)
                    bytes_written += len(chunk)
            await upload.close()

            if bytes_written == 0:
                raise HTTPException(
                    status_code=400,
                    detail=f"Uploaded file {rel_path.as_posix()!r} is empty (0 bytes)",
                )
            created_files.append(dest)
            saved_rel_paths.append(dest.relative_to(target_dir).as_posix())

        try:
            columns, string_columns, chosen_text_col, req_id_col = resolve_and_validate_columns(
                created_files, text_column, id_column
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        new_source: dict[str, Any] = {
            "name": safe_source,
            "parquet_glob": f"data/imported/{safe_source}/**/*.parquet",
            "text_column": chosen_text_col,
        }
        if req_id_col:
            new_source["id_column"] = req_id_col

        try:
            curriculum_cleared = register_source_in_fit_yaml(
                proj, new_source, replace_sources=replace_sources
            )
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception:
        for path in created_files:
            if path.is_file():
                path.unlink(missing_ok=True)
        raise

    inspection = inspect_sources(resolve_sources([new_source], proj))
    return {
        "source": new_source,
        "files_uploaded": len(created_files),
        "uploaded_files": saved_rel_paths,
        "columns": columns,
        "string_columns": string_columns,
        "curriculum_cleared": curriculum_cleared,
        "inspection": inspection,
    }


@router.post("/preview-clean")
def preview_clean(req: PreviewCleanRequest, request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    cfg = load_config(proj / "fit.yaml")
    if req.parquet_glob:
        src_entry: dict[str, Any] = {
            "name": "preview",
            "parquet_glob": req.parquet_glob,
            "text_column": req.text_column or "text",
        }
        if req.id_column:
            src_entry["id_column"] = req.id_column
        sources = resolve_sources([src_entry], proj)
    else:
        sources = resolve_sources([s.model_dump() for s in cfg.data.sources], proj)

    limit = max(1, min(100, int(req.limit)))
    raw_docs = []
    for doc in iter_documents(sources):
        raw_docs.append(doc)
        if len(raw_docs) >= limit:
            break

    cleaners_dicts = [c.model_dump(mode="python") for c in cfg.data.cleaners]
    with closing(
        PipelineRunner(cleaners_dicts, cfg.presets.language, sample_diffs_limit=limit)
    ) as runner:
        _kept = list(runner.run(raw_docs))
        stats = runner.stats

    enriched_diffs = []
    for diff in stats.get("sample_diffs", []):
        ops = _unicode_codepoint_ops(diff["raw_preview"], diff.get("cleaned_preview"))
        enriched_diffs.append({**diff, "codepoint_ops": ops})

    curriculum = CurriculumSchedule(cfg.data.curriculum).timeline()
    return {
        "funnel": stats,
        "sample_diffs": enriched_diffs,
        "curriculum_timeline": curriculum,
    }


@router.post("/prepare")
def launch_prepare(req: PrepareDataRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    proj = state.require_project()
    if req.until not in ("clean", "tokenizer", "pack", "tokenizer_streaming"):
        raise HTTPException(status_code=400, detail=f"Invalid until={req.until!r}")
    params: dict[str, Any] = {
        "until": req.until,
        "workers": max(1, int(req.workers)),
        "prune_clean_after_pack": bool(req.prune_clean_after_pack),
    }
    if req.parquet:
        params["parquet"] = req.parquet
    return state.supervisor.launch_job(proj, "prepare", params)


@router.get("/clean-stats")
def get_clean_stats(request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    cfg = load_config(proj / "fit.yaml")
    curriculum = CurriculumSchedule(cfg.data.curriculum).timeline()
    db_path = proj / "fit.db"
    if not db_path.is_file():
        return {"available": False, "curriculum_timeline": curriculum}
    with closing(storage.connect(db_path)) as db:
        pid = lineage.register_project(db, proj, cfg.model_dump(mode="python"))
        arts = [
            dict(r)
            for r in db.execute(
                "SELECT * FROM artifacts WHERE project_id = ? AND kind = 'clean' ORDER BY rowid DESC LIMIT 1",
                (pid,),
            ).fetchall()
        ]
    if not arts:
        return {"available": False, "curriculum_timeline": curriculum}
    art = arts[0]
    stats = json.loads(art["stats_json"])
    return {
        "available": True,
        "artifact_id": art["id"],
        "path": art["path"],
        "stats": stats,
        "curriculum_timeline": curriculum,
    }


@router.post("/scan-dataset-folder")
def scan_dataset_folder(req: ScanDatasetFolderRequest, request: Request) -> dict[str, Any]:
    request.app.state.fit.require_project()
    try:
        return discover_nested_datasets(req.root_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/import-dataset-folder")
def import_dataset_folder(req: BulkImportDatasetsRequest, request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    try:
        return execute_bulk_dataset_import(
            proj,
            datasets=[d.model_dump() for d in req.datasets],
            mode=req.mode,
            replace_sources=req.replace_sources,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, DiskSpaceError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
