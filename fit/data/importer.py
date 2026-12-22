"""Shared Parquet column inspection, source registration, and zero-copy/copy import logic."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Any, Literal

import polars as pl
import yaml
from pydantic import ValidationError

from fit.config.schema import FitConfig
from fit.core.progress import ProgressCallback, ProgressTracker
from fit.data.parquet_stream import _STRING_DTYPES, _resolve_parquet_files
from fit.data.pipeline import resolve_sources

_TEXT_COL_PRIORITY = ("text", "content", "document", "body", "sentence")
_COPY_CHUNK_BYTES = 1024 * 1024


class DiskSpaceError(ValueError):
    """Raised when destination drive lacks space for an opt-in dataset copy."""


def strip_outer_quotes(raw: str | None) -> str:
    text = (raw or "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        text = text[1:-1].strip()
    if os.name == "nt" and len(text) == 2 and text[1] == ":" and text[0].isalpha():
        text = f"{text}\\"
    return text


def suggest_source_name(source_path: str, files: list[Path], anchor: Path, default: str) -> str:
    cleaned = strip_outer_quotes(source_path)
    cand_name = ""
    if len(files) == 1 and cleaned and Path(cleaned).expanduser().is_file():
        cand_name = files[0].stem
    elif anchor.name:
        cand_name = anchor.name
    elif len(files) == 1:
        cand_name = files[0].stem
    safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", cand_name).strip("_-")
    return safe or default


def fast_parquet_stats(files: list[Path]) -> tuple[int, int]:
    total_file_bytes = sum(int(f.stat().st_size) for f in files)
    total_rows = 0
    for f in files:
        cnt = pl.scan_parquet(f, glob=False).select(pl.len()).collect().item()
        total_rows += int(cnt or 0)
    return total_file_bytes, total_rows


def _is_string_dtype(dtype: pl.DataType) -> bool:
    return isinstance(dtype, _STRING_DTYPES) or dtype in _STRING_DTYPES


def inspect_parquet_columns(files: list[Path]) -> tuple[list[dict[str, Any]], list[str]]:
    col_map: dict[str, tuple[str, bool]] = {}
    for file_path in files:
        schema = dict(pl.scan_parquet(file_path, glob=False).collect_schema())
        for name, dtype in schema.items():
            if name not in col_map:
                col_map[name] = (str(dtype), _is_string_dtype(dtype))
    columns = [
        {"name": name, "dtype": dtype_str, "is_string": is_str}
        for name, (dtype_str, is_str) in col_map.items()
    ]
    string_columns = [c["name"] for c in columns if c["is_string"]]
    return columns, string_columns


def recommend_text_column(string_columns: list[str]) -> str | None:
    if not string_columns:
        return None
    lower_lookup = {c.lower(): c for c in string_columns}
    for cand in _TEXT_COL_PRIORITY:
        if cand in lower_lookup:
            return lower_lookup[cand]
    return string_columns[0]


def resolve_and_validate_columns(
    files: list[Path],
    text_column: str,
    id_column: str,
) -> tuple[list[dict[str, Any]], list[str], str, str | None]:
    columns, string_columns = inspect_parquet_columns(files[:32])
    col_names = [c["name"] for c in columns]
    req_text_col = text_column.strip()
    if req_text_col:
        if req_text_col not in string_columns:
            raise ValueError(
                f"Requested text_column {req_text_col!r} was not found as a string column. "
                f"Available string columns: {string_columns}; all columns: {col_names}"
            )
        chosen_text_col = req_text_col
    else:
        chosen_text_col = recommend_text_column(string_columns)
        if chosen_text_col is None:
            raise ValueError(
                f"No string/text column found in Parquet files. Detected columns: {columns}"
            )

    req_id_col = id_column.strip()
    if req_id_col and req_id_col not in col_names:
        raise ValueError(
            f"Requested id_column {req_id_col!r} not found. Available columns: {col_names}"
        )
    return columns, string_columns, chosen_text_col, req_id_col or None


def register_source_in_fit_yaml(
    proj: Path,
    new_source: dict[str, Any],
    *,
    replace_sources: bool,
) -> bool:
    cfg_path = proj / "fit.yaml"
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw_cfg, dict):
        raise TypeError("Existing fit.yaml is not a mapping")

    safe_source = new_source["name"]
    data_sec = raw_cfg.setdefault("data", {})
    if replace_sources:
        data_sec["sources"] = [new_source]
    else:
        existing = list(data_sec.get("sources") or [])
        updated_sources: list[dict[str, Any]] = []
        replaced = False
        for src in existing:
            if isinstance(src, dict) and src.get("name") == safe_source:
                updated_sources.append(new_source)
                replaced = True
            else:
                updated_sources.append(src)
        if not replaced:
            updated_sources.append(new_source)
        data_sec["sources"] = updated_sources

    source_names = {s["name"] for s in data_sec["sources"] if isinstance(s, dict)}
    curriculum_cleared = False
    curriculum = list(data_sec.get("curriculum") or [])
    for stage in curriculum:
        weights = stage.get("weights", {}) if isinstance(stage, dict) else {}
        if not set(weights).issubset(source_names):
            data_sec["curriculum"] = []
            curriculum_cleared = True
            break

    try:
        validated_cfg = FitConfig.model_validate(raw_cfg)
    except ValidationError as exc:
        raise ValueError(f"Invalid config update: {exc}") from exc

    cfg_path.write_text(
        yaml.safe_dump(
            validated_cfg.model_dump(mode="json"),
            allow_unicode=True,
            sort_keys=False,
            width=120,
        ),
        encoding="utf-8",
        newline="\n",
    )
    return curriculum_cleared


def prepare_local_import(
    proj: Path,
    *,
    source_path: str,
    source_name: str = "",
    text_column: str = "",
    id_column: str = "",
    mode: Literal["direct", "copy"] = "direct",
) -> dict[str, Any]:
    cleaned_path = strip_outer_quotes(source_path)
    if not cleaned_path:
        raise ValueError("source_path must be non-empty")

    expanded_input = (
        str(Path(cleaned_path).expanduser()) if cleaned_path.startswith("~") else cleaned_path
    )
    resolved = resolve_sources(
        [{"name": "import_probe", "parquet_glob": expanded_input, "text_column": "text"}],
        proj,
    )
    resolved_glob = resolved[0]["parquet_glob"]
    files, anchor = _resolve_parquet_files(resolved_glob)
    if not files:
        raise FileNotFoundError(f"Matched 0 .parquet files for path/glob {cleaned_path!r}")

    columns, string_columns, chosen_text_col, req_id_col = resolve_and_validate_columns(
        files, text_column, id_column
    )
    total_file_bytes, total_rows = fast_parquet_stats(files)

    raw_name = source_name.strip()
    if raw_name:
        safe_source = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_name).strip("_-") or "local_corpus"
    else:
        safe_source = suggest_source_name(cleaned_path, files, anchor, "local_corpus")

    if mode == "copy":
        try:
            free_bytes = int(shutil.disk_usage(proj).free)
        except OSError:
            free_bytes = 0
        if free_bytes and total_file_bytes >= free_bytes:
            raise DiskSpaceError(
                f"Not enough free space on project drive ({free_bytes / 1024**3:.2f} GiB free) "
                f"to copy {total_file_bytes / 1024**3:.2f} GiB. Use Direct (No Copy) mode instead."
            )

    return {
        "expanded_input": expanded_input,
        "files": files,
        "anchor": anchor,
        "columns": columns,
        "string_columns": string_columns,
        "chosen_text_col": chosen_text_col,
        "req_id_col": req_id_col,
        "total_file_bytes": total_file_bytes,
        "total_rows": total_rows,
        "safe_source": safe_source,
    }


def execute_local_import(
    proj: Path,
    *,
    source_path: str,
    source_name: str = "",
    text_column: str = "",
    id_column: str = "",
    mode: Literal["direct", "copy"] = "direct",
    replace_sources: bool = False,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    plan = prepare_local_import(
        proj,
        source_path=source_path,
        source_name=source_name,
        text_column=text_column,
        id_column=id_column,
        mode=mode,
    )
    expanded_input: str = plan["expanded_input"]
    files: list[Path] = plan["files"]
    anchor: Path = plan["anchor"]
    columns: list[dict[str, Any]] = plan["columns"]
    string_columns: list[str] = plan["string_columns"]
    chosen_text_col: str = plan["chosen_text_col"]
    req_id_col: str | None = plan["req_id_col"]
    total_file_bytes: int = plan["total_file_bytes"]
    total_rows: int = plan["total_rows"]
    safe_source: str = plan["safe_source"]

    files_copied = 0
    bytes_copied = 0

    if mode == "direct":
        cand = Path(expanded_input)
        if cand.is_absolute():
            stored_glob = str(cand.resolve()) if cand.exists() else str(cand)
        else:
            stored_glob = expanded_input

        new_source: dict[str, Any] = {
            "name": safe_source,
            "parquet_glob": stored_glob,
            "text_column": chosen_text_col,
        }
        if req_id_col:
            new_source["id_column"] = req_id_col
        curriculum_cleared = register_source_in_fit_yaml(
            proj, new_source, replace_sources=replace_sources
        )
    else:
        tracker = ProgressTracker(step_total=1, eta_scope="job")
        if progress_cb is not None:
            progress_cb(
                tracker.start_phase(
                    "copy_data",
                    "Copying Parquet Files",
                    total=total_file_bytes,
                    unit="bytes",
                    message=f"Copying {len(files)} .parquet file(s) into project…",
                )
            )

        target_dir = (proj / "data" / "imported" / safe_source).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        created_files: list[Path] = []
        used_destinations: set[Path] = set()
        try:
            for file_idx, src_file in enumerate(files, start=1):
                try:
                    rel_path = src_file.relative_to(anchor)
                except ValueError:
                    rel_path = Path(src_file.name)
                dest = (target_dir / rel_path).resolve()
                if not dest.is_relative_to(target_dir):
                    dest = (target_dir / src_file.name).resolve()
                if dest in used_destinations:
                    stem = dest.stem
                    suffix = dest.suffix
                    counter = 1
                    while dest in used_destinations:
                        dest = dest.with_name(f"{stem}_{counter}{suffix}")
                        counter += 1
                used_destinations.add(dest)
                dest.parent.mkdir(parents=True, exist_ok=True)

                with src_file.open("rb") as inp, dest.open("wb") as out:
                    while True:
                        chunk = inp.read(_COPY_CHUNK_BYTES)
                        if not chunk:
                            break
                        out.write(chunk)
                        bytes_copied += len(chunk)
                        if progress_cb is not None:
                            progress_cb(
                                tracker.update(
                                    bytes_copied,
                                    total_file_bytes,
                                    unit="bytes",
                                    message=(f"Copying {src_file.name} ({file_idx}/{len(files)})…"),
                                    details={
                                        "file_index": file_idx,
                                        "file_count": len(files),
                                        "current_file": src_file.name,
                                    },
                                )
                            )
                created_files.append(dest)
                files_copied += 1

            new_source = {
                "name": safe_source,
                "parquet_glob": f"data/imported/{safe_source}/**/*.parquet",
                "text_column": chosen_text_col,
            }
            if req_id_col:
                new_source["id_column"] = req_id_col
            curriculum_cleared = register_source_in_fit_yaml(
                proj, new_source, replace_sources=replace_sources
            )
            if progress_cb is not None:
                progress_cb(
                    tracker.complete(
                        f"Copied {files_copied} .parquet file(s) into project as '{safe_source}'"
                    )
                )
        except Exception:
            for path in created_files:
                if path.is_file():
                    path.unlink(missing_ok=True)
            raise

    return {
        "mode": mode,
        "source": new_source,
        "files_matched": len(files),
        "files_copied": files_copied,
        "bytes_copied": bytes_copied,
        "total_file_bytes": total_file_bytes,
        "total_rows": total_rows,
        "columns": columns,
        "string_columns": string_columns,
        "curriculum_cleared": curriculum_cleared,
    }


def discover_nested_datasets(root_path: str) -> dict[str, Any]:
    """Scan a parent folder recursively and group discovered .parquet files into dataset folders."""
    cleaned = strip_outer_quotes(root_path)
    if not cleaned:
        raise ValueError("root_path must be non-empty")
    root = Path(cleaned).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Folder not found: {cleaned}")
    if not root.is_dir():
        raise ValueError(f"Path is not a directory: {cleaned}")

    parquet_files = sorted(
        {p.resolve() for p in root.rglob("*.parquet") if p.is_file()},
        key=lambda p: p.as_posix(),
    )
    if not parquet_files:
        return {"root_path": str(root), "datasets": [], "total_files": 0, "total_bytes": 0}

    grouped: dict[Path, list[Path]] = {}
    for file_path in parquet_files:
        rel_parts = file_path.relative_to(root).parts
        if len(rel_parts) == 1:
            key_dir = root
        elif len(rel_parts) == 2:
            key_dir = root / rel_parts[0]
        else:
            # Group nested splits (e.g. group/dataset/train/*.parquet) under dataset folder
            key_dir = file_path.parent
            if key_dir.name.lower() in ("train", "data", "parquet", "shards") and key_dir.parent != root:
                key_dir = key_dir.parent
        grouped.setdefault(key_dir, []).append(file_path)

    datasets: list[dict[str, Any]] = []
    used_names: dict[str, int] = {}
    total_bytes_all = 0
    for folder in sorted(grouped, key=lambda p: p.as_posix()):
        files = grouped[folder]
        rel_dir = "." if folder == root else folder.relative_to(root).as_posix()
        raw_slug = root.name if folder == root else folder.name
        base_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_slug).strip("_-") or "dataset"
        count = used_names.get(base_slug.lower(), 0)
        used_names[base_slug.lower()] = count + 1
        suggested_name = base_slug if count == 0 else f"{base_slug}_{count + 1}"

        try:
            columns, string_columns = inspect_parquet_columns(files[:8])
        except Exception:  # noqa: BLE001
            columns, string_columns = [], []
        try:
            total_bytes, total_rows = fast_parquet_stats(files)
        except Exception:  # noqa: BLE001
            total_bytes = sum(int(f.stat().st_size) for f in files)
            total_rows = 0
        total_bytes_all += total_bytes

        datasets.append(
            {
                "relative_dir": rel_dir,
                "abs_path": str(folder),
                "suggested_name": suggested_name,
                "file_count": len(files),
                "total_file_bytes": total_bytes,
                "total_rows": total_rows,
                "columns": columns,
                "string_columns": string_columns,
                "recommended_text_column": recommend_text_column(string_columns),
            }
        )

    return {
        "root_path": str(root),
        "datasets": datasets,
        "total_files": len(parquet_files),
        "total_bytes": total_bytes_all,
    }


def execute_bulk_dataset_import(
    proj: Path,
    *,
    datasets: list[dict[str, Any]],
    mode: Literal["direct", "copy"] = "direct",
    replace_sources: bool = False,
) -> dict[str, Any]:
    """Import multiple dataset folders at once into fit.yaml (zero-copy default or copy)."""
    if not datasets:
        raise ValueError("Select at least one dataset folder to import")

    if mode == "copy":
        total_bytes_needed = 0
        for item in datasets:
            cand = Path(strip_outer_quotes(str(item.get("source_path") or ""))).expanduser()
            if cand.is_dir():
                total_bytes_needed += sum(
                    int(f.stat().st_size) for f in cand.rglob("*.parquet") if f.is_file()
                )
        try:
            free_bytes = int(shutil.disk_usage(proj).free)
        except OSError:
            free_bytes = 0
        if free_bytes and total_bytes_needed >= free_bytes:
            raise DiskSpaceError(
                f"Not enough free space ({free_bytes / 1024**3:.2f} GiB free) to copy "
                f"{total_bytes_needed / 1024**3:.2f} GiB. Use Direct (Zero-Copy) mode instead."
            )

    results: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    total_files = 0
    total_bytes = 0
    total_rows = 0

    for idx, item in enumerate(datasets):
        raw_path = str(item.get("source_path") or "").strip()
        if not raw_path:
            continue
        raw_name = str(item.get("source_name") or "").strip()
        safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_name).strip("_-") if raw_name else ""
        if safe:
            dedup = safe
            suffix = 2
            while dedup.lower() in seen_names:
                dedup = f"{safe}_{suffix}"
                suffix += 1
            safe = dedup
        res = execute_local_import(
            proj,
            source_path=raw_path,
            source_name=safe,
            text_column=str(item.get("text_column") or ""),
            id_column=str(item.get("id_column") or ""),
            mode=mode,
            replace_sources=replace_sources if idx == 0 else False,
        )
        seen_names.add(res["source"]["name"].lower())
        results.append(res)
        total_files += int(res["files_matched"])
        total_bytes += int(res["total_file_bytes"])
        total_rows += int(res["total_rows"])

    return {
        "mode": mode,
        "imported_count": len(results),
        "total_files": total_files,
        "total_bytes": total_bytes,
        "total_rows": total_rows,
        "results": results,
    }


__all__ = [
    "DiskSpaceError",
    "discover_nested_datasets",
    "execute_bulk_dataset_import",
    "execute_local_import",
    "fast_parquet_stats",
    "inspect_parquet_columns",
    "prepare_local_import",
    "recommend_text_column",
    "register_source_in_fit_yaml",
    "resolve_and_validate_columns",
    "strip_outer_quotes",
    "suggest_source_name",
]
