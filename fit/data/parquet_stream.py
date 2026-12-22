"""Bounded-memory Parquet streaming reader and corpus statistics inspector."""

from __future__ import annotations

import glob
import hashlib
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import polars as pl

from fit.core.progress import ProgressCallback
from fit.data.records import Document

_STRING_DTYPES = (pl.String, pl.Utf8, pl.Categorical, pl.Enum)
_GLOB_CHARS = frozenset("*?[")


def _extract_source_fields(source: Mapping[str, Any] | Any) -> tuple[str, str, str, str | None]:
    """Normalize a source dict or Pydantic model into (name, parquet_glob, text_column, id_column)."""
    if hasattr(source, "model_dump") and callable(source.model_dump):
        data = source.model_dump()
    elif isinstance(source, Mapping):
        data = source
    else:
        raise TypeError(f"Expected source mapping or Pydantic model, got {type(source).__name__}")

    if "name" not in data or not str(data["name"]).strip():
        raise ValueError("Source entry requires a non-empty 'name'")
    if "parquet_glob" not in data or not str(data["parquet_glob"]).strip():
        raise ValueError(f"Source {data['name']!r} requires a non-empty 'parquet_glob'")

    name = str(data["name"])
    parquet_glob = str(data["parquet_glob"])
    text_column = str(data.get("text_column", "text"))
    raw_id_col = data.get("id_column")
    id_column = str(raw_id_col) if raw_id_col else None
    return name, parquet_glob, text_column, id_column


def _strip_quotes(raw: str) -> str:
    text = raw.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        return text[1:-1].strip()
    return text


def _split_existing_dir_and_glob(path: Path) -> tuple[Path | None, str]:
    """Return the deepest existing directory prefix of `path` and the remaining pattern."""
    parts = path.parts
    for idx in range(len(parts), 0, -1):
        cand = Path(*parts[:idx])
        try:
            is_dir = cand.is_dir()
        except OSError:
            is_dir = False
        if is_dir:
            rest = parts[idx:]
            rel_pattern = str(Path(*rest)) if rest else ""
            return cand.resolve(), rel_pattern
    return None, str(path)


def _glob_anchor(pattern: str) -> Path:
    """Return the static directory prefix before the first glob metacharacter."""
    p = Path(_strip_quotes(pattern))
    try:
        if p.exists():
            return (p.parent if p.is_file() else p).resolve()
    except OSError:
        pass
    existing_dir, _ = _split_existing_dir_and_glob(p)
    if existing_dir is not None:
        return existing_dir
    parts: list[str] = []
    for part in p.parts:
        if any(ch in part for ch in _GLOB_CHARS):
            break
        parts.append(part)
    if not parts:
        return Path.cwd().resolve()
    anchor = Path(*parts)
    if anchor.exists() and anchor.is_file():
        anchor = anchor.parent
    return anchor.resolve()


def _resolve_parquet_files(
    parquet_glob: str,
    *,
    base_dir: str | Path | None = None,
) -> tuple[list[Path], Path]:
    """Resolve a parquet glob pattern deterministically into sorted file paths and an anchor."""
    raw_pattern = Path(_strip_quotes(parquet_glob))
    if base_dir is not None and not raw_pattern.is_absolute():
        effective_path = Path(base_dir) / raw_pattern
    else:
        effective_path = raw_pattern

    if effective_path.is_file():
        resolved_file = effective_path.resolve()
        return [resolved_file], resolved_file.parent
    if effective_path.is_dir():
        resolved_dir = effective_path.resolve()
        unique_sorted = sorted(
            {p.resolve() for p in resolved_dir.rglob("*.parquet") if p.is_file()},
            key=lambda p: p.as_posix(),
        )
        return unique_sorted, resolved_dir

    root_dir, rel_pattern = _split_existing_dir_and_glob(effective_path)
    if root_dir is not None and rel_pattern:
        matched = [
            (root_dir / rel).resolve()
            for rel in glob.glob(rel_pattern, root_dir=root_dir, recursive=True)
            if (root_dir / rel).is_file()
        ]
        unique_sorted = sorted(set(matched), key=lambda p: p.as_posix())
        return unique_sorted, root_dir

    effective_pattern = str(effective_path)
    anchor = _glob_anchor(effective_pattern)
    matched = [
        Path(p).resolve() for p in glob.glob(effective_pattern, recursive=True) if Path(p).is_file()
    ]
    # Deduplicate and sort by normalized POSIX path for cross-OS determinism.
    unique_sorted = sorted(set(matched), key=lambda p: p.as_posix())
    return unique_sorted, anchor


def _stable_file_tag(file_path: Path, anchor: Path) -> str:
    """Build a deterministic, collision-resistant file tag relative to the glob anchor."""
    try:
        rel = file_path.relative_to(anchor).as_posix()
    except ValueError:
        rel = file_path.name
    digest = hashlib.sha256(rel.encode("utf-8")).hexdigest()[:8]
    stem = file_path.stem.replace(":", "_")
    return f"{stem}_{digest}"


def _validate_text_column(
    lf: pl.LazyFrame,
    *,
    source_name: str,
    file_path: Path,
    text_column: str,
    id_column: str | None = None,
) -> dict[str, pl.DataType]:
    schema = dict(lf.collect_schema())
    if text_column not in schema:
        available = ", ".join(sorted(schema.keys()))
        raise KeyError(
            f"Source {source_name!r} file {file_path} is missing text_column {text_column!r}. "
            f"Available columns: [{available}]"
        )
    dtype = schema[text_column]
    if not isinstance(dtype, _STRING_DTYPES) and dtype not in _STRING_DTYPES:
        raise TypeError(
            f"Source {source_name!r} file {file_path} column {text_column!r} has dtype {dtype}, "
            "expected a string/categorical column"
        )
    if id_column is not None and id_column not in schema:
        available = ", ".join(sorted(schema.keys()))
        raise KeyError(
            f"Source {source_name!r} file {file_path} is missing id_column {id_column!r}. "
            f"Available columns: [{available}]"
        )
    return schema


def iter_documents(
    sources: list[dict[str, Any]],
    *,
    batch_size: int = 1024,
    base_dir: str | Path | None = None,
    inventory: Mapping[str, list[Path]] | None = None,
    on_file: Callable[[Path, int, int], None] | None = None,
) -> Iterator[Document]:
    """Stream Documents lazily from one or more Parquet sources with stable unique IDs.

    Each source dict must specify ``name``, ``parquet_glob``, and ``text_column``
    (default ``"text"``), and may optionally specify ``id_column``.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    seen_source_names: set[str] = set()
    resolved_entries: list[tuple[str, str, str | None, list[Path], Path]] = []
    for src in sources:
        source_name, parquet_glob, text_column, id_column = _extract_source_fields(src)
        if source_name in seen_source_names:
            raise ValueError(f"Duplicate source name: {source_name!r}")
        seen_source_names.add(source_name)

        if inventory is None:
            files, anchor = _resolve_parquet_files(parquet_glob, base_dir=base_dir)
        else:
            files = inventory[source_name]
            anchor = _glob_anchor(str(Path(base_dir or ".") / parquet_glob))
        if not files:
            raise FileNotFoundError(
                f"Source {source_name!r} matched 0 parquet files for glob {parquet_glob!r}"
            )
        resolved_entries.append((source_name, text_column, id_column, files, anchor))

    total_files = sum(len(entry[3]) for entry in resolved_entries)
    file_idx = 0
    for source_name, text_column, id_column, files, anchor in resolved_entries:
        for file_path in files:
            file_idx += 1
            if on_file is not None:
                on_file(file_path, file_idx, total_files)
            lf = pl.scan_parquet(file_path, glob=False)
            _validate_text_column(
                lf,
                source_name=source_name,
                file_path=file_path,
                text_column=text_column,
                id_column=id_column,
            )

            select_exprs = [pl.col(text_column).cast(pl.String).alias("__text__")]
            if id_column is not None:
                select_exprs.append(pl.col(id_column).cast(pl.String).alias("__id__"))

            file_tag = _stable_file_tag(file_path, anchor)
            row_idx = 0

            for batch in lf.select(select_exprs).collect_batches(chunk_size=batch_size):
                texts = batch["__text__"].to_list()
                raw_ids = batch["__id__"].to_list() if id_column is not None else None
                for offset, text in enumerate(texts):
                    current_row = row_idx + offset
                    if text is None:
                        continue
                    if raw_ids is not None and raw_ids[offset] is not None and str(raw_ids[offset]):
                        doc_id = f"{source_name}:{file_tag}:{current_row}:{raw_ids[offset]}"
                    else:
                        doc_id = f"{source_name}:{file_tag}:{current_row}"
                    yield Document(id=doc_id, text=text, source=source_name)
                row_idx += len(texts)


def inspect_sources(
    sources: list[dict[str, Any]],
    *,
    base_dir: str | Path | None = None,
    allow_empty: bool = False,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Inspect Parquet sources via lazy Polars scans and return JSON-serializable corpus stats."""
    source_reports: list[dict[str, Any]] = []
    total_files = 0
    total_rows = 0
    total_non_null_rows = 0
    total_null_rows = 0
    total_file_bytes = 0
    total_text_bytes = 0
    total_chars = 0

    resolved_sources: list[tuple[str, str, str, str | None, list[Path]]] = []
    for src in sources:
        source_name, parquet_glob, text_column, id_column = _extract_source_fields(src)
        files, _anchor = _resolve_parquet_files(parquet_glob, base_dir=base_dir)
        if not files and not allow_empty:
            raise FileNotFoundError(
                f"Source {source_name!r} matched 0 parquet files for glob {parquet_glob!r}"
            )
        resolved_sources.append((source_name, parquet_glob, text_column, id_column, files))

    planned_files = sum(len(entry[4]) for entry in resolved_sources)
    planned_disk_bytes = sum(int(f.stat().st_size) for entry in resolved_sources for f in entry[4])
    scanned_bytes = 0
    scanned_idx = 0

    for source_name, parquet_glob, text_column, id_column, files in resolved_sources:
        src_files_info: list[dict[str, Any]] = []
        src_rows = 0
        src_non_null = 0
        src_null = 0
        src_file_bytes = 0
        src_text_bytes = 0
        src_chars = 0
        src_min_chars: int | None = None
        src_max_chars: int | None = None
        src_schema: dict[str, str] = {}

        for file_path in files:
            scanned_idx += 1
            file_size = int(file_path.stat().st_size)
            if progress_cb is not None:
                progress_cb(
                    {
                        "phase": "scan",
                        "phase_label": "Scanning Parquet Files",
                        "current": scanned_bytes,
                        "total": planned_disk_bytes,
                        "unit": "bytes",
                        "message": (
                            f"Scanning {file_path.name} ({scanned_idx}/{planned_files}) "
                            f"— {total_rows:,} rows found"
                        ),
                        "details": {
                            "file_index": scanned_idx,
                            "file_count": planned_files,
                            "current_file": file_path.name,
                            "rows_found": total_rows,
                        },
                        "_force": scanned_idx == 1,
                    }
                )
            lf = pl.scan_parquet(file_path, glob=False)
            schema = _validate_text_column(
                lf,
                source_name=source_name,
                file_path=file_path,
                text_column=text_column,
                id_column=id_column,
            )
            file_schema = {col: str(dtype) for col, dtype in schema.items()}
            if not src_schema:
                src_schema = file_schema

            text_col = pl.col(text_column).cast(pl.String)
            agg = (
                lf.select(
                    pl.len().alias("row_count"),
                    text_col.is_not_null().sum().alias("non_null_rows"),
                    text_col.is_null().sum().alias("null_rows"),
                    text_col.str.len_bytes().cast(pl.UInt64).sum().fill_null(0).alias("text_bytes"),
                    text_col.str.len_chars().cast(pl.UInt64).sum().fill_null(0).alias("text_chars"),
                    text_col.str.len_chars().min().alias("min_chars"),
                    text_col.str.len_chars().max().alias("max_chars"),
                )
                .collect(engine="streaming")
                .row(0, named=True)
            )

            f_rows = int(agg["row_count"] or 0)
            f_non_null = int(agg["non_null_rows"] or 0)
            f_null = int(agg["null_rows"] or 0)
            f_text_bytes = int(agg["text_bytes"] or 0)
            f_chars = int(agg["text_chars"] or 0)
            f_min_chars = int(agg["min_chars"]) if agg["min_chars"] is not None else None
            f_max_chars = int(agg["max_chars"]) if agg["max_chars"] is not None else None

            src_files_info.append(
                {
                    "path": file_path.as_posix(),
                    "size_bytes": file_size,
                    "row_count": f_rows,
                    "non_null_rows": f_non_null,
                    "null_rows": f_null,
                    "text_bytes": f_text_bytes,
                    "text_chars": f_chars,
                    "schema": file_schema,
                }
            )

            src_rows += f_rows
            src_non_null += f_non_null
            src_null += f_null
            src_file_bytes += file_size
            src_text_bytes += f_text_bytes
            src_chars += f_chars
            if f_min_chars is not None:
                src_min_chars = (
                    f_min_chars if src_min_chars is None else min(src_min_chars, f_min_chars)
                )
            if f_max_chars is not None:
                src_max_chars = (
                    f_max_chars if src_max_chars is None else max(src_max_chars, f_max_chars)
                )

            scanned_bytes += file_size
            if progress_cb is not None:
                progress_cb(
                    {
                        "phase": "scan",
                        "phase_label": "Scanning Parquet Files",
                        "current": scanned_bytes,
                        "total": planned_disk_bytes,
                        "unit": "bytes",
                        "message": (
                            f"Scanned {file_path.name} ({scanned_idx}/{planned_files}) "
                            f"— {total_rows + src_rows:,} rows found"
                        ),
                        "details": {
                            "file_index": scanned_idx,
                            "file_count": planned_files,
                            "current_file": file_path.name,
                            "rows_found": total_rows + src_rows,
                        },
                        "_force": scanned_idx == planned_files,
                    }
                )

        source_reports.append(
            {
                "name": source_name,
                "parquet_glob": parquet_glob,
                "text_column": text_column,
                "file_count": len(files),
                "files": src_files_info,
                "schema": src_schema,
                "total_rows": src_rows,
                "non_null_rows": src_non_null,
                "null_rows": src_null,
                "total_file_bytes": src_file_bytes,
                "total_text_bytes": src_text_bytes,
                "total_chars": src_chars,
                "min_chars": src_min_chars,
                "max_chars": src_max_chars,
                "avg_chars_per_doc": round(src_chars / src_non_null, 2) if src_non_null else 0.0,
                "avg_bytes_per_doc": round(src_text_bytes / src_non_null, 2)
                if src_non_null
                else 0.0,
            }
        )

        total_files += len(files)
        total_rows += src_rows
        total_non_null_rows += src_non_null
        total_null_rows += src_null
        total_file_bytes += src_file_bytes
        total_text_bytes += src_text_bytes
        total_chars += src_chars

    return {
        "source_count": len(source_reports),
        "total_files": total_files,
        "total_rows": total_rows,
        "total_non_null_rows": total_non_null_rows,
        "total_null_rows": total_null_rows,
        "total_file_bytes": total_file_bytes,
        "total_text_bytes": total_text_bytes,
        "total_chars": total_chars,
        "sources": source_reports,
    }
