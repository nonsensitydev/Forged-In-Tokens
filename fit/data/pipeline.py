"""Connect the streaming plugins to immutable, independently inspectable preparation stages."""

from __future__ import annotations

import copy
import shutil
from collections.abc import Iterable, Iterator, Sequence
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from fit.core.lineage import Artifact, Lineage, canonical, sha256
from fit.core.progress import ProgressCallback, ProgressTracker, sha256_file_with_progress
from fit.core.registry import load_plugins
from fit.core.storage_paths import resolve_storage_paths
from fit.data.holdout import (
    HOLDOUT_FILTER_FILENAME,
    CompositeHoldoutFilter,
    HoldoutFilter,
    StreamingHoldoutSelector,
    canonical_text_digest,
    merge_holdout_filters,
    partition,
    read_documents,
    resolve_checkpoint_holdout_filter,
    write_holdout_filter,
    write_validation_binding,
)
from fit.data.records import Document


def resolve_sources(sources: list[dict], project: Path) -> list[dict]:
    if not sources:
        raise ValueError("Configure data.sources in fit.yaml or pass --parquet")
    expanded = []
    for source in sources:
        raw_glob = str(source["parquet_glob"]).strip()
        if len(raw_glob) >= 2 and raw_glob[0] == raw_glob[-1] and raw_glob[0] in ("'", '"'):
            raw_glob = raw_glob[1:-1].strip()
        pattern = Path(raw_glob)
        if not pattern.is_absolute():
            pattern = project / pattern
        if pattern.is_dir() or pattern.is_file():
            resolved_str = str(pattern.resolve())
        else:
            resolved_str = str(pattern)
        expanded.append({**source, "parquet_glob": resolved_str})
    return expanded


def _cleaners_with_project_scratch(cleaners: list[Any], scratch_dir: Path) -> list[Any]:
    """Deep-copy cleaners and point unset minhash_lsh SQLite storage_path onto the project drive."""
    counter = 0

    def _walk(steps: list[Any]) -> list[Any]:
        nonlocal counter
        out: list[Any] = []
        for item in steps:
            if isinstance(item, str):
                if item == "minhash_lsh":
                    counter += 1
                    out.append(
                        {
                            "name": "minhash_lsh",
                            "storage_path": str(scratch_dir / f"minhash_lsh_{counter}.sqlite3"),
                        }
                    )
                else:
                    out.append(item)
            elif isinstance(item, dict):
                step = copy.deepcopy(item)
                name = step.get("name")
                if name == "minhash_lsh" and not step.get("storage_path"):
                    counter += 1
                    step["storage_path"] = str(scratch_dir / f"minhash_lsh_{counter}.sqlite3")
                elif name == "lid_router" and isinstance(step.get("routes"), dict):
                    step["routes"] = {
                        lang: _walk(sub_steps) if isinstance(sub_steps, list) else sub_steps
                        for lang, sub_steps in step["routes"].items()
                    }
                out.append(step)
            else:
                out.append(copy.deepcopy(item))
        return out

    return _walk(cleaners)


def strip_stateful_cleaners(cleaners: list[Any]) -> tuple[list[Any], list[str]]:
    """Remove disk-backed stateful cleaners (minhash_lsh) for zero-disk streaming paths."""
    skipped: set[str] = set()

    def _walk(steps: list[Any]) -> list[Any]:
        out: list[Any] = []
        for item in steps:
            if isinstance(item, str):
                if item == "minhash_lsh":
                    skipped.add("minhash_lsh")
                    continue
                out.append(item)
            elif hasattr(item, "model_dump"):
                step = copy.deepcopy(item.model_dump(mode="python"))
                name = step.get("name")
                if name == "minhash_lsh":
                    if step.get("enabled", True):
                        skipped.add("minhash_lsh")
                    continue
                if name == "lid_router" and isinstance(step.get("routes"), dict):
                    step["routes"] = {
                        lang: _walk(sub) if isinstance(sub, list) else sub
                        for lang, sub in step["routes"].items()
                    }
                out.append(step)
            elif isinstance(item, dict):
                step = copy.deepcopy(item)
                name = step.get("name")
                if name == "minhash_lsh":
                    if step.get("enabled", True):
                        skipped.add("minhash_lsh")
                    continue
                if name == "lid_router" and isinstance(step.get("routes"), dict):
                    step["routes"] = {
                        lang: _walk(sub) if isinstance(sub, list) else sub
                        for lang, sub in step["routes"].items()
                    }
                out.append(step)
            else:
                out.append(copy.deepcopy(item))
        return out

    return _walk(cleaners), sorted(skipped)


def _prepare_stage_weights(until: str) -> tuple[int, dict[str, tuple[float, float]]]:
    if until == "tokenizer_streaming":
        return 3, {
            "scan": (0.0, 10.0),
            "tokenizer_sample": (10.0, 42.0),
            "tokenizer_train": (42.0, 75.0),
            "tokenizer_audit": (75.0, 88.0),
            "pack_val": (88.0, 98.0),
            "publish": (98.0, 100.0),
        }
    if until == "clean":
        return 2, {
            "scan": (0.0, 12.0),
            "hash": (12.0, 24.0),
            "clean": (24.0, 80.0),
            "holdout": (80.0, 92.0),
            "verify_inputs": (92.0, 100.0),
        }
    if until == "tokenizer":
        return 3, {
            "scan": (0.0, 8.0),
            "hash": (8.0, 16.0),
            "clean": (16.0, 56.0),
            "holdout": (56.0, 64.0),
            "verify_inputs": (64.0, 68.0),
            "tokenizer_sample": (68.0, 76.0),
            "tokenizer_train": (76.0, 92.0),
            "tokenizer_audit": (92.0, 100.0),
        }
    return 4, {
        "scan": (0.0, 6.0),
        "hash": (6.0, 12.0),
        "clean": (12.0, 42.0),
        "holdout": (42.0, 48.0),
        "verify_inputs": (48.0, 52.0),
        "tokenizer_sample": (52.0, 58.0),
        "tokenizer_train": (58.0, 66.0),
        "tokenizer_audit": (66.0, 70.0),
        "pack_train": (70.0, 94.0),
        "pack_val": (94.0, 98.0),
        "publish": (98.0, 100.0),
    }


def _register_validation_shards(
    db: Any,
    root: Path,
    lineage_obj: Lineage,
    artifact: Artifact,
    packing: dict[str, Any],
) -> None:
    resolved_root = root.resolve()
    dtype_bytes = 2 if packing["dtype"] == "uint16" else 4
    with db:
        for file in sorted(artifact.path.glob("val_*.bin")):
            digest = sha256(file)
            parent = artifact.id
            rel_or_abs = (
                file.relative_to(resolved_root).as_posix()
                if file.is_relative_to(resolved_root)
                else str(file.resolve())
            )
            db.execute(
                """INSERT OR IGNORE INTO artifacts
                   (id,project_id,kind,name,path,sha256,parent_ids_json,stats_json,created_at)
                   VALUES(?,?,?,?,?,?,?,?,CURRENT_TIMESTAMP)""",
                (
                    f"{parent}/{file.stem}",
                    lineage_obj.project,
                    "validation",
                    file.stem,
                    rel_or_abs,
                    digest,
                    canonical([parent]).decode(),
                    canonical({"tokens": file.stat().st_size // dtype_bytes}).decode(),
                ),
            )


def _resolve_parent_holdout_filters(
    root: Path,
    config: dict[str, Any],
    exclude_holdout: Path | Sequence[Path] | None = None,
) -> list[Path]:
    """Collect explicit or parent-checkpoint holdout exclusion filter paths for continued training."""
    candidates: list[Path] = []
    if exclude_holdout is not None:
        raw_items = (
            [exclude_holdout] if isinstance(exclude_holdout, (str, Path)) else list(exclude_holdout)
        )
        for item in raw_items:
            p = Path(item)
            if not p.is_absolute():
                p = (root.resolve() / p).resolve()
            else:
                p = p.resolve()
            if p.is_dir():
                p = (p / HOLDOUT_FILTER_FILENAME).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"Requested holdout exclusion filter not found: {p}")
            candidates.append(p)

    parent_ckpt_raw = (config.get("experiment") or {}).get("parent_checkpoint")
    if parent_ckpt_raw:
        parent_ckpt = Path(str(parent_ckpt_raw))
        if not parent_ckpt.is_absolute():
            parent_ckpt = (root.resolve() / parent_ckpt).resolve()
        else:
            parent_ckpt = parent_ckpt.resolve()
        ckpt_filter_path, _ = resolve_checkpoint_holdout_filter(parent_ckpt, project_dir=root)
        if ckpt_filter_path is not None:
            candidates.append(ckpt_filter_path)

    deduped: list[Path] = []
    seen: set[Path] = set()
    for p in candidates:
        if p not in seen:
            seen.add(p)
            deduped.append(p)
    return deduped


def _tap_raw_documents(
    stream: Iterable[Document],
    raw_state: dict[str, str | None],
) -> Iterator[Document]:
    """Capture the raw document text in O(1) memory as each Document enters PipelineRunner."""
    for doc in stream:
        raw_state["id"] = doc.id
        raw_state["text"] = doc.text
        yield doc


def _filter_excluded_documents(
    stream: Iterable[Document],
    holdout_filter: HoldoutFilter | CompositeHoldoutFilter,
) -> Iterator[Document]:
    """Defense-in-depth filter guaranteeing held-out canonical text never enters tokenizer training."""
    for doc in stream:
        if holdout_filter.is_cleaned_excluded(doc.text):
            continue
        yield doc


def _prepare_tokenizer_streaming(
    root: Path,
    config: dict,
    sources: list[dict[str, Any]],
    *,
    exclude_holdout_paths: Sequence[Path] = (),
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Artifact]:
    """Build tokenizer + leak-free val_*.bin + holdout exclusion filter directly from Parquet."""
    from fit.data.cleaners import PipelineRunner
    from fit.data.importer import fast_parquet_stats
    from fit.data.packer import pack_validation_splits
    from fit.data.parquet_stream import _resolve_parquet_files, iter_documents
    from fit.data.tokenizer_lab import audit_tokenizer, train_tokenizer
    from fit.telemetry import storage

    data = config["data"]
    packing = data["packing"]
    seed = int(config["experiment"]["seed"])
    val_splits = list(packing.get("val_splits") or [])
    _, weights = _prepare_stage_weights("tokenizer_streaming")
    tracker = ProgressTracker(step_total=3, stage_weights=weights, eta_scope="phase")

    def _emit(payload: dict[str, Any]) -> None:
        if progress_cb is not None:
            progress_cb(payload)

    _emit(
        tracker.start_phase(
            "scan",
            "Stage 1: Fast Scanning Parquet Headers",
            step_index=1,
            unit="files",
            message="Reading Parquet footer metadata directly from source drive (no file copy)…",
            indeterminate=True,
        )
    )
    matched_files: list[Path] = []
    source_meta: list[dict[str, Any]] = []
    for src in sources:
        files, _anchor = _resolve_parquet_files(src["parquet_glob"])
        if not files:
            raise FileNotFoundError(
                f"Source {src['name']!r} matched 0 .parquet files at {src['parquet_glob']!r}"
            )
        f_bytes, f_rows = fast_parquet_stats(files)
        matched_files.extend(files)
        source_meta.append(
            {
                "name": src["name"],
                "parquet_glob": src["parquet_glob"],
                "files": len(files),
                "bytes": int(f_bytes),
                "rows": int(f_rows),
            }
        )
    total_rows = sum(m["rows"] for m in source_meta)
    total_bytes = sum(m["bytes"] for m in source_meta)
    _emit(
        tracker.update(
            len(matched_files),
            len(matched_files),
            unit="files",
            indeterminate=False,
            message=f"Indexed {len(matched_files)} .parquet file(s) ({total_rows:,} rows)",
            force=True,
        )
    )

    stateless_cleaners, skipped_cleaners = strip_stateful_cleaners(data.get("cleaners", []))
    val_holdout_mb = float(packing.get("val_holdout_mb", 16.0))
    max_holdout_frac = float(data.get("max_holdout_fraction", 0.10))

    def _on_tok(ev: dict[str, Any]) -> None:
        ph = str(ev["phase"])
        step_map = {
            "tokenizer_sample": (2, "Stage 2: Streaming & Sampling Tokenizer Corpus"),
            "tokenizer_train": (2, "Stage 2: Training Tokenizer Vocabulary"),
            "tokenizer_audit": (3, "Stage 3: Auditing Tokenization Tax"),
            "pack_val": (3, "Stage 3: Packing Validation Shards"),
        }
        sidx, label = step_map.get(ph, (2, "Tokenizer Streaming"))
        if ev.get("indeterminate"):
            _emit(
                tracker.start_phase(
                    ph,
                    label,
                    step_index=sidx,
                    unit="docs",
                    message=str(ev.get("message") or label),
                    indeterminate=True,
                )
            )
            return
        if tracker.phase != ph:
            _emit(
                tracker.start_phase(
                    ph,
                    label,
                    step_index=sidx,
                    total=ev.get("total"),
                    unit="docs",
                    message=str(ev.get("message") or label),
                )
            )
        if ev.get("current") is not None:
            _emit(
                tracker.update(
                    float(ev["current"]),
                    total=ev.get("total"),
                    unit="docs",
                    message=str(ev.get("message") or ""),
                    force=bool(ev.get("_force")),
                )
            )

    results: dict[str, Artifact] = {}

    def build_streaming_tok(folder: Path) -> dict[str, Any]:
        with ExitStack() as stack:
            parent_filters: list[HoldoutFilter] = [
                stack.enter_context(HoldoutFilter(p)) for p in exclude_holdout_paths
            ]
            parent_composite = (
                CompositeHoldoutFilter(parent_filters, owns_filters=False)
                if parent_filters
                else None
            )
            parent_filter_shas = [f.sha256 for f in parent_filters]

            (folder / "sources.json").write_bytes(
                canonical(
                    {
                        "mode": "streaming_parquet",
                        "total_files": len(matched_files),
                        "total_bytes": total_bytes,
                        "total_rows": total_rows,
                        "sources": source_meta,
                        "skipped_stateful_cleaners": skipped_cleaners,
                        "parent_holdout_filter_sha256s": parent_filter_shas,
                    }
                )
            )

            selector = StreamingHoldoutSelector(
                val_splits,
                val_holdout_mb=val_holdout_mb,
                seed=seed,
                max_holdout_fraction=max_holdout_frac,
                max_per_split_mb=20.0,
                extra_exclude_filter=parent_composite,
            )

            runner = stack.enter_context(
                PipelineRunner(stateless_cleaners, config["presets"]["language"])
            )
            raw_state: dict[str, str | None] = {"id": None, "text": None}

            def _iter_train_streaming() -> Iterator[Document]:
                tapped_raw = _tap_raw_documents(iter_documents(sources), raw_state)
                for clean_doc in runner.run(tapped_raw):
                    raw_text = raw_state["text"] if raw_state["id"] == clean_doc.id else None
                    yield from selector.process(clean_doc, raw_text=raw_text)
                yield from selector.finalize()

            tokenizer, tok_stats = train_tokenizer(
                _iter_train_streaming(),
                data["tokenizer"],
                seed=seed,
                progress_cb=_on_tok if progress_cb is not None else None,
                total_docs=total_rows or None,
            )

            val_docs = selector.val_docs
            if val_splits and not val_docs:
                raise ValueError(
                    "Streaming cleaner produced fewer than 2 distinct documents per split; "
                    "cannot hold out leak-free validation samples."
                )

            tok_file = folder / "tokenizer.json"
            tokenizer.save(str(tok_file))
            audit = audit_tokenizer(
                tokenizer,
                val_docs,
                progress_cb=_on_tok if progress_cb is not None else None,
                total_docs=len(val_docs),
            )
            (folder / "tax.json").write_bytes(canonical(audit))
            val_pack_stats = pack_validation_splits(
                tokenizer,
                val_docs,
                folder,
                packing,
                workers=1,
                progress_cb=_on_tok if progress_cb is not None else None,
                val_doc_count=len(val_docs),
            )

            filter_path = folder / HOLDOUT_FILTER_FILENAME
            if parent_filters:
                filter_stats = merge_holdout_filters(
                    filter_path,
                    parent_filters,
                    extra_cleaned=selector.held_cleaned_digests,
                    extra_raw=selector.held_raw_digests,
                )
            else:
                filter_stats = write_holdout_filter(
                    filter_path,
                    selector.held_cleaned_digests,
                    selector.held_raw_digests,
                )

            binding_path, binding_spec = write_validation_binding(
                folder,
                mode="tokenizer_streaming",
                seed=seed,
                language_preset=config["presets"]["language"],
                cleaners=data.get("cleaners", []),
                tokenizer_path=tok_file,
                holdout_filter_path=filter_path,
                val_splits=val_splits,
                val_doc_count=len(val_docs),
                parent_holdout_filter_sha256s=parent_filter_shas,
            )
            return {
                "mode": "tokenizer_streaming",
                "sampling": tok_stats,
                "actual_vocab": tokenizer.get_vocab_size(),
                "requested_vocab": data["tokenizer"]["vocab_size"],
                "val_docs_held": len(val_docs),
                "val_bytes_held": selector.val_bytes,
                "splits": selector.split_stats,
                "val_pack": val_pack_stats,
                "holdout_filter": filter_stats,
                "validation_binding_sha256": sha256(binding_path),
                "cleaner_fingerprint": binding_spec["cleaner_fingerprint"],
                "excluded_by_parent_holdout": selector.excluded_by_parent,
                "skipped_stateful_cleaners": skipped_cleaners,
                "funnel": runner.stats,
            }

    parent_inputs = {str(p): sha256(p) for p in exclude_holdout_paths}
    with closing(storage.connect(root / "fit.db")) as db:
        lineage = Lineage(root, config, db)
        results["tokenizer"] = lineage.publish(
            "tokenizer",
            build_streaming_tok,
            inputs=parent_inputs or None,
        )
        _emit(
            tracker.start_phase(
                "publish",
                "Stage 3: Finalizing Streaming Tokenizer",
                step_index=3,
                total=1,
                unit="steps",
                message="Registering tokenizer and validation shards in fit.db…",
                indeterminate=True,
            )
        )
        _register_validation_shards(db, root, lineage, results["tokenizer"], packing)

    _emit(
        tracker.complete(
            "Streaming tokenizer & leak-free validation split ready (0 B train shards)"
        )
    )
    return results


def prepare(
    root: Path,
    config: dict,
    until: str = "pack",
    workers: int = 1,
    *,
    prune_clean_after_pack: bool = False,
    exclude_holdout: Path | Sequence[Path] | None = None,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Artifact]:
    from fit.data.cleaners import PipelineRunner
    from fit.data.parquet_stream import inspect_sources, iter_documents
    from fit.telemetry import storage

    load_plugins()
    data = config["data"]
    packing = data["packing"]
    seed = config["experiment"]["seed"]
    sources = resolve_sources(data["sources"], root.resolve())
    curriculum = data.get("curriculum", [])
    parent_holdout_paths = _resolve_parent_holdout_filters(root, config, exclude_holdout)

    if until == "tokenizer_streaming":
        return _prepare_tokenizer_streaming(
            root,
            config,
            sources,
            exclude_holdout_paths=parent_holdout_paths,
            progress_cb=progress_cb,
        )

    if until == "pack":
        names = {s["name"] for s in sources}
        for stage in curriculum:
            missing = set(stage["weights"]) - names
            if missing:
                raise ValueError(
                    f"Curriculum references missing sources {sorted(missing)}. "
                    "Set data.curriculum=[] for a single stream."
                )

    storage_paths = resolve_storage_paths(root, config)
    custom_scratch_root: Path | None = (
        Path(storage_paths["scratch_dir"]) if storage_paths["scratch_custom"] else None
    )

    step_total, weights = _prepare_stage_weights(until)
    tracker = ProgressTracker(step_total=step_total, stage_weights=weights, eta_scope="phase")

    def _emit(payload: dict[str, Any]) -> None:
        if progress_cb is not None:
            progress_cb(payload)

    _emit(
        tracker.start_phase(
            "scan",
            "Stage 1: Scanning Parquet Sources",
            step_index=1,
            unit="bytes",
            message="Inspecting configured .parquet sources…",
        )
    )

    def _on_scan(ev: dict[str, Any]) -> None:
        _emit(
            tracker.update(
                float(ev.get("current") or 0.0),
                total=ev.get("total"),
                message=str(ev.get("message") or ""),
                unit="bytes",
                details=ev.get("details"),
                force=bool(ev.get("_force")),
            )
        )

    # Freeze the file set once. New files arriving under a glob cannot slip into cleaning.
    inspection = inspect_sources(sources, progress_cb=_on_scan if progress_cb is not None else None)
    inventory = {
        source["name"]: [Path(f["path"]) for f in source["files"]]
        for source in inspection["sources"]
    }
    raw_paths = [path for files in inventory.values() for path in files]
    total_raw_bytes = sum(path.stat().st_size for path in raw_paths)

    _emit(
        tracker.start_phase(
            "hash",
            "Stage 1: Hashing Raw Sources",
            step_index=1,
            total=total_raw_bytes,
            unit="bytes",
            message=f"Computing SHA-256 across {len(raw_paths)} raw .parquet file(s)…",
        )
    )
    hashed_bytes = 0
    raw_hashes: dict[str, str] = {}
    for idx, path in enumerate(raw_paths, start=1):
        if progress_cb is not None:

            def _on_hash_chunk(n: int, _fname: str = path.name, _idx: int = idx) -> None:
                nonlocal hashed_bytes
                hashed_bytes += n
                _emit(
                    tracker.update(
                        hashed_bytes,
                        total_raw_bytes,
                        unit="bytes",
                        message=f"Hashing {_fname} ({_idx}/{len(raw_paths)})…",
                    )
                )

            raw_hashes[str(path)] = sha256_file_with_progress(path, on_chunk=_on_hash_chunk)
        else:
            raw_hashes[str(path)] = sha256(path)
    results = {}

    def scan(folder: Path) -> dict:
        (folder / "sources.json").write_bytes(
            canonical({"files": raw_hashes, "inspection": inspection})
        )
        return {
            "files": len(raw_hashes),
            "disk_bytes": sum(Path(k).stat().st_size for k in raw_hashes),
        }

    clean_ran = False
    tok_ran = False
    pack_ran = False

    def clean(folder: Path) -> dict:
        nonlocal clean_ran
        clean_ran = True
        total_input_docs = int(
            inspection.get("total_non_null_rows") or inspection.get("total_rows") or 0
        )
        file_state = {"name": "", "idx": 0, "total": len(raw_paths)}

        def _on_file(fp: Path, fidx: int, ftotal: int) -> None:
            file_state["name"] = fp.name
            file_state["idx"] = fidx
            file_state["total"] = ftotal

        _emit(
            tracker.start_phase(
                "clean",
                "Stage 2: Cleaning & Filtering",
                step_index=2,
                total=total_input_docs or None,
                unit="docs",
                message=f"Cleaning documents ({total_input_docs:,} rows)…",
            )
        )

        def _on_clean_doc(seen: int, kept: int, dropped: int) -> None:
            fname = file_state["name"]
            ftxt = f"{fname} ({file_state['idx']}/{file_state['total']}) • " if fname else ""
            tot_txt = f" / {total_input_docs:,}" if total_input_docs else ""
            _emit(
                tracker.update(
                    seen,
                    total=total_input_docs or None,
                    unit="docs",
                    message=(
                        f"Cleaning {ftxt}{seen:,}{tot_txt} docs (kept {kept:,}, dropped {dropped:,})"
                    ),
                    details={"kept": kept, "dropped": dropped, "current_file": fname},
                )
            )

        holdout_writing = False

        def _on_holdout(ev: dict[str, Any]) -> None:
            nonlocal holdout_writing
            if ev["phase"] == "holdout_index":
                _emit(
                    tracker.start_phase(
                        "holdout",
                        "Stage 2: Train/Val Partitioning",
                        step_index=2,
                        unit="docs",
                        message=str(ev["message"]),
                        indeterminate=True,
                    )
                )
            elif ev["phase"] == "holdout_write":
                if not holdout_writing:
                    holdout_writing = True
                    _emit(
                        tracker.start_phase(
                            "holdout",
                            "Stage 2: Writing Train/Val Splits",
                            step_index=2,
                            total=ev["total"],
                            unit="docs",
                            message=str(ev["message"]),
                        )
                    )
                _emit(
                    tracker.update(
                        float(ev["current"]),
                        total=ev["total"],
                        unit="docs",
                        message=str(ev["message"]),
                        force=bool(ev.get("_force")),
                    )
                )

        scratch_parent = custom_scratch_root if custom_scratch_root is not None else folder.parent
        scratch_parent.mkdir(parents=True, exist_ok=True)
        with (
            ExitStack() as stack,
            TemporaryDirectory(
                dir=scratch_parent, prefix=".scratch-", ignore_cleanup_errors=True
            ) as stage_scratch_str,
            closing(
                PipelineRunner(
                    _cleaners_with_project_scratch(data["cleaners"], Path(stage_scratch_str)),
                    config["presets"]["language"],
                )
            ) as pipeline,
        ):
            parent_filters = [stack.enter_context(HoldoutFilter(p)) for p in parent_holdout_paths]
            parent_composite = (
                CompositeHoldoutFilter(parent_filters, owns_filters=False)
                if parent_filters
                else None
            )
            raw_state: dict[str, str | None] = {"id": None, "text": None}
            doc_stream = iter_documents(
                sources,
                inventory=inventory,
                on_file=_on_file if progress_cb is not None else None,
            )
            tapped_stream = _tap_raw_documents(doc_stream, raw_state)
            cleaned_stream = pipeline.run(
                tapped_stream,
                on_doc=_on_clean_doc if progress_cb is not None else None,
            )
            split = partition(
                cleaned_stream,
                folder,
                packing["val_splits"],
                packing["val_holdout_mb"],
                seed,
                data["max_holdout_fraction"],
                temp_dir=Path(stage_scratch_str),
                progress_cb=_on_holdout if progress_cb is not None else None,
                raw_text_provider=lambda doc: (
                    raw_state["text"] if raw_state["id"] == doc.id else None
                ),
                exclude_filter=parent_composite,
            )

            _emit(
                tracker.start_phase(
                    "verify_inputs",
                    "Stage 2: Verifying Raw Inputs",
                    step_index=2,
                    total=total_raw_bytes,
                    unit="bytes",
                    message="Verifying source files remained unchanged during cleaning…",
                )
            )
            verified_bytes = 0
            for idx, (file, digest) in enumerate(raw_hashes.items(), start=1):
                fpath = Path(file)
                if progress_cb is not None:

                    def _on_v_chunk(n: int, _fname: str = fpath.name, _idx: int = idx) -> None:
                        nonlocal verified_bytes
                        verified_bytes += n
                        _emit(
                            tracker.update(
                                verified_bytes,
                                total_raw_bytes,
                                unit="bytes",
                                message=f"Verifying {_fname} ({_idx}/{len(raw_hashes)})…",
                            )
                        )

                    actual = sha256_file_with_progress(fpath, on_chunk=_on_v_chunk)
                else:
                    actual = sha256(fpath)
                if actual != digest:
                    raise ValueError(f"Source changed while cleaning: {file}")
            return {**split, "funnel": pipeline.stats}

    def docs(split: str):
        return read_documents(results["clean"].path / f"{split}.jsonl")

    def tokenize(folder: Path) -> dict:
        nonlocal tok_ran
        tok_ran = True
        from fit.data.tokenizer_lab import audit_tokenizer, train_tokenizer

        train_count = int(results["clean"].stats.get("counts", {}).get("train", 0)) or None
        val_count = int(results["clean"].stats.get("counts", {}).get("val", 0)) or None
        tok_state = {"cur": ""}

        def _on_tok(ev: dict[str, Any]) -> None:
            ph = str(ev["phase"])
            if ph != tok_state["cur"]:
                tok_state["cur"] = ph
                labels = {
                    "tokenizer_sample": "Stage 3: Sampling Tokenizer Corpus",
                    "tokenizer_train": "Stage 3: Training Tokenizer Vocabulary",
                    "tokenizer_audit": "Stage 3: Auditing Tokenization Tax",
                }
                _emit(
                    tracker.start_phase(
                        ph,
                        labels.get(ph, "Stage 3: Tokenizer"),
                        step_index=3,
                        total=ev.get("total"),
                        unit="docs",
                        message=str(ev.get("message") or ""),
                        indeterminate=bool(ev.get("indeterminate", False)),
                    )
                )
            if not ev.get("indeterminate") and ev.get("current") is not None:
                _emit(
                    tracker.update(
                        float(ev["current"]),
                        total=ev.get("total"),
                        unit="docs",
                        message=str(ev.get("message") or ""),
                        force=bool(ev.get("_force")),
                    )
                )

        tok_cb = _on_tok if progress_cb is not None else None
        clean_filter_path = results["clean"].path / HOLDOUT_FILTER_FILENAME
        if clean_filter_path.is_file():
            with HoldoutFilter(clean_filter_path) as clean_hf:
                tokenizer, stats = train_tokenizer(
                    _filter_excluded_documents(docs("train"), clean_hf),
                    data["tokenizer"],
                    seed=seed,
                    progress_cb=tok_cb,
                    total_docs=train_count,
                )
        else:
            tokenizer, stats = train_tokenizer(
                docs("train"),
                data["tokenizer"],
                seed=seed,
                progress_cb=tok_cb,
                total_docs=train_count,
            )
        tokenizer.save(str(folder / "tokenizer.json"))
        audit = audit_tokenizer(
            tokenizer,
            docs("val"),
            progress_cb=tok_cb,
            total_docs=val_count,
        )
        (folder / "tax.json").write_bytes(canonical(audit))
        return {
            "sampling": stats,
            "actual_vocab": tokenizer.get_vocab_size(),
            "requested_vocab": data["tokenizer"]["vocab_size"],
        }

    def pack(folder: Path) -> dict:
        nonlocal pack_ran
        pack_ran = True
        from tokenizers import Tokenizer

        from fit.data.packer import pack_dataset

        train_count = int(results["clean"].stats.get("counts", {}).get("train", 0)) or None
        val_count = int(results["clean"].stats.get("counts", {}).get("val", 0)) or None
        pack_state = {"cur": ""}

        def _on_pack(ev: dict[str, Any]) -> None:
            ph = str(ev["phase"])
            if ph != pack_state["cur"]:
                pack_state["cur"] = ph
                labels = {
                    "pack_train": "Stage 4: Packing Train Shards",
                    "pack_val": "Stage 4: Packing Validation Shards",
                }
                _emit(
                    tracker.start_phase(
                        ph,
                        labels.get(ph, "Stage 4: Packing Shards"),
                        step_index=4,
                        total=ev.get("total"),
                        unit="docs",
                        message=str(ev.get("message") or ""),
                    )
                )
            _emit(
                tracker.update(
                    float(ev.get("current") or 0.0),
                    total=ev.get("total"),
                    unit="docs",
                    message=str(ev.get("message") or ""),
                    details=ev.get("details"),
                    force=bool(ev.get("_force")),
                )
            )

        tok_file = results["tokenizer"].path / "tokenizer.json"
        tokenizer = Tokenizer.from_file(str(tok_file))
        if custom_scratch_root is not None:
            custom_scratch_root.mkdir(parents=True, exist_ok=True)
        clean_filter_path = results["clean"].path / HOLDOUT_FILTER_FILENAME
        if clean_filter_path.is_file():
            with HoldoutFilter(clean_filter_path) as clean_hf:
                pack_stats = pack_dataset(
                    tokenizer,
                    _filter_excluded_documents(docs("train"), clean_hf),
                    docs("val"),
                    folder,
                    packing,
                    curriculum,
                    workers=workers,
                    temp_dir=custom_scratch_root
                    if custom_scratch_root is not None
                    else folder.parent,
                    progress_cb=_on_pack if progress_cb is not None else None,
                    train_doc_count=train_count,
                    val_doc_count=val_count,
                )
        else:
            pack_stats = pack_dataset(
                tokenizer,
                docs("train"),
                docs("val"),
                folder,
                packing,
                curriculum,
                workers=workers,
                temp_dir=custom_scratch_root if custom_scratch_root is not None else folder.parent,
                progress_cb=_on_pack if progress_cb is not None else None,
                train_doc_count=train_count,
                val_doc_count=val_count,
            )
        pack_filter_path = folder / HOLDOUT_FILTER_FILENAME
        if clean_filter_path.is_file():
            shutil.copyfile(clean_filter_path, pack_filter_path)
            with HoldoutFilter(pack_filter_path) as hf:
                filter_stats = {
                    "file": pack_filter_path.name,
                    "cleaned_digests": hf.cleaned_count,
                    "raw_digests": hf.raw_count,
                    "total_digests": hf.total_count,
                    "bytes": int(pack_filter_path.stat().st_size),
                    "sha256": hf.sha256,
                }
        else:
            val_digests = [canonical_text_digest(d.text) for d in docs("val")]
            filter_stats = write_holdout_filter(pack_filter_path, val_digests)

        parent_filter_shas = [sha256(p) for p in parent_holdout_paths]
        binding_path, binding_spec = write_validation_binding(
            folder,
            mode="pack",
            seed=seed,
            language_preset=config["presets"]["language"],
            cleaners=data["cleaners"],
            tokenizer_path=tok_file,
            holdout_filter_path=pack_filter_path,
            val_splits=packing["val_splits"],
            val_doc_count=int(val_count or 0),
            tokenizer_artifact_id=results["tokenizer"].id,
            clean_artifact_id=results["clean"].id,
            parent_holdout_filter_sha256s=parent_filter_shas,
        )
        return {
            **pack_stats,
            "holdout_filter": filter_stats,
            "validation_binding_sha256": sha256(binding_path),
            "cleaner_fingerprint": binding_spec["cleaner_fingerprint"],
        }

    clean_inputs = {**raw_hashes, **{str(p): sha256(p) for p in parent_holdout_paths}}
    with closing(storage.connect(root / "fit.db")) as db:
        lineage = Lineage(root, config, db)
        results["raw"] = lineage.publish("raw", scan, inputs=raw_hashes)
        results["clean"] = lineage.publish(
            "clean", clean, parents=[results["raw"]], inputs=clean_inputs
        )
        if not clean_ran:
            _emit(
                tracker.start_phase(
                    "verify_inputs",
                    "Stage 2: Cached Clean Artifact",
                    step_index=2,
                    total=1,
                    unit="steps",
                    message="Reusing verified clean corpus from SHA-256 cache.",
                )
            )
            _emit(
                tracker.update(
                    1, 1, unit="steps", message="Clean stage verified from cache.", force=True
                )
            )
        if until == "clean":
            _emit(tracker.complete("Data cleaning and train/val split complete"))
            return results
        results["tokenizer"] = lineage.publish("tokenizer", tokenize, parents=[results["clean"]])
        if not tok_ran:
            _emit(
                tracker.start_phase(
                    "tokenizer_audit",
                    "Stage 3: Cached Tokenizer Artifact",
                    step_index=3,
                    total=1,
                    unit="steps",
                    message="Reusing verified tokenizer from SHA-256 cache.",
                )
            )
            _emit(
                tracker.update(
                    1,
                    1,
                    unit="steps",
                    message="Tokenizer stage verified from cache.",
                    force=True,
                )
            )
        if until == "tokenizer":
            _emit(tracker.complete("Tokenizer training and audit complete"))
            return results
        results["pack"] = lineage.publish(
            "pack", pack, parents=[results["clean"], results["tokenizer"]]
        )
        if not pack_ran:
            _emit(
                tracker.start_phase(
                    "pack_val",
                    "Stage 4: Cached Packed Shards",
                    step_index=4,
                    total=1,
                    unit="steps",
                    message="Reusing verified packed shards from SHA-256 cache.",
                )
            )
            _emit(
                tracker.update(
                    1,
                    1,
                    unit="steps",
                    message="Packed shards verified from cache.",
                    force=True,
                )
            )
        _emit(
            tracker.start_phase(
                "publish",
                f"Stage {step_total}: Finalizing Artifacts",
                step_index=step_total,
                total=1,
                unit="steps",
                message="Registering validation shards and verifying manifests…",
                indeterminate=True,
            )
        )
        _register_validation_shards(db, root, lineage, results["pack"], packing)
    if prune_clean_after_pack and until == "pack":
        clean_train_file = results["clean"].path / "train.jsonl"
        if clean_train_file.is_file():
            try:
                clean_train_file.unlink()
            except OSError:
                pass
    _emit(tracker.complete("Data preparation complete"))
    return results
