"""On-the-fly streaming Parquet dataloader with durable leak-free holdout exclusion."""

from __future__ import annotations

import hashlib
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from tokenizers import Tokenizer

from fit.core.lineage import canonical
from fit.data.cleaners import PipelineRunner
from fit.data.holdout import (
    CompositeHoldoutFilter,
    HoldoutFilter,
    cleaner_pipeline_fingerprint,
    verify_validation_binding,
)
from fit.data.parquet_stream import _extract_source_fields, _resolve_parquet_files, _stable_file_tag
from fit.data.pipeline import strip_stateful_cleaners
from fit.data.records import Document


class StreamingParquetLoader:
    """Deterministic resumable sequential dataloader streaming straight from `.parquet` files."""

    def __init__(
        self,
        sources: list[dict[str, Any]],
        *,
        tokenizer: Tokenizer,
        cleaners: list[Any],
        language_preset: str,
        seq_len: int,
        doc_boundary_mask: bool = True,
        bos_id: int = 0,
        eos_id: int = 1,
        pad_id: int = 2,
        seed: int = 1337,
        batch_rows: int = 256,
        dedup_window: int = 50_000,
        holdout_filter: HoldoutFilter | CompositeHoldoutFilter | Path | None = None,
        val_dir: Path | None = None,
        tokenizer_path: Path | None = None,
        validation_binding_sha256: str | None = None,
        holdout_filter_sha256: str | None = None,
    ) -> None:
        if not sources:
            raise ValueError("StreamingParquetLoader requires at least one configured data source")

        self.seq_len = int(seq_len)
        self.doc_boundary_mask = bool(doc_boundary_mask)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.pad_id = int(pad_id)
        self.seed = int(seed)
        self.batch_rows = max(16, int(batch_rows))
        self.dedup_window = max(0, int(dedup_window))

        self.tokenizer = Tokenizer.from_str(tokenizer.to_str())
        self.tokenizer.encode_special_tokens = True

        self._stateless_cleaners, self.skipped_cleaners = strip_stateful_cleaners(cleaners)
        self.cleaner_fingerprint = cleaner_pipeline_fingerprint(cleaners, language_preset)
        self._pipeline = PipelineRunner(self._stateless_cleaners, language_preset)

        self._holdout_filter: HoldoutFilter | CompositeHoldoutFilter | None = None
        self._owns_holdout_filter = False
        self.validation_binding_sha256 = validation_binding_sha256
        self.holdout_filter_sha256 = holdout_filter_sha256

        try:
            if holdout_filter is not None:
                if isinstance(holdout_filter, (str, Path)):
                    self._holdout_filter = HoldoutFilter(Path(holdout_filter))
                    self._owns_holdout_filter = True
                    if self.holdout_filter_sha256 is None:
                        self.holdout_filter_sha256 = self._holdout_filter.sha256
                else:
                    self._holdout_filter = holdout_filter
                    self._owns_holdout_filter = False
                    if self.holdout_filter_sha256 is None and isinstance(
                        holdout_filter, HoldoutFilter
                    ):
                        self.holdout_filter_sha256 = holdout_filter.sha256
            elif val_dir is not None:
                val_path = Path(val_dir).resolve()
                if tokenizer_path is not None:
                    binding = verify_validation_binding(
                        val_path,
                        tokenizer_path=Path(tokenizer_path),
                        cleaners=cleaners,
                        language_preset=language_preset,
                        require_binding=True,
                        require_cleaner_match=True,
                        data_mode="streaming_parquet",
                    )
                    assert binding is not None
                    self._holdout_filter = HoldoutFilter(binding.filter_path)
                    self._owns_holdout_filter = True
                    self.validation_binding_sha256 = binding.binding_sha256
                    self.holdout_filter_sha256 = binding.filter_sha256
                else:
                    cand_tok = val_path / "tokenizer.json"
                    if not cand_tok.is_file():
                        raise ValueError(
                            f"StreamingParquetLoader(val_dir={val_path}) requires tokenizer_path "
                            "to verify validation/tokenizer/exclusion binding."
                        )
                    binding = verify_validation_binding(
                        val_path,
                        tokenizer_path=cand_tok,
                        cleaners=cleaners,
                        language_preset=language_preset,
                        require_binding=True,
                        require_cleaner_match=True,
                        data_mode="streaming_parquet",
                    )
                    assert binding is not None
                    self._holdout_filter = HoldoutFilter(binding.filter_path)
                    self._owns_holdout_filter = True
                    self.validation_binding_sha256 = binding.binding_sha256
                    self.holdout_filter_sha256 = binding.filter_sha256

            self._file_entries: list[tuple[str, str, str | None, Path, str]] = []
            seen_names: set[str] = set()
            for src in sources:
                name, pq_glob, text_col, id_col = _extract_source_fields(src)
                if name in seen_names:
                    raise ValueError(f"Duplicate source name: {name!r}")
                seen_names.add(name)
                files, anchor = _resolve_parquet_files(pq_glob)
                if not files:
                    raise FileNotFoundError(
                        f"Source {name!r} matched 0 .parquet files at {pq_glob!r}"
                    )
                for fp in files:
                    self._file_entries.append(
                        (name, text_col, id_col, fp, _stable_file_tag(fp, anchor))
                    )
        except Exception:
            self.close()
            raise

        self.sources_fingerprint = hashlib.sha256(
            canonical(
                [
                    {
                        "source": name,
                        "file_tag": file_tag,
                        "name": fp.name,
                        "bytes": int(fp.stat().st_size),
                    }
                    for name, _tc, _ic, fp, file_tag in self._file_entries
                ]
            )
        ).hexdigest()

        self.epoch = 0
        self.file_idx = 0
        self.row_offset = 0
        self.seq_idx = 0
        self.holdout_excluded_raw = 0
        self.holdout_excluded_cleaned = 0
        self.holdout_excluded_total = 0

        self._seen_deque: deque[bytes] = deque()
        self._seen_set: set[bytes] = set()

        self._ready_seqs: deque[tuple[np.ndarray, np.ndarray, dict[str, Any]]] = deque()
        self._cur_tokens: list[int] = []
        self._cur_doc_ids: list[int] = []
        self._cur_doc_counter = 0
        self._cur_docs_meta: list[dict[str, Any]] = []
        self._cur_file_name = self._file_entries[0][3].name

    def close(self) -> None:
        self._pipeline.close()
        if self._owns_holdout_filter and self._holdout_filter is not None:
            self._holdout_filter.close()
            self._holdout_filter = None

    def state_dict(self) -> dict[str, Any]:
        return {
            "mode": "streaming_parquet",
            "epoch": int(self.epoch),
            "file_idx": int(self.file_idx),
            "row_offset": int(self.row_offset),
            "seq_idx": int(self.seq_idx),
            "cleaner_fingerprint": self.cleaner_fingerprint,
            "sources_fingerprint": self.sources_fingerprint,
            "validation_binding_sha256": self.validation_binding_sha256,
            "holdout_filter_sha256": self.holdout_filter_sha256,
            "holdout_excluded_total": int(self.holdout_excluded_total),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        state_filter_sha = state.get("holdout_filter_sha256")
        if (
            self.holdout_filter_sha256 is not None
            and state_filter_sha is not None
            and str(state_filter_sha) != str(self.holdout_filter_sha256)
        ):
            raise ValueError(
                "Cannot resume StreamingParquetLoader: checkpoint holdout_filter_sha256 "
                f"({str(state_filter_sha)[:12]}) does not match active holdout filter "
                f"({str(self.holdout_filter_sha256)[:12]}). Resume with the original bound "
                "validation/exclusion artifact or start a fresh run."
            )
        state_cleaner_fp = state.get("cleaner_fingerprint")
        if state_cleaner_fp is not None and str(state_cleaner_fp) != str(self.cleaner_fingerprint):
            raise ValueError(
                "Cannot resume StreamingParquetLoader: checkpoint cleaner pipeline fingerprint "
                f"({str(state_cleaner_fp)[:12]}) does not match current cleaners "
                f"({self.cleaner_fingerprint[:12]}). Restore matching cleaners or rebuild "
                "validation artifacts and start a fresh run."
            )
        self.epoch = int(state.get("epoch", 0))
        self.file_idx = int(state.get("file_idx", 0)) % len(self._file_entries)
        self.row_offset = max(0, int(state.get("row_offset", 0)))
        self.seq_idx = max(0, int(state.get("seq_idx", 0)))
        self.holdout_excluded_total = max(0, int(state.get("holdout_excluded_total", 0)))
        self._ready_seqs.clear()
        self._cur_tokens.clear()
        self._cur_doc_ids.clear()
        self._cur_doc_counter = 0
        self._cur_docs_meta.clear()
        self._seen_deque.clear()
        self._seen_set.clear()

    def _is_recent_duplicate(self, text: str) -> bool:
        if self.dedup_window <= 0:
            return False
        digest = hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()
        if digest in self._seen_set:
            return True
        if len(self._seen_deque) >= self.dedup_window:
            evicted = self._seen_deque.popleft()
            self._seen_set.discard(evicted)
        self._seen_deque.append(digest)
        self._seen_set.add(digest)
        return False

    def _flush_partial_seq(self) -> None:
        if not self._cur_tokens:
            return
        n = len(self._cur_tokens)
        row = np.full(self.seq_len, self.pad_id, dtype=np.int64)
        drow = np.full(self.seq_len, -1, dtype=np.int64)
        row[:n] = self._cur_tokens
        drow[:n] = self._cur_doc_ids
        meta = {
            "shard": self._cur_file_name,
            "seq_idx": self.seq_idx,
            "epoch": self.epoch,
            "docs": list(self._cur_docs_meta),
        }
        self._ready_seqs.append((row, drow, meta))
        self.seq_idx += 1
        self._cur_tokens.clear()
        self._cur_doc_ids.clear()
        self._cur_doc_counter = 0
        self._cur_docs_meta.clear()

    def _append_segment(self, seg_tokens: list[int], doc: Document, chunk_idx: int) -> None:
        if not seg_tokens:
            return
        if self._cur_tokens and len(self._cur_tokens) + len(seg_tokens) > self.seq_len:
            self._flush_partial_seq()

        start_pos = len(self._cur_tokens)
        seg_len = min(len(seg_tokens), self.seq_len)
        doc_num = self._cur_doc_counter
        self._cur_doc_counter += 1
        self._cur_tokens.extend(seg_tokens[:seg_len])
        self._cur_doc_ids.extend([doc_num] * seg_len)
        self._cur_docs_meta.append(
            {
                "doc_id": doc.id,
                "source": doc.source,
                "lang": doc.lang,
                "chunk": chunk_idx,
                "start": start_pos,
                "length": seg_len,
            }
        )
        if len(self._cur_tokens) >= self.seq_len:
            self._flush_partial_seq()

    def _process_document(self, doc: Document) -> int:
        enc = self.tokenizer.encode(doc.text, add_special_tokens=False)
        ids = [int(t) for t in enc.ids]
        if not ids:
            return 0
        payload_cap = max(1, self.seq_len - 2)
        added = 0
        for chunk_idx, start in enumerate(range(0, len(ids), payload_cap)):
            seg = [self.bos_id, *ids[start : start + payload_cap], self.eos_id]
            self._append_segment(seg, doc, chunk_idx)
            added += 1
        return added

    def _read_next_batch(self) -> int:
        """Read next row slice from the active Parquet file; return packed sequences emitted."""
        src_name, text_col, id_col, file_path, file_tag = self._file_entries[self.file_idx]
        self._cur_file_name = file_path.name
        lf = pl.scan_parquet(file_path, glob=False)
        select_exprs = [pl.col(text_col).cast(pl.String).alias("__text__")]
        if id_col is not None:
            select_exprs.append(pl.col(id_col).cast(pl.String).alias("__id__"))

        df = lf.select(select_exprs).slice(self.row_offset, self.batch_rows).collect()
        n_rows = df.height
        if n_rows == 0:
            self.file_idx += 1
            self.row_offset = 0
            if self.file_idx >= len(self._file_entries):
                self._flush_partial_seq()
                self.file_idx = 0
                self.epoch += 1
                self._seen_deque.clear()
                self._seen_set.clear()
            return 0

        texts = df["__text__"].to_list()
        raw_ids = df["__id__"].to_list() if id_col is not None else None
        docs: list[Document] = []
        hf = self._holdout_filter
        for idx, text in enumerate(texts):
            if text is None:
                continue
            if hf is not None and hf.is_raw_excluded(text):
                self.holdout_excluded_raw += 1
                self.holdout_excluded_total += 1
                continue
            row_num = self.row_offset + idx
            if raw_ids is not None and raw_ids[idx] is not None and str(raw_ids[idx]):
                doc_id = f"{src_name}:{file_tag}:{row_num}:{raw_ids[idx]}"
            else:
                doc_id = f"{src_name}:{file_tag}:{row_num}"
            docs.append(Document(id=doc_id, text=text, source=src_name))
        self.row_offset += n_rows

        emitted = 0
        for clean_doc in self._pipeline.run(docs):
            if hf is not None and hf.is_cleaned_excluded(clean_doc.text):
                self.holdout_excluded_cleaned += 1
                self.holdout_excluded_total += 1
                continue
            if self._is_recent_duplicate(clean_doc.text):
                continue
            emitted += self._process_document(clean_doc)
        return emitted

    def next_micro_batch(self, micro_batch_size: int, device: torch.device) -> dict[str, Any]:
        need = max(1, int(micro_batch_size))
        started_at_epoch_start = self.file_idx == 0 and self.row_offset == 0
        full_empty_passes = 0
        emitted_this_pass = 0

        while len(self._ready_seqs) < need:
            prev_epoch = self.epoch
            emitted_this_pass += self._read_next_batch()
            if self.epoch > prev_epoch:
                if emitted_this_pass == 0 and not self._ready_seqs:
                    if started_at_epoch_start:
                        full_empty_passes += 1
                    else:
                        # The first rollover after resuming mid-epoch may be a partial tail;
                        # the next pass starts from file_idx=0, row_offset=0.
                        started_at_epoch_start = True
                    if full_empty_passes >= 1:
                        raise ValueError(
                            "StreamingParquetLoader read a full pass over all Parquet files and yielded "
                            "0 valid training sequences (check cleaner filters, holdout exclusions, "
                            "or text_column)."
                        )
                else:
                    full_empty_passes = 0
                    started_at_epoch_start = True
                emitted_this_pass = 0

        rows: list[np.ndarray] = []
        doc_rows: list[np.ndarray] = []
        coords: list[dict[str, Any]] = []
        for _ in range(need):
            row, drow, meta = self._ready_seqs.popleft()
            rows.append(row)
            doc_rows.append(drow)
            coords.append(meta)

        batch_np = np.stack(rows, axis=0)
        doc_np = np.stack(doc_rows, axis=0)

        input_ids = torch.from_numpy(batch_np[:, :-1]).to(device=device, dtype=torch.long)
        targets = torch.from_numpy(batch_np[:, 1:]).to(device=device, dtype=torch.long)
        in_docs = torch.from_numpy(doc_np[:, :-1]).to(device=device, dtype=torch.long)
        tgt_docs = torch.from_numpy(doc_np[:, 1:]).to(device=device, dtype=torch.long)

        if self.doc_boundary_mask:
            valid = (tgt_docs >= 0) & (in_docs == tgt_docs) & (targets != self.pad_id)
        else:
            valid = targets != self.pad_id
        masked_targets = torch.where(valid, targets, torch.full_like(targets, -100))

        return {
            "input_ids": input_ids,
            "targets": masked_targets,
            "doc_ids": in_docs if self.doc_boundary_mask else None,
            "coords": coords,
        }


__all__ = ["StreamingParquetLoader"]
