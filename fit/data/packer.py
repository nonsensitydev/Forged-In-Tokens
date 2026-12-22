"""Streaming multiprocess uint16 memmap shard packer, BOS-Aligned Best-Fit, curriculum & masks.

Shard & Index Format (``fit.shard.idx.v1``)
-------------------------------------------
Each packed shard consists of a pair of files sharing a stem:

1. ``<stem>.bin`` (e.g. ``shard_0000.bin``, ``val_th.bin``, ``val_en.bin``, ``val_code_switch.bin``):
   Flat little-endian binary token array of ``dtype`` (default ``uint16``, ``<u2``; optional ``uint32``,
   ``<u4``) with exact length ``num_sequences * seq_len``. Readable via::

       np.memmap(path, dtype=np.dtype("<u2"), mode="r").reshape(-1, seq_len)

2. ``<stem>.idx`` (UTF-8 JSON Lines, schema ``fit.shard.idx.v1``):
   Streamed in O(1) memory alongside ``<stem>.bin``:
   - Line 0 (header):
     ``{"type": "header", "format": "fit.shard.idx.v1", "shard": "shard_0000.bin",
        "dtype": "uint16", "seq_len": 2048, "bos_id": 0, "eos_id": 1, "pad_id": 2,
        "doc_boundary_mask": true, "packer": "bos_best_fit"}``
   - Lines 1..N (one per packed sequence):
     ``{"type": "seq", "seq_idx": 0, "used_tokens": 2045, "pad_tokens": 3,
        "docs": [{"doc_id": "d1", "source": "th_web", "lang": "th",
                  "start": 0, "length": 1200, "doc_token_offset": 0, "chunk_idx": 0}, ...]}``
   - Final line (footer):
     ``{"type": "footer", "num_sequences": N, "total_tokens": ..., "content_tokens": ...,
        "pad_tokens": ..., "num_segments": ..., "utilization": ...}``
"""

from __future__ import annotations

import bisect
import json
import math
import multiprocessing
import os
import tempfile
from collections import defaultdict, deque
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, BinaryIO, Protocol, Self, TextIO

import numpy as np
from pydantic import Field, model_validator
from tokenizers import Tokenizer

from fit.core.progress import ProgressCallback
from fit.core.registry import PACKER_REGISTRY, StrictParams
from fit.data.records import Document, TokenDocument
from fit.data.tokenizer_lab import DEFAULT_SPECIAL_TOKENS

IDX_FORMAT_VERSION = "fit.shard.idx.v1"

_DTYPE_SPEC: dict[str, tuple[np.dtype, int]] = {
    "uint16": (np.dtype("<u2"), 65535),
    "uint32": (np.dtype("<u4"), (1 << 32) - 1),
}

# Process-local worker state for Windows/POSIX spawn-safe multiprocess tokenization.
_WORKER_TOKENIZER: Tokenizer | None = None
_WORKER_VOCAB_SIZE: int = 0
_WORKER_DTYPE_MAX: int = 0


def _mp_worker_init(tokenizer_json: str, vocab_size: int, dtype_max: int) -> None:
    global _WORKER_TOKENIZER, _WORKER_VOCAB_SIZE, _WORKER_DTYPE_MAX
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _WORKER_TOKENIZER = Tokenizer.from_str(tokenizer_json)
    _WORKER_TOKENIZER.encode_special_tokens = True
    _WORKER_VOCAB_SIZE = vocab_size
    _WORKER_DTYPE_MAX = dtype_max


def _validate_id_list(ids: list[int], vocab_size: int, dtype_max: int, doc_id: str) -> list[int]:
    upper = min(vocab_size - 1, dtype_max)
    for tok_id in ids:
        if isinstance(tok_id, bool) or not isinstance(tok_id, int):
            raise TypeError(f"Document {doc_id!r} produced non-integer token ID {tok_id!r}")
        if tok_id < 0 or tok_id > upper:
            raise ValueError(
                f"Token ID {tok_id} in document {doc_id!r} out of valid range [0, {upper}] "
                f"(vocab_size={vocab_size}, dtype_max={dtype_max})"
            )
    return ids


def _mp_encode_batch(
    batch: list[tuple[str, str, str, str]],
) -> list[tuple[str, list[int], str, str]]:
    if _WORKER_TOKENIZER is None:
        raise RuntimeError("Multiprocess tokenization worker was not initialized")
    texts = [item[1] for item in batch]
    encodings = _WORKER_TOKENIZER.encode_batch(texts, add_special_tokens=False)
    out: list[tuple[str, list[int], str, str]] = []
    for (doc_id, _text, source, lang), enc in zip(batch, encodings, strict=True):
        ids = _validate_id_list(enc.ids, _WORKER_VOCAB_SIZE, _WORKER_DTYPE_MAX, doc_id)
        out.append((doc_id, ids, source, lang))
    return out


# ---------------------------------------------------------------------------
# Packed Sequence Data Structures & Packer Protocol
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PackedDocSpan:
    doc_id: str
    source: str
    lang: str
    start: int
    length: int
    doc_token_offset: int
    chunk_idx: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "source": self.source,
            "lang": self.lang,
            "start": int(self.start),
            "length": int(self.length),
            "doc_token_offset": int(self.doc_token_offset),
            "chunk_idx": int(self.chunk_idx),
        }


@dataclass(slots=True)
class PackedSequence:
    tokens: list[int]
    used_tokens: int
    pad_tokens: int
    docs: list[PackedDocSpan]


@dataclass(slots=True)
class _FramedSegment:
    tokens: list[int]
    doc_id: str
    source: str
    lang: str
    doc_token_offset: int
    chunk_idx: int


@dataclass(slots=True)
class _OpenBin:
    bin_id: int
    tokens: list[int]
    docs: list[PackedDocSpan]


class SequencePacker(Protocol):
    seq_len: int
    bos_id: int
    eos_id: int
    pad_id: int
    docs_packed: int
    empty_docs_skipped: int
    oversized_docs_split: int
    oversized_chunks_created: int
    segments_packed: int

    def frame_token_count(self, payload_len: int) -> int: ...
    def add(self, doc: TokenDocument) -> Iterator[PackedSequence]: ...
    def flush(self) -> Iterator[PackedSequence]: ...


# ---------------------------------------------------------------------------
# Packer Plugins (PACKER_REGISTRY): bos_best_fit & concat_eos
# ---------------------------------------------------------------------------


class BOSBestFitParams(StrictParams):
    seq_len: int = Field(default=2048, ge=4)
    bos_id: int = Field(default=0, ge=0)
    eos_id: int = Field(default=1, ge=0)
    pad_id: int = Field(default=2, ge=0)
    max_open_bins: int = Field(
        default=256,
        ge=1,
        description="Maximum simultaneously open partially-filled sequence bins (bounds memory).",
    )
    window_size: int = Field(
        default=512,
        ge=1,
        description="Bounded segment lookahead window for Best-Fit Decreasing placement.",
    )
    max_token_id: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_special_distinct(self) -> BOSBestFitParams:
        if len({self.bos_id, self.eos_id, self.pad_id}) != 3:
            raise ValueError(
                f"bos_id ({self.bos_id}), eos_id ({self.eos_id}), and pad_id ({self.pad_id}) "
                "must be distinct"
            )
        if self.max_token_id is not None:
            for name, tid in (
                ("bos_id", self.bos_id),
                ("eos_id", self.eos_id),
                ("pad_id", self.pad_id),
            ):
                if tid > self.max_token_id:
                    raise ValueError(f"{name}={tid} exceeds max_token_id={self.max_token_id}")
        return self


class ConcatEOSParams(StrictParams):
    seq_len: int = Field(default=2048, ge=4)
    bos_id: int = Field(default=0, ge=0)
    eos_id: int = Field(default=1, ge=0)
    pad_id: int = Field(default=2, ge=0)
    prepend_bos: bool = False
    max_token_id: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_special_distinct(self) -> ConcatEOSParams:
        if len({self.bos_id, self.eos_id, self.pad_id}) != 3:
            raise ValueError(
                f"bos_id ({self.bos_id}), eos_id ({self.eos_id}), and pad_id ({self.pad_id}) "
                "must be distinct"
            )
        if self.max_token_id is not None:
            for name, tid in (
                ("bos_id", self.bos_id),
                ("eos_id", self.eos_id),
                ("pad_id", self.pad_id),
            ):
                if tid > self.max_token_id:
                    raise ValueError(f"{name}={tid} exceeds max_token_id={self.max_token_id}")
        return self


class BOSBestFitPacker:
    """Streaming BOS-Aligned Windowed Best-Fit Decreasing packer with bounded capacity.

    Every packed sequence begins with ``bos_id``, packs full framed segments
    ``[bos_id, *payload, eos_id]`` using Best-Fit placement over a bounded pool of open bins,
    losslessly splits oversized documents (> ``seq_len - 2`` payload tokens) into consecutive
    framed chunks, and pads only remaining tail slots with ``pad_id``.
    """

    def __init__(
        self,
        seq_len: int = 2048,
        bos_id: int = 0,
        eos_id: int = 1,
        pad_id: int = 2,
        max_open_bins: int = 256,
        window_size: int = 512,
        max_token_id: int | None = None,
    ) -> None:
        self.seq_len = seq_len
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.pad_id = pad_id
        self.max_open_bins = max_open_bins
        self.window_size = window_size
        self.max_token_id = max_token_id

        self._max_payload = seq_len - 2
        self._open_bins: dict[int, _OpenBin] = {}
        self._sorted_rem: list[tuple[int, int]] = []  # (remaining_slots, bin_id)
        self._window: list[tuple[int, int, _FramedSegment]] = []  # (seg_len, seq_order, seg)
        self._next_bin_id = 0
        self._next_order = 0

        self.docs_packed = 0
        self.empty_docs_skipped = 0
        self.oversized_docs_split = 0
        self.oversized_chunks_created = 0
        self.segments_packed = 0

    def frame_token_count(self, payload_len: int) -> int:
        if payload_len <= 0:
            return 0
        num_chunks = (payload_len + self._max_payload - 1) // self._max_payload
        return payload_len + 2 * num_chunks

    def _finalize_bin(self, b: _OpenBin) -> PackedSequence:
        used = len(b.tokens)
        pad = self.seq_len - used
        if pad > 0:
            tokens = b.tokens + [self.pad_id] * pad
        else:
            tokens = b.tokens
        return PackedSequence(tokens=tokens, used_tokens=used, pad_tokens=pad, docs=b.docs)

    def _place_segment(self, seg: _FramedSegment) -> PackedSequence | None:
        seg_len = len(seg.tokens)
        self.segments_packed += 1

        if seg_len == self.seq_len:
            span = PackedDocSpan(
                doc_id=seg.doc_id,
                source=seg.source,
                lang=seg.lang,
                start=0,
                length=seg_len,
                doc_token_offset=seg.doc_token_offset,
                chunk_idx=seg.chunk_idx,
            )
            return PackedSequence(tokens=seg.tokens, used_tokens=seg_len, pad_tokens=0, docs=[span])

        # Find the open bin with the smallest remaining capacity >= seg_len (exact Best-Fit).
        idx = bisect.bisect_left(self._sorted_rem, (seg_len, -1))
        if idx < len(self._sorted_rem):
            _rem, bid = self._sorted_rem.pop(idx)
            b = self._open_bins[bid]
            start = len(b.tokens)
            b.tokens.extend(seg.tokens)
            b.docs.append(
                PackedDocSpan(
                    doc_id=seg.doc_id,
                    source=seg.source,
                    lang=seg.lang,
                    start=start,
                    length=seg_len,
                    doc_token_offset=seg.doc_token_offset,
                    chunk_idx=seg.chunk_idx,
                )
            )
            new_rem = self.seq_len - len(b.tokens)
            if new_rem < 2:
                # Cannot fit even the shortest valid framed doc ([bos, eos]); emit immediately.
                del self._open_bins[bid]
                return self._finalize_bin(b)
            bisect.insort(self._sorted_rem, (new_rem, bid))
            return None

        evicted: PackedSequence | None = None
        if len(self._open_bins) >= self.max_open_bins:
            # Evict fullest open bin (smallest remaining space) to enforce strict memory bound.
            _min_rem, evict_bid = self._sorted_rem.pop(0)
            evicted = self._finalize_bin(self._open_bins.pop(evict_bid))

        bid = self._next_bin_id
        self._next_bin_id += 1
        span = PackedDocSpan(
            doc_id=seg.doc_id,
            source=seg.source,
            lang=seg.lang,
            start=0,
            length=seg_len,
            doc_token_offset=seg.doc_token_offset,
            chunk_idx=seg.chunk_idx,
        )
        new_rem = self.seq_len - seg_len
        if new_rem < 2:
            # Edge case: seg_len == seq_len - 1 -> pad 1 and emit immediately.
            seq = self._finalize_bin(_OpenBin(bin_id=bid, tokens=list(seg.tokens), docs=[span]))
            # If we also evicted a bin, emit cannot return two here; avoid evicting if new bin won't stay open.
            if evicted is not None:
                # Put evicted wouldn't happen because we check new_rem < 2 before opening!
                raise RuntimeError("Unexpected double emission")
            return seq

        b = _OpenBin(bin_id=bid, tokens=list(seg.tokens), docs=[span])
        self._open_bins[bid] = b
        bisect.insort(self._sorted_rem, (new_rem, bid))
        return evicted

    def _place_segment_iter(self, seg: _FramedSegment) -> Iterator[PackedSequence]:
        seg_len = len(seg.tokens)
        if seg_len >= self.seq_len - 1:
            # Never needs a long-lived open bin slot; emit directly without evicting anything.
            self.segments_packed += 1
            span = PackedDocSpan(
                doc_id=seg.doc_id,
                source=seg.source,
                lang=seg.lang,
                start=0,
                length=seg_len,
                doc_token_offset=seg.doc_token_offset,
                chunk_idx=seg.chunk_idx,
            )
            pad = self.seq_len - seg_len
            tokens = seg.tokens if pad == 0 else seg.tokens + [self.pad_id] * pad
            yield PackedSequence(tokens=tokens, used_tokens=seg_len, pad_tokens=pad, docs=[span])
            return
        emitted = self._place_segment(seg)
        if emitted is not None:
            yield emitted

    def _flush_window(self) -> Iterator[PackedSequence]:
        if not self._window:
            return
        # Best-Fit Decreasing: sort window descending by length, preserving arrival order on ties.
        self._window.sort(key=lambda item: (-item[0], item[1]))
        batch = self._window
        self._window = []
        for _seg_len, _order, seg in batch:
            yield from self._place_segment_iter(seg)

    def add(self, doc: TokenDocument) -> Iterator[PackedSequence]:
        ids = doc.ids
        if not ids:
            self.empty_docs_skipped += 1
            return

        if self.max_token_id is not None:
            for tid in ids:
                if (
                    isinstance(tid, bool)
                    or not isinstance(tid, int)
                    or tid < 0
                    or tid > self.max_token_id
                ):
                    raise ValueError(
                        f"Token ID {tid!r} in doc {doc.id!r} out of range [0, {self.max_token_id}]"
                    )

        self.docs_packed += 1
        n = len(ids)
        if n > self._max_payload:
            self.oversized_docs_split += 1

        chunk_idx = 0
        offset = 0
        while offset < n:
            end = min(offset + self._max_payload, n)
            chunk_tokens = [self.bos_id, *ids[offset:end], self.eos_id]
            seg = _FramedSegment(
                tokens=chunk_tokens,
                doc_id=doc.id,
                source=doc.source,
                lang=doc.lang,
                doc_token_offset=offset,
                chunk_idx=chunk_idx,
            )
            if n > self._max_payload:
                self.oversized_chunks_created += 1

            if len(chunk_tokens) >= self.seq_len - 1:
                yield from self._place_segment_iter(seg)
            else:
                self._window.append((len(chunk_tokens), self._next_order, seg))
                self._next_order += 1
                if len(self._window) >= self.window_size:
                    yield from self._flush_window()

            offset = end
            chunk_idx += 1

    def flush(self) -> Iterator[PackedSequence]:
        yield from self._flush_window()
        # Emit remaining open bins deterministically (ordered by bin_id).
        remaining_ids = sorted(self._open_bins.keys())
        self._sorted_rem.clear()
        for bid in remaining_ids:
            b = self._open_bins.pop(bid)
            yield self._finalize_bin(b)


class ConcatEOSPacker:
    """Streaming EOS-concatenated packer with exact cross-boundary document span tracking."""

    def __init__(
        self,
        seq_len: int = 2048,
        bos_id: int = 0,
        eos_id: int = 1,
        pad_id: int = 2,
        prepend_bos: bool = False,
        max_token_id: int | None = None,
    ) -> None:
        self.seq_len = seq_len
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.pad_id = pad_id
        self.prepend_bos = prepend_bos
        self.max_token_id = max_token_id

        self._buf_tokens: list[int] = []
        self._buf_docs: list[PackedDocSpan] = []

        self.docs_packed = 0
        self.empty_docs_skipped = 0
        self.oversized_docs_split = 0
        self.oversized_chunks_created = 0
        self.segments_packed = 0

    def frame_token_count(self, payload_len: int) -> int:
        if payload_len <= 0:
            return 0
        return payload_len + (2 if self.prepend_bos else 1)

    def add(self, doc: TokenDocument) -> Iterator[PackedSequence]:
        ids = doc.ids
        if not ids:
            self.empty_docs_skipped += 1
            return

        if self.max_token_id is not None:
            for tid in ids:
                if (
                    isinstance(tid, bool)
                    or not isinstance(tid, int)
                    or tid < 0
                    or tid > self.max_token_id
                ):
                    raise ValueError(
                        f"Token ID {tid!r} in doc {doc.id!r} out of range [0, {self.max_token_id}]"
                    )

        self.docs_packed += 1
        framed = ([self.bos_id] if self.prepend_bos else []) + list(ids) + [self.eos_id]
        if len(framed) > self.seq_len:
            self.oversized_docs_split += 1

        pos = 0
        chunk_idx = 0
        total = len(framed)
        while pos < total:
            space = self.seq_len - len(self._buf_tokens)
            take = min(space, total - pos)
            start = len(self._buf_tokens)
            self._buf_tokens.extend(framed[pos : pos + take])
            # Offset within original payload (clamped to [0, len(ids)]).
            payload_offset = max(0, min(len(ids), pos - (1 if self.prepend_bos else 0)))
            self._buf_docs.append(
                PackedDocSpan(
                    doc_id=doc.id,
                    source=doc.source,
                    lang=doc.lang,
                    start=start,
                    length=take,
                    doc_token_offset=payload_offset,
                    chunk_idx=chunk_idx,
                )
            )
            self.segments_packed += 1
            if total > self.seq_len:
                self.oversized_chunks_created += 1

            pos += take
            chunk_idx += 1

            if len(self._buf_tokens) == self.seq_len:
                yield PackedSequence(
                    tokens=self._buf_tokens,
                    used_tokens=self.seq_len,
                    pad_tokens=0,
                    docs=self._buf_docs,
                )
                self._buf_tokens = []
                self._buf_docs = []

    def flush(self) -> Iterator[PackedSequence]:
        if not self._buf_tokens:
            return
        used = len(self._buf_tokens)
        pad = self.seq_len - used
        tokens = self._buf_tokens + [self.pad_id] * pad
        yield PackedSequence(
            tokens=tokens,
            used_tokens=used,
            pad_tokens=pad,
            docs=self._buf_docs,
        )
        self._buf_tokens = []
        self._buf_docs = []


def _create_bos_best_fit(**params: Any) -> BOSBestFitPacker:
    return BOSBestFitPacker(**params)


def _create_concat_eos(**params: Any) -> ConcatEOSPacker:
    return ConcatEOSPacker(**params)


PACKER_REGISTRY.register(
    "bos_best_fit",
    _create_bos_best_fit,
    BOSBestFitParams,
    "BOS-Aligned Windowed Best-Fit Decreasing packer with lossless oversized splitting and bounded memory.",
    languages=("en", "th", "mixed"),
)
PACKER_REGISTRY.register(
    "concat_eos",
    _create_concat_eos,
    ConcatEOSParams,
    "EOS-concatenated stream packer with cross-boundary document index tracking.",
    languages=("en", "th", "mixed"),
)


# ---------------------------------------------------------------------------
# Streaming Binary Shard & .idx Writer + Reader Utilities
# ---------------------------------------------------------------------------


class _StreamingShardWriter:
    """Streams PackedSequences into flat memmap-compatible .bin + .idx JSONL files with rollover."""

    def __init__(
        self,
        output_dir: Path,
        prefix: str,
        *,
        rollover: bool,
        max_seqs_per_shard: int,
        seq_len: int,
        dtype_name: str,
        bos_id: int,
        eos_id: int,
        pad_id: int,
        doc_boundary_mask: bool,
        packer_name: str,
        write_buffer_seqs: int = 512,
    ) -> None:
        self.output_dir = output_dir
        self.prefix = prefix
        self.rollover = rollover
        self.max_seqs_per_shard = max(1, int(max_seqs_per_shard))
        self.seq_len = seq_len
        self.dtype_name = dtype_name
        self.np_dtype, self.dtype_max = _DTYPE_SPEC[dtype_name]
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.pad_id = pad_id
        self.doc_boundary_mask = doc_boundary_mask
        self.packer_name = packer_name
        self.write_buffer_seqs = max(1, write_buffer_seqs)

        self._shard_idx = 0
        self._bin_file: BinaryIO | None = None
        self._idx_file: TextIO | None = None
        self._cur_bin_path: Path | None = None
        self._cur_idx_path: Path | None = None
        self._cur_seqs = 0
        self._cur_content = 0
        self._cur_pad = 0
        self._cur_segments = 0
        self._buf: list[list[int]] = []

        self.shards: list[dict[str, Any]] = []
        self.total_sequences = 0
        self.total_content_tokens = 0
        self.total_pad_tokens = 0
        self.total_segments = 0

    def _open_next_shard(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{self.prefix}_{self._shard_idx:04d}" if self.rollover else self.prefix
        self._cur_bin_path = self.output_dir / f"{stem}.bin"
        self._cur_idx_path = self.output_dir / f"{stem}.idx"
        self._bin_file = self._cur_bin_path.open("wb")
        self._idx_file = self._cur_idx_path.open("w", encoding="utf-8", newline="\n")
        self._cur_seqs = 0
        self._cur_content = 0
        self._cur_pad = 0
        self._cur_segments = 0
        header = {
            "type": "header",
            "format": IDX_FORMAT_VERSION,
            "shard": self._cur_bin_path.name,
            "dtype": self.dtype_name,
            "seq_len": int(self.seq_len),
            "bos_id": int(self.bos_id),
            "eos_id": int(self.eos_id),
            "pad_id": int(self.pad_id),
            "doc_boundary_mask": bool(self.doc_boundary_mask),
            "packer": self.packer_name,
        }
        self._idx_file.write(json.dumps(header, ensure_ascii=False, separators=(",", ":")) + "\n")

    def _flush_token_buffer(self) -> None:
        if not self._buf or self._bin_file is None:
            return
        arr = np.asarray(self._buf, dtype=np.int64)
        if arr.ndim != 2 or arr.shape[1] != self.seq_len:
            raise RuntimeError(f"Expected buffered shape (N, {self.seq_len}), got {arr.shape}")
        if int(arr.min()) < 0 or int(arr.max()) > self.dtype_max:
            raise ValueError(
                f"Packed token IDs [{int(arr.min())}, {int(arr.max())}] exceed "
                f"{self.dtype_name} bounds [0, {self.dtype_max}]"
            )
        arr.astype(self.np_dtype, copy=False).tofile(self._bin_file)
        self._buf.clear()

    def _close_current_shard(self) -> None:
        if self._bin_file is None or self._idx_file is None:
            return
        try:
            self._flush_token_buffer()
            total_toks = self._cur_seqs * self.seq_len
            util = self._cur_content / total_toks if total_toks > 0 else 0.0
            footer = {
                "type": "footer",
                "num_sequences": int(self._cur_seqs),
                "total_tokens": int(total_toks),
                "content_tokens": int(self._cur_content),
                "pad_tokens": int(self._cur_pad),
                "num_segments": int(self._cur_segments),
                "utilization": round(float(util), 6),
            }
            self._idx_file.write(
                json.dumps(footer, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
        finally:
            self._bin_file.close()
            self._idx_file.close()
            self._bin_file = None
            self._idx_file = None

        assert self._cur_bin_path is not None and self._cur_idx_path is not None
        total_toks = self._cur_seqs * self.seq_len
        self.shards.append(
            {
                "file": self._cur_bin_path.name,
                "idx_file": self._cur_idx_path.name,
                "num_sequences": int(self._cur_seqs),
                "total_tokens": int(total_toks),
                "content_tokens": int(self._cur_content),
                "pad_tokens": int(self._cur_pad),
                "num_segments": int(self._cur_segments),
                "utilization": round(
                    float(self._cur_content / total_toks) if total_toks > 0 else 0.0, 6
                ),
                "bytes": int(self._cur_bin_path.stat().st_size),
            }
        )
        self._shard_idx += 1

    def write(self, seq: PackedSequence) -> None:
        if len(seq.tokens) != self.seq_len:
            raise ValueError(
                f"PackedSequence length {len(seq.tokens)} != configured seq_len {self.seq_len}"
            )
        if seq.used_tokens + seq.pad_tokens != self.seq_len:
            raise ValueError(
                f"used_tokens ({seq.used_tokens}) + pad_tokens ({seq.pad_tokens}) != seq_len ({self.seq_len})"
            )

        if self._bin_file is None:
            self._open_next_shard()
        assert self._idx_file is not None

        seq_record = {
            "type": "seq",
            "seq_idx": int(self._cur_seqs),
            "used_tokens": int(seq.used_tokens),
            "pad_tokens": int(seq.pad_tokens),
            "docs": [span.to_dict() for span in seq.docs],
        }
        self._idx_file.write(
            json.dumps(seq_record, ensure_ascii=False, separators=(",", ":")) + "\n"
        )
        self._buf.append(seq.tokens)
        self._cur_seqs += 1
        self._cur_content += seq.used_tokens
        self._cur_pad += seq.pad_tokens
        self._cur_segments += len(seq.docs)

        self.total_sequences += 1
        self.total_content_tokens += seq.used_tokens
        self.total_pad_tokens += seq.pad_tokens
        self.total_segments += len(seq.docs)

        if len(self._buf) >= self.write_buffer_seqs:
            self._flush_token_buffer()
        if self.rollover and self._cur_seqs >= self.max_seqs_per_shard:
            self._close_current_shard()

    def close(self) -> None:
        self._close_current_shard()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._bin_file is not None or self._idx_file is not None:
            if exc_type is not None:
                # Close handles cleanly without leaving locked files on Windows.
                if self._bin_file is not None:
                    self._bin_file.close()
                    self._bin_file = None
                if self._idx_file is not None:
                    self._idx_file.close()
                    self._idx_file = None
            else:
                self.close()


# ---------------------------------------------------------------------------
# Causal Block-Diagonal Attention Masks & Shard Reader Helpers
# ---------------------------------------------------------------------------


def compute_document_ids(
    tokens: np.ndarray,
    bos_id: int,
    pad_id: int,
    *,
    eos_id: int | None = None,
) -> np.ndarray:
    """Assign 1-indexed per-sequence document IDs to real tokens and 0 to padding tokens.

    For BOS-aligned packing (``eos_id=None``), a new document starts at every ``bos_id``.
    For EOS-concatenated packing (``eos_id`` provided), a new document starts after every
    ``eos_id`` (and at any ``bos_id`` without double-counting adjacent ``<EOS><BOS>``).
    """
    arr = np.asarray(tokens)
    if arr.ndim not in (1, 2):
        raise ValueError(f"tokens must be 1D (S,) or 2D (B, S), got shape {arr.shape}")
    if arr.shape[-1] == 0:
        return np.zeros_like(arr, dtype=np.int32)

    starts = arr == bos_id
    if eos_id is not None:
        after_eos = np.zeros_like(starts, dtype=bool)
        after_eos[..., 1:] = arr[..., :-1] == eos_id
        starts = starts | after_eos

    # Position 0 always opens document 1 unless it is padding.
    starts = starts.copy()
    starts[..., 0] = arr[..., 0] != pad_id
    doc_ids = np.cumsum(starts, axis=-1, dtype=np.int32)
    return np.where(arr == pad_id, 0, doc_ids).astype(np.int32, copy=False)


def compute_document_ids_from_index(seq_record: dict[str, Any], seq_len: int) -> np.ndarray:
    """Reconstruct exact 1-indexed document IDs (0 for padding) from an `.idx` sequence record."""
    doc_ids = np.zeros(seq_len, dtype=np.int32)
    for seg_num, span in enumerate(seq_record.get("docs", ()), start=1):
        start = int(span["start"])
        length = int(span["length"])
        if start < 0 or length < 0 or start + length > seq_len:
            raise ValueError(f"Invalid span start={start}, length={length} for seq_len={seq_len}")
        doc_ids[start : start + length] = seg_num
    return doc_ids


def build_causal_block_mask(doc_ids: np.ndarray) -> np.ndarray:
    """Build causal block-diagonal boolean attention mask excluding padding queries & keys.

    ``mask[..., q, k]`` is ``True`` iff:
      1. ``k <= q`` (causal),
      2. ``doc_ids[..., q] == doc_ids[..., k]`` (same document, zero cross-doc leakage), and
      3. ``doc_ids[..., q] > 0`` and ``doc_ids[..., k] > 0`` (padding excluded as both query & key).
    """
    arr = np.asarray(doc_ids)
    if arr.ndim not in (1, 2):
        raise ValueError(f"doc_ids must be 1D (S,) or 2D (B, S), got shape {arr.shape}")
    seq_len = arr.shape[-1]
    causal = np.tril(np.ones((seq_len, seq_len), dtype=bool))
    q = arr[..., :, None]
    k = arr[..., None, :]
    valid_same_doc = (q == k) & (q > 0) & (k > 0)
    return causal & valid_same_doc


def build_sequence_attention_mask(
    tokens: np.ndarray,
    bos_id: int,
    pad_id: int,
    *,
    eos_id: int | None = None,
) -> np.ndarray:
    """Convenience wrapper: derive document IDs from tokens and build the causal block mask."""
    doc_ids = compute_document_ids(tokens, bos_id=bos_id, pad_id=pad_id, eos_id=eos_id)
    return build_causal_block_mask(doc_ids)


def open_shard_memmap(bin_path: Path, seq_len: int, dtype: str = "uint16") -> np.ndarray:
    """Open a packed ``.bin`` shard as a read-only ``(num_sequences, seq_len)`` memmap."""
    if dtype not in _DTYPE_SPEC:
        raise ValueError(
            f"Unsupported shard dtype {dtype!r}; expected one of {sorted(_DTYPE_SPEC)}"
        )
    np_dtype, _ = _DTYPE_SPEC[dtype]
    size_bytes = bin_path.stat().st_size
    itemsize = np_dtype.itemsize
    if size_bytes == 0:
        raise ValueError(f"Cannot memmap empty shard file {bin_path}")
    if size_bytes % (seq_len * itemsize) != 0:
        raise ValueError(
            f"Shard file {bin_path} size {size_bytes} bytes is not a multiple of "
            f"seq_len ({seq_len}) * {itemsize} bytes"
        )
    num_seqs = size_bytes // (seq_len * itemsize)
    return np.memmap(bin_path, dtype=np_dtype, mode="r", shape=(num_seqs, seq_len))


def iter_shard_index(idx_path: Path) -> Iterator[dict[str, Any]]:
    """Stream records from a ``fit.shard.idx.v1`` `.idx` file in O(1) memory."""
    with idx_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            stripped = line.strip()
            if stripped:
                yield json.loads(stripped)


def read_shard_index(
    idx_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Load ``(header, sequences, footer)`` from a ``fit.shard.idx.v1`` `.idx` file."""
    header: dict[str, Any] | None = None
    footer: dict[str, Any] | None = None
    sequences: list[dict[str, Any]] = []
    for record in iter_shard_index(idx_path):
        rec_type = record.get("type")
        if rec_type == "header":
            header = record
        elif rec_type == "seq":
            sequences.append(record)
        elif rec_type == "footer":
            footer = record
        else:
            raise ValueError(f"Unknown record type {rec_type!r} in {idx_path}")
    if header is None or footer is None:
        raise ValueError(f"Incomplete index file {idx_path}: missing header or footer")
    return header, sequences, footer


# ---------------------------------------------------------------------------
# Streaming Tokenization & Multi-Stage Curriculum Mixer
# ---------------------------------------------------------------------------


def _resolve_special_token_ids(
    tokenizer: Tokenizer,
    config: dict[str, Any],
    vocab_size: int,
    dtype_max: int,
) -> tuple[int, int, int, int]:
    """Resolve (bos_id, eos_id, pad_id, unk_id) from config or tokenizer special tokens."""
    if "special_tokens" in config and config["special_tokens"] is not None:
        specials = list(config["special_tokens"])
        if len(specials) < 4:
            raise ValueError("special_tokens must specify at least [bos, eos, pad, unk]")
        resolved = []
        for tok in specials[:4]:
            tid = tokenizer.token_to_id(tok)
            if tid is None:
                raise ValueError(f"Configured special token {tok!r} not found in tokenizer")
            resolved.append(int(tid))
        bos_id, eos_id, pad_id, unk_id = resolved
    else:
        default_ids = [tokenizer.token_to_id(tok) for tok in DEFAULT_SPECIAL_TOKENS]
        if all(tid is not None for tid in default_ids):
            bos_id, eos_id, pad_id, unk_id = (int(tid) for tid in default_ids if tid is not None)
        else:
            added = tokenizer.get_added_tokens_decoder()
            if all(i in added and getattr(added[i], "special", False) for i in range(4)):
                bos_id, eos_id, pad_id, unk_id = 0, 1, 2, 3
            else:
                raise ValueError(
                    "Could not resolve [bos, eos, pad, unk] special tokens from tokenizer. "
                    "Train with FIT special_tokens in order [bos, eos, pad, unk] or pass "
                    "special_tokens in packing config."
                )

    if len({bos_id, eos_id, pad_id, unk_id}) != 4:
        raise ValueError(
            f"Special token IDs must be distinct, got bos={bos_id}, eos={eos_id}, "
            f"pad={pad_id}, unk={unk_id}"
        )
    upper = min(vocab_size - 1, dtype_max)
    for name, tid in (("bos", bos_id), ("eos", eos_id), ("pad", pad_id), ("unk", unk_id)):
        if tid < 0 or tid > upper:
            raise ValueError(f"Special token {name} ID {tid} out of valid range [0, {upper}]")
    return bos_id, eos_id, pad_id, unk_id


def _iter_tokenized_docs(
    tokenizer: Tokenizer,
    documents: Iterable[Document],
    *,
    vocab_size: int,
    dtype_max: int,
    workers: int = 1,
    batch_size: int = 256,
) -> Iterator[TokenDocument]:
    """Stream Documents -> validated TokenDocuments with single- or multi-process batch encoding."""
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be an integer >= 1, got {workers!r}")

    if workers == 1:
        batch: list[Document] = []

        def _flush_local() -> Iterator[TokenDocument]:
            texts = [d.text for d in batch]
            encodings = tokenizer.encode_batch(texts, add_special_tokens=False)
            for doc, enc in zip(batch, encodings, strict=True):
                ids = _validate_id_list(enc.ids, vocab_size, dtype_max, doc.id)
                yield TokenDocument(id=doc.id, ids=ids, source=doc.source, lang=doc.lang)
            batch.clear()

        for doc in documents:
            batch.append(doc)
            if len(batch) >= batch_size:
                yield from _flush_local()
        if batch:
            yield from _flush_local()
        return

    tokenizer_json = tokenizer.to_str()
    max_in_flight = workers * 2
    pending: deque[Future[list[tuple[str, list[int], str, str]]]] = deque()
    batch_tuples: list[tuple[str, str, str, str]] = []

    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_mp_worker_init,
        initargs=(tokenizer_json, vocab_size, dtype_max),
    ) as pool:
        for doc in documents:
            batch_tuples.append((doc.id, doc.text, doc.source, doc.lang))
            if len(batch_tuples) >= batch_size:
                pending.append(pool.submit(_mp_encode_batch, batch_tuples))
                batch_tuples = []
                while len(pending) >= max_in_flight:
                    for doc_id, ids, source, lang in pending.popleft().result():
                        yield TokenDocument(id=doc_id, ids=ids, source=source, lang=lang)
        if batch_tuples:
            pending.append(pool.submit(_mp_encode_batch, batch_tuples))
            batch_tuples = []
        while pending:
            for doc_id, ids, source, lang in pending.popleft().result():
                yield TokenDocument(id=doc_id, ids=ids, source=source, lang=lang)


def _validate_curriculum(curriculum: list[dict[str, Any]]) -> list[tuple[int, dict[str, float]]]:
    validated: list[tuple[int, dict[str, float]]] = []
    prev_until = 0
    for idx, stage in enumerate(curriculum):
        if not isinstance(stage, dict):
            raise TypeError(f"curriculum[{idx}] must be a dict")
        raw_until = stage.get("until_tokens")
        if isinstance(raw_until, bool) or not isinstance(raw_until, int) or raw_until <= prev_until:
            raise ValueError(
                f"curriculum[{idx}].until_tokens ({raw_until!r}) must be an integer > {prev_until}"
            )
        raw_weights = stage.get("weights")
        if not isinstance(raw_weights, dict) or not raw_weights:
            raise ValueError(f"curriculum[{idx}].weights must be a non-empty dict")
        cleaned: dict[str, float] = {}
        total = 0.0
        for src, raw_w in raw_weights.items():
            if isinstance(raw_w, bool) or not isinstance(raw_w, (int, float)):
                raise TypeError(f"curriculum[{idx}].weights[{src!r}] must be a finite number")
            w = float(raw_w)
            if not math.isfinite(w) or w < 0.0:
                raise ValueError(
                    f"curriculum[{idx}].weights[{src!r}] must be finite and >= 0, got {raw_w}"
                )
            if w > 0.0:
                cleaned[str(src)] = w
                total += w
        if total <= 0.0:
            raise ValueError(f"curriculum[{idx}].weights must have positive total weight")
        norm = {src: w / total for src, w in cleaned.items()}
        validated.append((raw_until, norm))
        prev_until = raw_until
    return validated


class _SourceQueue:
    """FIFO for grouped corpora. Spill excess rows without dropping or reordering documents."""

    def __init__(self, limit: int, stack: ExitStack, temp_dir: Path | None = None):
        self.limit = limit
        self.stack = stack
        self.temp_dir = temp_dir
        self.queue: deque[tuple[TokenDocument, int]] = deque()
        self.in_memory = 0
        self.file: BinaryIO | None = None
        self.offset = 0
        self.pending = 0

    def __bool__(self) -> bool:
        return bool(self.queue or self.pending)

    def push(self, doc: TokenDocument, length: int) -> bool:
        if not self.pending and self.in_memory + length <= self.limit:
            self.queue.append((doc, length))
            self.in_memory += length
            return False
        if self.file is None:
            self.file = self.stack.enter_context(
                tempfile.TemporaryFile(dir=self.temp_dir)  # noqa: SIM115 - owned by ExitStack
            )
        self.file.seek(0, os.SEEK_END)
        header = [doc.id, doc.source, doc.lang, length, len(doc.ids)]
        self.file.write(json.dumps(header).encode() + b"\n")
        self.file.write(np.asarray(doc.ids, dtype="<u4").tobytes())
        self.pending += 1
        return True

    def pop(self) -> tuple[TokenDocument, int]:
        if self.queue:
            doc, length = self.queue.popleft()
            self.in_memory -= length
            return doc, length
        assert self.file is not None and self.pending > 0
        self.file.seek(self.offset)
        doc_id, source, lang, length, count = json.loads(self.file.readline())
        ids = np.frombuffer(self.file.read(count * 4), dtype="<u4", count=count).tolist()
        self.offset = self.file.tell()
        self.pending -= 1
        if not self.pending:
            self.file.truncate(0)
            self.offset = 0
        return TokenDocument(doc_id, ids, source, lang), length


def _iter_curriculum_docs(
    stream: Iterator[TokenDocument],
    curriculum: list[dict[str, Any]],
    packer: SequencePacker,
    *,
    max_buffer_tokens_per_source: int,
    temp_dir: Path | None = None,
) -> tuple[Iterator[tuple[int, TokenDocument]], dict[str, Any]]:
    """Bounded-memory deterministic Weighted Token Deficit curriculum mixer by token count."""
    stages = _validate_curriculum(curriculum)
    all_sources = sorted({src for _until, weights in stages for src in weights})

    stats_holder: dict[str, Any] = {
        "stages": [],
        "dropped_unweighted_docs": 0,
        "buffer_overflow_dropped_docs": 0,
        "spilled_docs": 0,
        "reached_curriculum_horizon": False,
        "warnings": [],
    }

    def _generator() -> Iterator[tuple[int, TokenDocument]]:
        with ExitStack() as stack:
            yield from _mix(stack)

    def _mix(stack: ExitStack) -> Iterator[tuple[int, TokenDocument]]:
        buffers = {
            src: _SourceQueue(max_buffer_tokens_per_source, stack, temp_dir=temp_dir)
            for src in all_sources
        }
        upstream_exhausted = False

        def _refill(needed_sources: set[str]) -> None:
            nonlocal upstream_exhausted
            while not upstream_exhausted:
                if all(buffers[s] for s in needed_sources):
                    break
                try:
                    doc = next(stream)
                except StopIteration:
                    upstream_exhausted = True
                    break
                if not doc.ids:
                    continue
                if doc.source not in buffers:
                    stats_holder["dropped_unweighted_docs"] += 1
                    continue
                tok_len = packer.frame_token_count(len(doc.ids))
                if buffers[doc.source].push(doc, tok_len):
                    stats_holder["spilled_docs"] += 1

        cumulative_tokens = 0
        for stage_idx, (until_tokens, target_weights) in enumerate(stages):
            stage_tokens = 0
            stage_tokens_by_src: dict[str, int] = defaultdict(int)
            stage_docs_by_src: dict[str, int] = defaultdict(int)
            active_sources = set(target_weights.keys())

            while cumulative_tokens < until_tokens:
                _refill(active_sources)
                available = [s for s in sorted(active_sources) if buffers[s]]
                if not available:
                    break

                # Weighted Token Deficit: pick source furthest behind its target token share.
                best_src = max(
                    available,
                    key=lambda s: (
                        target_weights[s] * (stage_tokens + 1) - stage_tokens_by_src[s],
                        # Deterministic tie-break (alphabetically earliest source wins).
                        tuple(-ord(c) for c in s),
                    ),
                )
                doc, tok_len = buffers[best_src].pop()

                stage_tokens += tok_len
                cumulative_tokens += tok_len
                stage_tokens_by_src[best_src] += tok_len
                stage_docs_by_src[best_src] += 1
                yield stage_idx, doc

            achieved = {
                src: round(stage_tokens_by_src.get(src, 0) / stage_tokens, 6)
                if stage_tokens > 0
                else 0.0
                for src in sorted(target_weights)
            }
            stats_holder["stages"].append(
                {
                    "stage_index": int(stage_idx),
                    "until_tokens": int(until_tokens),
                    "emitted_tokens": int(stage_tokens),
                    "cumulative_tokens": int(cumulative_tokens),
                    "target_weights": {
                        k: round(float(v), 6) for k, v in sorted(target_weights.items())
                    },
                    "achieved_weights": achieved,
                    "tokens_by_source": {
                        k: int(stage_tokens_by_src.get(k, 0)) for k in sorted(target_weights)
                    },
                    "docs_by_source": {
                        k: int(stage_docs_by_src.get(k, 0)) for k in sorted(target_weights)
                    },
                }
            )
            if upstream_exhausted and not any(buffers.values()):
                break

        if stages and cumulative_tokens >= stages[-1][0]:
            stats_holder["reached_curriculum_horizon"] = True
        if cumulative_tokens == 0:
            stats_holder["warnings"].append(
                "Curriculum emitted 0 tokens (no training documents matched configured curriculum sources)"
            )

    return _generator(), stats_holder


def _map_lang_to_val_split(lang: str) -> str:
    return "code_switch" if lang == "mixed" else lang


# ---------------------------------------------------------------------------
# Public API: pack_dataset
# ---------------------------------------------------------------------------


def _prepare_packer_context(
    tokenizer: Tokenizer,
    config: dict[str, Any],
    workers: int,
) -> tuple[
    Tokenizer,
    str,
    int,
    int,
    str,
    bool,
    list[str] | None,
    int,
    int,
    int,
    int,
    int,
    int,
    dict[str, Any],
]:
    if not isinstance(config, dict):
        raise TypeError("config must be a dict matching data.packing")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be an integer >= 1, got {workers!r}")

    plugin_name = str(config.get("plugin", "bos_best_fit"))
    seq_len = config.get("seq_len", 2048)
    shard_tokens = config.get("shard_tokens", 100_000_000)
    dtype_name = str(config.get("dtype", "uint16"))
    doc_boundary_mask = bool(config.get("doc_boundary_mask", True))
    raw_val_splits = config.get("val_splits")

    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 4:
        raise ValueError(f"seq_len must be an integer >= 4, got {seq_len!r}")
    if (
        isinstance(shard_tokens, bool)
        or not isinstance(shard_tokens, int)
        or shard_tokens < seq_len
    ):
        raise ValueError(
            f"shard_tokens ({shard_tokens!r}) must be an integer >= seq_len ({seq_len})"
        )
    if dtype_name not in _DTYPE_SPEC:
        raise ValueError(f"Unsupported dtype {dtype_name!r}; expected one of {sorted(_DTYPE_SPEC)}")

    _np_dtype, dtype_max = _DTYPE_SPEC[dtype_name]
    vocab_size = int(tokenizer.get_vocab_size())
    if vocab_size <= 0:
        raise ValueError(f"Tokenizer vocab_size must be positive, got {vocab_size}")
    if vocab_size - 1 > dtype_max:
        raise ValueError(
            f"Tokenizer vocab_size ({vocab_size}) exceeds {dtype_name} max representable ID "
            f"({dtype_max}); refusing to silently wrap or truncate token IDs"
        )

    bos_id, eos_id, pad_id, unk_id = _resolve_special_token_ids(
        tokenizer, config, vocab_size, dtype_max
    )
    # Treat literal special-token strings in web text as content. Only the packer frames
    # segments. This Rust option does not survive JSON serialization, including worker IPC.
    tok_copy = Tokenizer.from_str(tokenizer.to_str())
    tok_copy.encode_special_tokens = True

    packer_params: dict[str, Any] = {
        "seq_len": seq_len,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "pad_id": pad_id,
        "max_token_id": min(vocab_size - 1, dtype_max),
    }
    for extra_key in ("max_open_bins", "window_size", "prepend_bos"):
        if extra_key in config:
            packer_params[extra_key] = config[extra_key]

    packer_params = PACKER_REGISTRY.validate_options(
        plugin_name, config.get("params", {}), **packer_params
    )
    max_seqs_per_shard = max(1, shard_tokens // seq_len)
    explicit_splits = list(raw_val_splits) if raw_val_splits is not None else None
    return (
        tok_copy,
        plugin_name,
        seq_len,
        shard_tokens,
        dtype_name,
        doc_boundary_mask,
        explicit_splits,
        dtype_max,
        vocab_size,
        bos_id,
        eos_id,
        pad_id,
        unk_id,
        {
            "max_seqs_per_shard": max_seqs_per_shard,
            "packer_params": packer_params,
        },
    )


def pack_validation_splits(
    tokenizer: Tokenizer,
    val_docs: Iterable[Document],
    output_dir: Path,
    config: dict[str, Any],
    *,
    workers: int = 1,
    progress_cb: ProgressCallback | None = None,
    val_doc_count: int | None = None,
) -> dict[str, Any]:
    """Pack validation documents into per-language `val_<split>.bin` and `.idx` files."""
    (
        tok_copy,
        plugin_name,
        seq_len,
        _shard_tokens,
        dtype_name,
        doc_boundary_mask,
        explicit_splits,
        dtype_max,
        vocab_size,
        bos_id,
        eos_id,
        pad_id,
        _unk_id,
        extra,
    ) = _prepare_packer_context(tokenizer, config, workers)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    packer_params = extra["packer_params"]
    max_seqs_per_shard = extra["max_seqs_per_shard"]

    val_packers: dict[str, SequencePacker] = {}
    val_writers: dict[str, _StreamingShardWriter] = {}
    val_unmatched_docs_by_split: dict[str, int] = defaultdict(int)
    warnings: list[str] = []

    def _get_val_split_handlers(split_name: str) -> tuple[SequencePacker, _StreamingShardWriter]:
        if split_name not in val_packers:
            val_packers[split_name] = PACKER_REGISTRY.create(plugin_name, **packer_params)
            val_writers[split_name] = _StreamingShardWriter(
                output_path,
                prefix=f"val_{split_name}",
                rollover=False,
                max_seqs_per_shard=max_seqs_per_shard,
                seq_len=seq_len,
                dtype_name=dtype_name,
                bos_id=bos_id,
                eos_id=eos_id,
                pad_id=pad_id,
                doc_boundary_mask=doc_boundary_mask,
                packer_name=plugin_name,
            )
        return val_packers[split_name], val_writers[split_name]

    val_token_stream = _iter_tokenized_docs(
        tok_copy,
        val_docs,
        vocab_size=vocab_size,
        dtype_max=dtype_max,
        workers=workers,
    )
    val_seen = 0
    try:
        for tdoc in val_token_stream:
            split_name = _map_lang_to_val_split(tdoc.lang)
            if explicit_splits is not None and split_name not in explicit_splits:
                val_unmatched_docs_by_split[split_name] += 1
                val_seen += 1
                continue
            v_packer, v_writer = _get_val_split_handlers(split_name)
            for packed_seq in v_packer.add(tdoc):
                v_writer.write(packed_seq)
            val_seen += 1
            if progress_cb is not None and (val_seen == 1 or (val_seen & 63) == 0):
                total_vtxt = f" / {val_doc_count:,}" if val_doc_count else ""
                progress_cb(
                    {
                        "phase": "pack_val",
                        "current": val_seen,
                        "total": val_doc_count,
                        "unit": "docs",
                        "message": f"Packing validation shards: {val_seen:,}{total_vtxt} docs…",
                    }
                )

        for split_name, v_packer in val_packers.items():
            v_writer = val_writers[split_name]
            for packed_seq in v_packer.flush():
                v_writer.write(packed_seq)
            v_writer.close()

        if progress_cb is not None:
            progress_cb(
                {
                    "phase": "pack_val",
                    "current": val_seen,
                    "total": val_doc_count if val_doc_count else val_seen,
                    "unit": "docs",
                    "message": (
                        f"Packed validation shards ({val_seen:,} docs across {len(val_writers)} split(s))"
                    ),
                    "_force": True,
                }
            )
    except Exception:
        for v_writer in val_writers.values():
            if v_writer._bin_file is not None:
                v_writer._bin_file.close()
                v_writer._bin_file = None
            if v_writer._idx_file is not None:
                v_writer._idx_file.close()
                v_writer._idx_file = None
        raise

    val_split_names = (
        list(explicit_splits) if explicit_splits is not None else sorted(val_writers.keys())
    )
    val_stats: dict[str, dict[str, Any]] = {}
    val_total_tokens = 0
    val_content_tokens = 0
    val_pad_tokens = 0
    val_total_seqs = 0

    for split_name in val_split_names:
        v_writer = val_writers.get(split_name)
        v_packer = val_packers.get(split_name)
        if v_writer is None or v_packer is None or v_writer.total_sequences == 0:
            warnings.append(f"Validation split {split_name!r} received 0 non-empty documents")
            val_stats[split_name] = {
                "file": f"val_{split_name}.bin",
                "idx_file": f"val_{split_name}.idx",
                "exists": False,
                "num_sequences": 0,
                "total_tokens": 0,
                "content_tokens": 0,
                "pad_tokens": 0,
                "utilization": 0.0,
                "num_docs": 0,
                "oversized_docs_split": 0,
            }
            continue
        split_total = v_writer.total_sequences * seq_len
        split_util = v_writer.total_content_tokens / split_total if split_total > 0 else 0.0
        val_total_seqs += v_writer.total_sequences
        val_total_tokens += split_total
        val_content_tokens += v_writer.total_content_tokens
        val_pad_tokens += v_writer.total_pad_tokens
        val_stats[split_name] = {
            "file": f"val_{split_name}.bin",
            "idx_file": f"val_{split_name}.idx",
            "exists": True,
            "num_sequences": int(v_writer.total_sequences),
            "total_tokens": int(split_total),
            "content_tokens": int(v_writer.total_content_tokens),
            "pad_tokens": int(v_writer.total_pad_tokens),
            "utilization": round(float(split_util), 6),
            "num_docs": int(v_packer.docs_packed),
            "oversized_docs_split": int(v_packer.oversized_docs_split),
            "bytes": int(v_writer.shards[0]["bytes"]) if v_writer.shards else 0,
        }

    return {
        "num_sequences": int(val_total_seqs),
        "total_tokens": int(val_total_tokens),
        "content_tokens": int(val_content_tokens),
        "pad_tokens": int(val_pad_tokens),
        "utilization": round(
            float(val_content_tokens / val_total_tokens) if val_total_tokens > 0 else 0.0, 6
        ),
        "splits": val_stats,
        "unmatched_docs_by_split": {
            k: int(v) for k, v in sorted(val_unmatched_docs_by_split.items())
        },
        "warnings": warnings,
    }


def pack_dataset(
    tokenizer: Tokenizer,
    train_docs: Iterable[Document],
    val_docs: Iterable[Document],
    output_dir: Path,
    config: dict[str, Any],
    curriculum: list[dict[str, Any]] | None = None,
    workers: int = 1,
    *,
    temp_dir: Path | None = None,
    progress_cb: ProgressCallback | None = None,
    train_doc_count: int | None = None,
    val_doc_count: int | None = None,
) -> dict[str, Any]:
    """Pack segregated train and validation streams into memmap uint16 shards and .idx files."""
    (
        tokenizer,
        plugin_name,
        seq_len,
        shard_tokens,
        dtype_name,
        doc_boundary_mask,
        _explicit_splits,
        dtype_max,
        vocab_size,
        bos_id,
        eos_id,
        pad_id,
        unk_id,
        extra,
    ) = _prepare_packer_context(tokenizer, config, workers)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    packer_params = extra["packer_params"]
    max_seqs_per_shard = extra["max_seqs_per_shard"]
    train_packer: SequencePacker = PACKER_REGISTRY.get(plugin_name)(**packer_params)

    # 1. Pack training stream (with optional multi-stage curriculum mixing).
    train_token_stream = _iter_tokenized_docs(
        tokenizer,
        train_docs,
        vocab_size=vocab_size,
        dtype_max=dtype_max,
        workers=workers,
    )
    curriculum_stats: dict[str, Any] | None = None
    docs_seen = 0
    with _StreamingShardWriter(
        output_path,
        prefix="shard",
        rollover=True,
        max_seqs_per_shard=max_seqs_per_shard,
        seq_len=seq_len,
        dtype_name=dtype_name,
        bos_id=bos_id,
        eos_id=eos_id,
        pad_id=pad_id,
        doc_boundary_mask=doc_boundary_mask,
        packer_name=plugin_name,
    ) as train_writer:

        def _emit_train_progress(*, force: bool = False) -> None:
            if progress_cb is None:
                return
            shard_num = len(train_writer.shards) + (1 if train_writer._cur_seqs else 0)
            total_txt = f" / {train_doc_count:,}" if train_doc_count else ""
            progress_cb(
                {
                    "phase": "pack_train",
                    "current": docs_seen,
                    "total": train_doc_count,
                    "unit": "docs",
                    "message": (
                        f"Packing train shards: {docs_seen:,}{total_txt} docs → "
                        f"{train_writer.total_sequences:,} seqs "
                        f"({train_writer.total_content_tokens:,} tok, {shard_num} shard(s))"
                    ),
                    "details": {
                        "sequences": train_writer.total_sequences,
                        "tokens": train_writer.total_content_tokens,
                        "shards": shard_num,
                    },
                    "_force": force,
                }
            )

        if curriculum:
            buf_cap = max(128 * seq_len, 262_144)
            spill_root = Path(temp_dir) if temp_dir is not None else output_path.parent
            spill_root.mkdir(parents=True, exist_ok=True)
            mixed_stream, curriculum_stats = _iter_curriculum_docs(
                train_token_stream,
                curriculum,
                train_packer,
                max_buffer_tokens_per_source=buf_cap,
                temp_dir=spill_root,
            )
            prev_stage: int | None = None
            for stage_idx, tdoc in mixed_stream:
                if prev_stage is not None and stage_idx != prev_stage:
                    # Flush packer at curriculum stage boundary so earlier-stage sequences
                    # strictly precede later-stage sequences in the emitted .bin shards.
                    for packed_seq in train_packer.flush():
                        train_writer.write(packed_seq)
                prev_stage = stage_idx
                for packed_seq in train_packer.add(tdoc):
                    train_writer.write(packed_seq)
                docs_seen += 1
                if docs_seen == 1 or (docs_seen & 63) == 0:
                    _emit_train_progress()
        else:
            for tdoc in train_token_stream:
                for packed_seq in train_packer.add(tdoc):
                    train_writer.write(packed_seq)
                docs_seen += 1
                if docs_seen == 1 or (docs_seen & 63) == 0:
                    _emit_train_progress()
        for packed_seq in train_packer.flush():
            train_writer.write(packed_seq)

    if progress_cb is not None:
        final_total = train_doc_count if (not curriculum and train_doc_count) else docs_seen
        progress_cb(
            {
                "phase": "pack_train",
                "current": docs_seen,
                "total": final_total,
                "unit": "docs",
                "message": (
                    f"Packed {train_writer.total_sequences:,} train sequences across "
                    f"{len(train_writer.shards)} shard(s) ({train_writer.total_content_tokens:,} tokens)"
                ),
                "details": {
                    "sequences": train_writer.total_sequences,
                    "tokens": train_writer.total_content_tokens,
                    "shards": len(train_writer.shards),
                },
                "_force": True,
            }
        )

    train_total_tokens = train_writer.total_sequences * seq_len
    train_utilization = (
        train_writer.total_content_tokens / train_total_tokens if train_total_tokens > 0 else 0.0
    )

    # 2. Pack validation stream into per-language validation shards (val_<split>.bin / .idx).
    val_summary = pack_validation_splits(
        tokenizer,
        val_docs,
        output_path,
        config,
        workers=workers,
        progress_cb=progress_cb,
        val_doc_count=val_doc_count,
    )
    warnings: list[str] = []
    if curriculum_stats and curriculum_stats.get("warnings"):
        warnings.extend(curriculum_stats["warnings"])
    warnings.extend(val_summary.pop("warnings", []))

    overall_total_tokens = train_total_tokens + val_summary["total_tokens"]
    overall_content_tokens = train_writer.total_content_tokens + val_summary["content_tokens"]
    overall_utilization = (
        overall_content_tokens / overall_total_tokens if overall_total_tokens > 0 else 0.0
    )

    return {
        "plugin": plugin_name,
        "resolved_params": packer_params,
        "idx_format": IDX_FORMAT_VERSION,
        "seq_len": int(seq_len),
        "shard_tokens": int(shard_tokens),
        "max_seqs_per_shard": int(max_seqs_per_shard),
        "dtype": dtype_name,
        "doc_boundary_mask": bool(doc_boundary_mask),
        "workers": int(workers),
        "special_token_ids": {
            "bos": int(bos_id),
            "eos": int(eos_id),
            "pad": int(pad_id),
            "unk": int(unk_id),
        },
        "utilization": round(float(train_utilization), 6),
        "overall_utilization": round(float(overall_utilization), 6),
        "train": {
            "num_shards": len(train_writer.shards),
            "num_sequences": int(train_writer.total_sequences),
            "total_tokens": int(train_total_tokens),
            "content_tokens": int(train_writer.total_content_tokens),
            "pad_tokens": int(train_writer.total_pad_tokens),
            "utilization": round(float(train_utilization), 6),
            "padding_waste_pct": round(
                float((train_writer.total_pad_tokens / train_total_tokens) * 100.0)
                if train_total_tokens > 0
                else 0.0,
                6,
            ),
            "docs_packed": int(train_packer.docs_packed),
            "empty_docs_skipped": int(train_packer.empty_docs_skipped),
            "oversized_docs_split": int(train_packer.oversized_docs_split),
            "oversized_chunks_created": int(train_packer.oversized_chunks_created),
            "segments_packed": int(train_packer.segments_packed),
            "shards": train_writer.shards,
        },
        "val": val_summary,
        "curriculum": curriculum_stats,
        "warnings": warnings,
    }
