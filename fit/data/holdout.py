"""Deterministic leak-free holdout, canonical Unicode fingerprinting, and validation bindings."""

from __future__ import annotations

import hashlib
import heapq
import json
import mmap
import re
import sqlite3
import struct
import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass, field
from functools import total_ordering
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, BinaryIO, Self

from fit.core.lineage import canonical, sha256
from fit.core.progress import ProgressCallback
from fit.data.records import Document

HOLDOUT_CANONICAL_VERSION = "fit.holdout.canonical.v1"
HOLDOUT_FILTER_FILENAME = "holdout_filter.bin"
VALIDATION_BINDING_FILENAME = "validation_binding.json"
VALIDATION_BINDING_VERSION = "fit.validation_binding.v1"

_FILTER_MAGIC = b"FITHOLD1"
_FILTER_VERSION = 1
_FILTER_HEADER = struct.Struct("<8sIIQQ")
_DIGEST_SIZE = 32
_MAX_RANK = b"\xff" * _DIGEST_SIZE
_CANONICAL_DIGEST_PREFIX = f"{HOLDOUT_CANONICAL_VERSION}\0".encode()

_NEWLINE_RE = re.compile(r"\r\n?")
_ZW_BOM_RE = re.compile(r"[\u200B\u200C\u200D\u2060\uFEFF]")
_DECOMPOSED_SARA_AM_TONE_RE = re.compile(r"\u0E4D([\u0E48-\u0E4B])\u0E32")
_TONE_DECOMPOSED_SARA_AM_RE = re.compile(r"([\u0E48-\u0E4B])\u0E4D\u0E32")
_DECOMPOSED_SARA_AM_RE = re.compile(r"\u0E4D\u0E32")
_SARA_AM_TONE_RE = re.compile(r"\u0E33([\u0E48-\u0E4B])")
_TONE_BEFORE_VOWEL_RE = re.compile(r"([\u0E48-\u0E4C])([\u0E31\u0E34-\u0E3A\u0E47])")


def read_documents(file: Path) -> Iterator[Document]:
    with file.open("rb") as stream:
        for line in stream:
            yield Document(**json.loads(line))


def canonicalize_text(text: str) -> str:
    """Return canonical Unicode form for leak-free duplicate & holdout matching.

    Normalizes line endings (CRLF/CR -> LF), strips invisible zero-width/BOM noise,
    applies Unicode NFC composition, normalizes Thai decomposed SARA AM and
    tone-mark/vowel ordering variants, and trims leading/trailing whitespace.
    """
    if not text:
        return ""
    if text.isascii():
        if "\r" in text:
            text = _NEWLINE_RE.sub("\n", text)
        return text.strip()

    if "\r" in text:
        text = _NEWLINE_RE.sub("\n", text)
    text = _ZW_BOM_RE.sub("", text)
    text = unicodedata.normalize("NFC", text)
    if any("\u0e00" <= ch <= "\u0e7f" for ch in text):
        text = _DECOMPOSED_SARA_AM_TONE_RE.sub("\\1\u0e33", text)
        text = _TONE_DECOMPOSED_SARA_AM_RE.sub("\\1\u0e33", text)
        text = _DECOMPOSED_SARA_AM_RE.sub("\u0e33", text)
        text = _SARA_AM_TONE_RE.sub("\\1\u0e33", text)
        for _ in range(2):
            text, n = _TONE_BEFORE_VOWEL_RE.subn(r"\2\1", text)
            if n == 0:
                break
    return text.strip()


def canonical_text_digest(text: str) -> bytes:
    """Return deterministic 32-byte SHA-256 digest of the canonical Unicode text."""
    return hashlib.sha256(
        _CANONICAL_DIGEST_PREFIX + canonicalize_text(text).encode("utf-8")
    ).digest()


def holdout_rank(text: str, seed: int) -> bytes:
    """Return deterministic 32-byte seed-keyed rank over canonical Unicode text."""
    return hashlib.sha256(
        f"{int(seed)}\0".encode() + canonicalize_text(text).encode("utf-8")
    ).digest()


def normalize_stateless_cleaners(
    cleaners: Sequence[Any],
    *,
    routed: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Resolve enabled stateless cleaners with full plugin defaults; drop stateful cleaners."""
    from fit.config.schema import CleanerStepConfig
    from fit.core.registry import CLEANER_REGISTRY, load_plugins

    load_plugins()
    normalized: list[dict[str, Any]] = []
    skipped: set[str] = set()

    for raw_item in cleaners:
        if isinstance(raw_item, str):
            step = CleanerStepConfig.model_validate({"name": raw_item})
        elif hasattr(raw_item, "model_dump") and callable(raw_item.model_dump):
            step = CleanerStepConfig.model_validate(raw_item.model_dump(mode="python"))
        elif isinstance(raw_item, dict):
            step = CleanerStepConfig.model_validate(raw_item)
        else:
            raise TypeError(f"Unsupported cleaner step spec: {type(raw_item).__name__}")

        if step.name == "minhash_lsh":
            if step.enabled:
                skipped.add("minhash_lsh")
            continue
        if not step.enabled:
            continue

        params = CLEANER_REGISTRY.validate(step.name, **step.params())
        if step.name == "lid_router":
            if routed:
                raise ValueError("lid_router cannot route to itself")
            routes_out: dict[str, list[dict[str, Any]]] = {}
            for lang_key, sub_steps in sorted((params.get("routes") or {}).items()):
                sub_norm, sub_skip = normalize_stateless_cleaners(sub_steps, routed=True)
                routes_out[str(lang_key)] = sub_norm
                skipped.update(sub_skip)
            params["routes"] = routes_out
        normalized.append({"name": step.name, "enabled": True, **params})

    return normalized, sorted(skipped)


def cleaner_pipeline_fingerprint(cleaners: Sequence[Any], language_preset: str) -> str:
    """Compute a deterministic SHA-256 fingerprint of the effective stateless cleaner pipeline."""
    normalized, _ = normalize_stateless_cleaners(cleaners)
    payload = {
        "version": 1,
        "language_preset": str(language_preset),
        "cleaners": normalized,
    }
    return hashlib.sha256(canonical(payload)).hexdigest()


def write_holdout_filter_from_sorted(
    path: Path,
    cleaned_sorted: Iterable[bytes],
    cleaned_count: int,
    raw_sorted: Iterable[bytes] = (),
    raw_count: int = 0,
) -> dict[str, Any]:
    """Write a bit-exact sorted binary holdout filter file in O(1) RAM."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = _FILTER_HEADER.pack(
        _FILTER_MAGIC,
        _FILTER_VERSION,
        0,
        int(cleaned_count),
        int(raw_count),
    )
    actual_cleaned = 0
    actual_raw = 0
    with path.open("wb") as fh:
        fh.write(header)
        prev: bytes | None = None
        for digest in cleaned_sorted:
            if len(digest) != _DIGEST_SIZE:
                raise ValueError(f"Expected {_DIGEST_SIZE}-byte digest, got {len(digest)}")
            if prev is not None and digest <= prev:
                raise ValueError("cleaned_sorted digests must be strictly ascending and unique")
            fh.write(digest)
            prev = digest
            actual_cleaned += 1

        prev = None
        for digest in raw_sorted:
            if len(digest) != _DIGEST_SIZE:
                raise ValueError(f"Expected {_DIGEST_SIZE}-byte digest, got {len(digest)}")
            if prev is not None and digest <= prev:
                raise ValueError("raw_sorted digests must be strictly ascending and unique")
            fh.write(digest)
            prev = digest
            actual_raw += 1

    if actual_cleaned != cleaned_count or actual_raw != raw_count:
        raise ValueError(
            f"Digest count mismatch while writing {path}: "
            f"expected ({cleaned_count}, {raw_count}), wrote ({actual_cleaned}, {actual_raw})"
        )
    return {
        "file": path.name,
        "cleaned_digests": actual_cleaned,
        "raw_digests": actual_raw,
        "total_digests": actual_cleaned + actual_raw,
        "bytes": int(path.stat().st_size),
        "sha256": sha256(path),
    }


def write_holdout_filter(
    path: Path,
    cleaned_digests: Iterable[bytes],
    raw_digests: Iterable[bytes] = (),
) -> dict[str, Any]:
    """Deduplicate, sort, and write a deterministic binary holdout filter file."""
    cleaned_sorted = sorted(set(cleaned_digests))
    raw_sorted = sorted(set(raw_digests))
    return write_holdout_filter_from_sorted(
        path,
        cleaned_sorted,
        len(cleaned_sorted),
        raw_sorted,
        len(raw_sorted),
    )


def _iter_merged_unique_sorted(iterables: Sequence[Iterable[bytes]]) -> Iterator[bytes]:
    """Stream deduplicated strictly ascending bytes from sorted iterables in O(K) RAM."""
    prev: bytes | None = None
    for item in heapq.merge(*iterables):
        if item != prev:
            yield item
            prev = item


def merge_holdout_filters(
    output_path: Path,
    filters: Sequence[HoldoutFilter],
    *,
    extra_cleaned: Iterable[bytes] = (),
    extra_raw: Iterable[bytes] = (),
) -> dict[str, Any]:
    """Merge multiple HoldoutFilters + optional sorted/unsorted extra digests into one file."""
    extra_cleaned_sorted = sorted(set(extra_cleaned))
    extra_raw_sorted = sorted(set(extra_raw))

    cleaned_sources: list[Iterable[bytes]] = [f.iter_cleaned_digests() for f in filters]
    if extra_cleaned_sorted:
        cleaned_sources.append(extra_cleaned_sorted)
    raw_sources: list[Iterable[bytes]] = [f.iter_raw_digests() for f in filters]
    if extra_raw_sorted:
        raw_sources.append(extra_raw_sorted)

    cleaned_count = sum(1 for _ in _iter_merged_unique_sorted(cleaned_sources))
    raw_count = sum(1 for _ in _iter_merged_unique_sorted(raw_sources))

    cleaned_sources_2: list[Iterable[bytes]] = [f.iter_cleaned_digests() for f in filters]
    if extra_cleaned_sorted:
        cleaned_sources_2.append(extra_cleaned_sorted)
    raw_sources_2: list[Iterable[bytes]] = [f.iter_raw_digests() for f in filters]
    if extra_raw_sorted:
        raw_sources_2.append(extra_raw_sorted)

    return write_holdout_filter_from_sorted(
        output_path,
        _iter_merged_unique_sorted(cleaned_sources_2),
        cleaned_count,
        _iter_merged_unique_sorted(raw_sources_2),
        raw_count,
    )


class HoldoutFilter:
    """Bounded-memory reader for `holdout_filter.bin` supporting O(1) small-set or O(log N) mmap."""

    DEFAULT_IN_MEMORY_LIMIT = 65_536

    def __init__(self, path: Path, *, in_memory_limit: int = DEFAULT_IN_MEMORY_LIMIT) -> None:
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"Holdout exclusion filter not found: {self.path}")

        file_size = self.path.stat().st_size
        if file_size < _FILTER_HEADER.size:
            raise ValueError(f"Corrupted holdout filter (truncated header): {self.path}")

        with self.path.open("rb") as fh:
            magic, version, _flags, cleaned_count, raw_count = _FILTER_HEADER.unpack(
                fh.read(_FILTER_HEADER.size)
            )
            if magic != _FILTER_MAGIC or version != _FILTER_VERSION:
                raise ValueError(
                    f"Unsupported holdout filter format in {self.path}: "
                    f"magic={magic!r}, version={version}"
                )
            expected_size = _FILTER_HEADER.size + (cleaned_count + raw_count) * _DIGEST_SIZE
            if file_size != expected_size:
                raise ValueError(
                    f"Corrupted holdout filter {self.path}: expected {expected_size} bytes, "
                    f"found {file_size}"
                )

        self.cleaned_count = int(cleaned_count)
        self.raw_count = int(raw_count)
        self.total_count = self.cleaned_count + self.raw_count
        self.sha256 = sha256(self.path)
        self._cleaned_offset = _FILTER_HEADER.size
        self._raw_offset = self._cleaned_offset + self.cleaned_count * _DIGEST_SIZE

        self._cleaned_set: frozenset[bytes] | None = None
        self._raw_set: frozenset[bytes] | None = None
        self._fh: BinaryIO | None = None
        self._mm: mmap.mmap | None = None
        self._closed = False

        if self.total_count <= max(0, int(in_memory_limit)):
            with self.path.open("rb") as fh:
                fh.seek(self._cleaned_offset)
                c_blob = fh.read(self.cleaned_count * _DIGEST_SIZE)
                r_blob = fh.read(self.raw_count * _DIGEST_SIZE)
            self._cleaned_set = frozenset(
                c_blob[i : i + _DIGEST_SIZE] for i in range(0, len(c_blob), _DIGEST_SIZE)
            )
            self._raw_set = frozenset(
                r_blob[i : i + _DIGEST_SIZE] for i in range(0, len(r_blob), _DIGEST_SIZE)
            )
        elif file_size > 0:
            self._fh = self.path.open("rb")
            self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)

    @property
    def uses_mmap(self) -> bool:
        return self._mm is not None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _bisect_section(self, offset: int, count: int, target: bytes) -> bool:
        if count <= 0:
            return False
        assert self._mm is not None
        lo = 0
        hi = count - 1
        mm = self._mm
        while lo <= hi:
            mid = (lo + hi) >> 1
            pos = offset + mid * _DIGEST_SIZE
            val = mm[pos : pos + _DIGEST_SIZE]
            if val == target:
                return True
            if val < target:
                lo = mid + 1
            else:
                hi = mid - 1
        return False

    def contains_cleaned_digest(self, digest: bytes) -> bool:
        if self._cleaned_set is not None:
            return digest in self._cleaned_set
        return self._bisect_section(self._cleaned_offset, self.cleaned_count, digest)

    def contains_raw_digest(self, digest: bytes) -> bool:
        if self._raw_set is not None:
            return digest in self._raw_set
        return self._bisect_section(self._raw_offset, self.raw_count, digest)

    def contains_any_digest(self, digest: bytes) -> bool:
        return self.contains_cleaned_digest(digest) or self.contains_raw_digest(digest)

    def is_cleaned_excluded(self, text: str) -> bool:
        return self.contains_any_digest(canonical_text_digest(text))

    def is_raw_excluded(self, text: str) -> bool:
        return self.contains_any_digest(canonical_text_digest(text))

    def iter_cleaned_digests(self) -> Iterator[bytes]:
        with self.path.open("rb") as fh:
            fh.seek(self._cleaned_offset)
            for _ in range(self.cleaned_count):
                yield fh.read(_DIGEST_SIZE)

    def iter_raw_digests(self) -> Iterator[bytes]:
        with self.path.open("rb") as fh:
            fh.seek(self._raw_offset)
            for _ in range(self.raw_count):
                yield fh.read(_DIGEST_SIZE)


class CompositeHoldoutFilter:
    """Union of one or more HoldoutFilters (e.g., active + continued-training parent filters)."""

    def __init__(self, filters: Sequence[HoldoutFilter], *, owns_filters: bool = True) -> None:
        self._filters = list(filters)
        self._owns_filters = owns_filters

    @property
    def filters(self) -> list[HoldoutFilter]:
        return list(self._filters)

    @property
    def cleaned_count(self) -> int:
        return sum(f.cleaned_count for f in self._filters)

    @property
    def raw_count(self) -> int:
        return sum(f.raw_count for f in self._filters)

    @property
    def sha256s(self) -> list[str]:
        return [f.sha256 for f in self._filters]

    def contains_cleaned_digest(self, digest: bytes) -> bool:
        return any(f.contains_cleaned_digest(digest) for f in self._filters)

    def contains_raw_digest(self, digest: bytes) -> bool:
        return any(f.contains_raw_digest(digest) for f in self._filters)

    def contains_any_digest(self, digest: bytes) -> bool:
        return any(f.contains_any_digest(digest) for f in self._filters)

    def is_cleaned_excluded(self, text: str) -> bool:
        digest = canonical_text_digest(text)
        return self.contains_any_digest(digest)

    def is_raw_excluded(self, text: str) -> bool:
        digest = canonical_text_digest(text)
        return self.contains_any_digest(digest)

    def close(self) -> None:
        if self._owns_filters:
            for f in self._filters:
                f.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


@dataclass(frozen=True)
class VerifiedValidationBinding:
    val_dir: Path
    binding_path: Path
    binding_sha256: str
    filter_path: Path
    filter_sha256: str
    tokenizer_sha256: str
    cleaner_fingerprint: str
    mode: str
    val_shards: dict[str, str]
    metadata: dict[str, Any]

    def to_checkpoint_dict(self, project_dir: Path | None = None) -> dict[str, Any]:
        def _rel(p: Path) -> str:
            resolved = p.resolve()
            if project_dir is not None:
                root = project_dir.resolve()
                if resolved.is_relative_to(root):
                    return resolved.relative_to(root).as_posix()
            return str(resolved)

        return {
            "format": VALIDATION_BINDING_VERSION,
            "mode": self.mode,
            "binding_sha256": self.binding_sha256,
            "val_dir": _rel(self.val_dir),
            "tokenizer_sha256": self.tokenizer_sha256,
            "holdout_filter_sha256": self.filter_sha256,
            "holdout_filter_path": _rel(self.filter_path),
            "cleaner_fingerprint": self.cleaner_fingerprint,
            "val_shards": dict(self.val_shards),
        }


def write_validation_binding(
    folder: Path,
    *,
    mode: str,
    seed: int,
    language_preset: str,
    cleaners: Sequence[Any],
    tokenizer_path: Path,
    holdout_filter_path: Path,
    val_splits: Sequence[str],
    val_doc_count: int,
    tokenizer_artifact_id: str | None = None,
    clean_artifact_id: str | None = None,
    parent_holdout_filter_sha256s: Sequence[str] = (),
) -> tuple[Path, dict[str, Any]]:
    """Write a content-verifiable validation binding manifest into `folder`."""
    folder = Path(folder)
    val_shards: dict[str, str] = {}
    for file in sorted(folder.glob("val_*.bin")):
        val_shards[file.name] = sha256(file)
        idx_file = file.with_suffix(".idx")
        if idx_file.is_file():
            val_shards[idx_file.name] = sha256(idx_file)

    with HoldoutFilter(holdout_filter_path) as hf:
        cleaned_cnt = hf.cleaned_count
        raw_cnt = hf.raw_count
        filter_digest = hf.sha256

    _, skipped_stateful = normalize_stateless_cleaners(cleaners)
    cleaner_fp = cleaner_pipeline_fingerprint(cleaners, language_preset)
    tok_digest = sha256(Path(tokenizer_path))

    payload: dict[str, Any] = {
        "format": VALIDATION_BINDING_VERSION,
        "mode": str(mode),
        "canonical_version": HOLDOUT_CANONICAL_VERSION,
        "seed": int(seed),
        "language_preset": str(language_preset),
        "cleaner_fingerprint": cleaner_fp,
        "skipped_stateful_cleaners": skipped_stateful,
        "tokenizer_sha256": tok_digest,
        "tokenizer_artifact_id": tokenizer_artifact_id,
        "clean_artifact_id": clean_artifact_id,
        "holdout_filter_file": holdout_filter_path.name,
        "holdout_filter_sha256": filter_digest,
        "holdout_counts": {
            "cleaned_digests": cleaned_cnt,
            "raw_digests": raw_cnt,
            "val_docs": int(val_doc_count),
        },
        "val_splits": list(val_splits),
        "validation_shards": val_shards,
        "parent_holdout_filter_sha256s": sorted(set(parent_holdout_filter_sha256s)),
    }
    binding_path = folder / VALIDATION_BINDING_FILENAME
    binding_path.write_bytes(canonical(payload))
    return binding_path, payload


def verify_validation_binding(
    val_dir: Path,
    *,
    tokenizer_path: Path,
    cleaners: Sequence[Any] | None = None,
    language_preset: str | None = None,
    require_binding: bool = True,
    require_cleaner_match: bool = False,
    data_mode: str = "streaming_parquet",
) -> VerifiedValidationBinding | None:
    """Verify validation shards, tokenizer, holdout filter, and cleaner pipeline binding.

    Fails closed when legacy unsafe direct validation is detected or any artifact mismatches.
    """
    val_dir = Path(val_dir).resolve()
    tok_path = Path(tokenizer_path).resolve()
    if not tok_path.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")
    actual_tok_sha = sha256(tok_path)

    binding_path = val_dir / VALIDATION_BINDING_FILENAME
    if not binding_path.is_file():
        if require_binding:
            raise ValueError(
                f"Unsafe legacy direct validation detected in {val_dir}: missing "
                f"{VALIDATION_BINDING_FILENAME} and {HOLDOUT_FILTER_FILENAME}. "
                "Legacy streaming or packed validation shards cannot guarantee that held-out "
                "validation documents are excluded from direct Parquet streaming training, "
                "which causes validation contamination and misleading val_bpb. "
                "Rebuild leak-free tokenizer, validation, and exclusion artifacts with "
                "prepare(until='tokenizer_streaming') (Data & Parquet Lab -> Direct Streaming) "
                "or prepare(until='pack')."
            )
        # Packed mode legacy compatibility: if this is a pipeline pack artifact with manifest.json,
        # still fail closed on tokenizer mismatch.
        manifest_path = val_dir / "manifest.json"
        if manifest_path.is_file():
            try:
                spec = json.loads(manifest_path.read_text(encoding="utf-8"))
                inputs = spec.get("inputs") or {}
                expected_tok_digests = {
                    str(digest)
                    for key, digest in inputs.items()
                    if Path(str(key)).name == "tokenizer.json"
                }
                if expected_tok_digests and actual_tok_sha not in expected_tok_digests:
                    raise ValueError(
                        f"Tokenizer mismatch for packed artifact {val_dir}: expected tokenizer "
                        f"SHA-256 in {sorted(d[:12] for d in expected_tok_digests)}, got "
                        f"{actual_tok_sha[:12]} ({tok_path}). Use the tokenizer bound to this pack "
                        "or re-run prepare(until='pack')."
                    )
            except (OSError, json.JSONDecodeError):
                pass
        return None

    try:
        spec = json.loads(binding_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Corrupted {VALIDATION_BINDING_FILENAME} in {val_dir}: {exc}. "
            "Rebuild validation artifacts via prepare."
        ) from exc

    if spec.get("format") != VALIDATION_BINDING_VERSION:
        raise ValueError(
            f"Unsupported validation binding format {spec.get('format')!r} in {binding_path}. "
            "Rebuild validation artifacts via prepare."
        )
    if spec.get("canonical_version") != HOLDOUT_CANONICAL_VERSION:
        raise ValueError(
            f"Unsupported holdout canonicalization version {spec.get('canonical_version')!r} "
            f"in {binding_path}. Rebuild validation artifacts via prepare."
        )

    expected_tok_sha = str(spec.get("tokenizer_sha256") or "")
    if not expected_tok_sha or actual_tok_sha != expected_tok_sha:
        raise ValueError(
            f"Tokenizer/validation binding mismatch in {val_dir}: validation shards were built "
            f"with tokenizer SHA-256 {expected_tok_sha[:12]!r}, but training received "
            f"{tok_path} ({actual_tok_sha[:12]!r}). Use the matching tokenizer or rebuild with "
            f"prepare(until={'tokenizer_streaming' if data_mode == 'streaming_parquet' else 'pack'})."
        )

    filter_name = str(spec.get("holdout_filter_file") or HOLDOUT_FILTER_FILENAME)
    filter_path = (val_dir / filter_name).resolve()
    if not filter_path.is_file():
        raise ValueError(
            f"Missing bound holdout exclusion artifact {filter_path} referenced by {binding_path}. "
            "Rebuild validation artifacts via prepare(until='tokenizer_streaming') or prepare(until='pack')."
        )
    expected_filter_sha = str(spec.get("holdout_filter_sha256") or "")
    actual_filter_sha = sha256(filter_path)
    if not expected_filter_sha or actual_filter_sha != expected_filter_sha:
        raise ValueError(
            f"Holdout exclusion filter digest mismatch for {filter_path}: "
            f"expected {expected_filter_sha[:12]!r}, got {actual_filter_sha[:12]!r}. "
            "Artifact may be corrupted or tampered; rebuild via prepare."
        )

    with HoldoutFilter(filter_path) as hf:
        filter_cleaned_count = hf.cleaned_count

    expected_shards: dict[str, str] = {
        str(k): str(v) for k, v in (spec.get("validation_shards") or {}).items()
    }
    actual_val_bins = sorted(p.name for p in val_dir.glob("val_*.bin"))
    expected_val_bins = sorted(k for k in expected_shards if k.endswith(".bin"))
    if actual_val_bins != expected_val_bins:
        raise ValueError(
            f"Validation shard set in {val_dir} changed: expected {expected_val_bins}, "
            f"found {actual_val_bins}. Rebuild validation artifacts via prepare."
        )
    for fname, expected_digest in expected_shards.items():
        fpath = val_dir / fname
        if not fpath.is_file():
            raise ValueError(
                f"Missing bound validation shard {fpath}. Rebuild validation artifacts via prepare."
            )
        if sha256(fpath) != expected_digest:
            raise ValueError(
                f"Validation shard digest mismatch for {fpath}. "
                "Artifact may be corrupted or modified; rebuild via prepare."
            )

    if actual_val_bins and filter_cleaned_count <= 0:
        raise ValueError(
            f"Invalid holdout exclusion filter {filter_path}: validation shards exist "
            f"({actual_val_bins}) but holdout filter contains 0 excluded digests. "
            "Rebuild validation artifacts via prepare."
        )

    expected_cleaner_fp = str(spec.get("cleaner_fingerprint") or "")
    if require_cleaner_match:
        if cleaners is None or language_preset is None:
            raise ValueError(
                "Streaming validation binding verification requires cleaners and language_preset"
            )
        actual_cleaner_fp = cleaner_pipeline_fingerprint(cleaners, language_preset)
        if not expected_cleaner_fp or actual_cleaner_fp != expected_cleaner_fp:
            raise ValueError(
                f"Streaming cleaner pipeline mismatch against validation binding in {val_dir}: "
                f"validation artifacts were built with stateless cleaner fingerprint "
                f"{expected_cleaner_fp[:12]!r} (language={spec.get('language_preset')!r}), "
                f"but the current streaming training config produces {actual_cleaner_fp[:12]!r} "
                f"(language={language_preset!r}). Differing cleaners or bypassing cleaners can "
                "allow held-out validation text to evade cleaned-text filtering and invalidate "
                "val_bpb. Restore matching data.cleaners/presets.language or rebuild with "
                "prepare(until='tokenizer_streaming')."
            )

    return VerifiedValidationBinding(
        val_dir=val_dir,
        binding_path=binding_path,
        binding_sha256=sha256(binding_path),
        filter_path=filter_path,
        filter_sha256=actual_filter_sha,
        tokenizer_sha256=actual_tok_sha,
        cleaner_fingerprint=expected_cleaner_fp,
        mode=str(spec.get("mode") or ""),
        val_shards=expected_shards,
        metadata=spec,
    )


def resolve_checkpoint_holdout_filter(
    checkpoint_dir: Path,
    *,
    project_dir: Path | None = None,
) -> tuple[Path | None, dict[str, Any] | None]:
    """Read and verify any bound holdout filter recorded in a checkpoint's trainer_state.json."""
    ckpt = Path(checkpoint_dir).resolve()
    state_path = ckpt / "trainer_state.json"
    if not state_path.is_file():
        return None, None
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, None
    binding = state.get("validation_binding")
    if not isinstance(binding, dict):
        return None, None

    raw_filter = binding.get("holdout_filter_path")
    if not raw_filter:
        return None, binding
    filter_path = Path(str(raw_filter))
    if not filter_path.is_absolute():
        search_roots: list[Path] = []
        # Prefer the checkpoint's own owning project directory (handles cross-project CPT).
        for parent in ckpt.parents:
            if (parent / "fit.yaml").is_file() or (parent / "fit.db").is_file():
                search_roots.append(parent)
                break
        if project_dir is not None:
            proj_resolved = Path(project_dir).resolve()
            if proj_resolved not in search_roots:
                search_roots.append(proj_resolved)
        search_roots.append(ckpt)

        resolved_candidate: Path | None = None
        for base in search_roots:
            cand = (base / filter_path).resolve()
            if cand.is_file():
                resolved_candidate = cand
                break
        filter_path = (
            resolved_candidate
            if resolved_candidate is not None
            else ((search_roots[0] / filter_path).resolve())
        )
    if not filter_path.is_file():
        raise FileNotFoundError(
            f"Parent checkpoint {ckpt} references holdout exclusion filter {filter_path}, "
            "which no longer exists on disk. Restore the artifact or rebuild validation splits."
        )
    expected_sha = str(binding.get("holdout_filter_sha256") or "")
    actual_sha = sha256(filter_path)
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(
            f"Holdout exclusion filter {filter_path} referenced by parent checkpoint {ckpt} "
            f"failed SHA-256 verification (expected {expected_sha[:12]}, got {actual_sha[:12]})."
        )
    return filter_path, binding


@total_ordering
class _RevBytes:
    """Invert byte ordering so Python's min-heap acts as a max-heap on rank digests."""

    __slots__ = ("value",)

    def __init__(self, value: bytes) -> None:
        self.value = value

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _RevBytes):
            return NotImplemented
        return self.value == other.value

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, _RevBytes):
            return NotImplemented
        return self.value > other.value


@dataclass(slots=True)
class _HeldEntry:
    rank: bytes
    c_digest: bytes
    doc: Document
    text_bytes: int
    raw_digests: set[bytes] = field(default_factory=set)


class StreamingHoldoutSelector:
    """Single-pass bounded-memory holdout selector with provably zero duplicate leakage.

    Invariant: for each split, a monotonically non-increasing `rank_cutoff` is maintained.
    Whenever any distinct canonical document is evicted from the split's bounded holdout
    buffer or rejected due to size/cutoff, `rank_cutoff` is lowered to `<= evicted.rank`
    and the evicted document is yielded to training. Because `rank(canonical(text), seed)`
    is deterministic, no canonical text that is ever yielded to training can later enter
    or remain in the final held-out validation set.
    """

    def __init__(
        self,
        val_splits: Sequence[str],
        *,
        val_holdout_mb: float,
        seed: int,
        max_holdout_fraction: float = 0.10,
        max_per_split_mb: float = 20.0,
        extra_exclude_filter: HoldoutFilter | CompositeHoldoutFilter | None = None,
    ) -> None:
        self.target_splits: list[str] = list(dict.fromkeys(str(s) for s in val_splits))
        self.seed = int(seed)
        self.max_holdout_fraction = float(max_holdout_fraction)
        self._requested_bytes = (
            max(1, int(float(val_holdout_mb) * 1024 * 1024)) if val_holdout_mb > 0 else 0
        )
        self._cap_bytes = (
            min(self._requested_bytes, max(1, int(float(max_per_split_mb) * 1024 * 1024)))
            if self._requested_bytes > 0
            else 0
        )
        self._extra_exclude_filter = extra_exclude_filter

        self._heaps: dict[str, list[tuple[_RevBytes, int, bytes]]] = {
            s: [] for s in self.target_splits
        }
        self._entries: dict[str, dict[bytes, _HeldEntry]] = {s: {} for s in self.target_splits}
        self._heap_bytes: dict[str, int] = {s: 0 for s in self.target_splits}
        self._rank_cutoff: dict[str, bytes] = {s: _MAX_RANK for s in self.target_splits}
        self._total_bytes: dict[str, int] = {s: 0 for s in self.target_splits}
        self._total_docs: dict[str, int] = {s: 0 for s in self.target_splits}
        self._train_yielded: dict[str, int] = {s: 0 for s in self.target_splits}
        self._global_cd_to_split: dict[bytes, str] = {}
        self._seq_counter = 0

        self.excluded_by_parent = 0
        self.val_docs: list[Document] = []
        self.held_cleaned_digests: set[bytes] = set()
        self.held_raw_digests: set[bytes] = set()
        self.split_stats: dict[str, dict[str, Any]] = {}
        self.val_bytes = 0
        self._finalized = False

    def _pop_worst(self, split: str) -> _HeldEntry:
        heap = self._heaps[split]
        entries = self._entries[split]
        while heap:
            _rev, _order, cd = heapq.heappop(heap)
            entry = entries.pop(cd, None)
            if entry is not None:
                self._global_cd_to_split.pop(cd, None)
                self._heap_bytes[split] -= entry.text_bytes
                return entry
        raise RuntimeError(f"Empty holdout heap for split {split!r}")

    def process(self, doc: Document, raw_text: str | None = None) -> Iterator[Document]:
        """Consume one cleaned document and yield 0 or more guaranteed-non-val documents."""
        if self._finalized:
            raise RuntimeError("StreamingHoldoutSelector has already been finalized")

        c_digest = canonical_text_digest(doc.text)
        r_digest = canonical_text_digest(raw_text) if raw_text is not None else None

        if self._extra_exclude_filter is not None and (
            self._extra_exclude_filter.contains_any_digest(c_digest)
            or (r_digest is not None and self._extra_exclude_filter.contains_any_digest(r_digest))
        ):
            self.excluded_by_parent += 1
            return

        split = "code_switch" if doc.lang == "mixed" else doc.lang
        text_bytes = len(doc.text.encode("utf-8"))

        existing_split = self._global_cd_to_split.get(c_digest)
        if existing_split is not None:
            entry = self._entries[existing_split][c_digest]
            if r_digest is not None and len(entry.raw_digests) < 16:
                entry.raw_digests.add(r_digest)
            if split in self._total_bytes:
                self._total_bytes[split] += text_bytes
                self._total_docs[split] += 1
            return

        if split not in self._entries or self._cap_bytes <= 0:
            yield doc
            return

        self._total_bytes[split] += text_bytes
        self._total_docs[split] += 1
        rank = holdout_rank(doc.text, self.seed)

        if text_bytes > self._cap_bytes or rank >= self._rank_cutoff[split]:
            self._train_yielded[split] += 1
            yield doc
            return

        entry = _HeldEntry(
            rank=rank,
            c_digest=c_digest,
            doc=doc,
            text_bytes=text_bytes,
            raw_digests={r_digest} if r_digest is not None else set(),
        )
        self._entries[split][c_digest] = entry
        self._global_cd_to_split[c_digest] = split
        self._heap_bytes[split] += text_bytes
        self._seq_counter += 1
        heapq.heappush(self._heaps[split], (_RevBytes(rank), self._seq_counter, c_digest))

        while self._heap_bytes[split] > self._cap_bytes and self._entries[split]:
            evicted = self._pop_worst(split)
            self._rank_cutoff[split] = min(self._rank_cutoff[split], evicted.rank)
            self._train_yielded[split] += 1
            yield evicted.doc

    def finalize(self) -> Iterator[Document]:
        """Finalize holdout selection and yield all non-selected buffered documents to train."""
        if self._finalized:
            return
        self._finalized = True

        for split in self.target_splits:
            entries = sorted(
                self._entries[split].values(),
                key=lambda e: (e.rank, e.c_digest),
            )
            train_already = self._train_yielded[split]
            total_b = self._total_bytes[split]
            if not entries and train_already == 0:
                self.split_stats[split] = {
                    "requested_bytes": self._requested_bytes,
                    "target_bytes": 0,
                    "held_bytes": 0,
                    "total_bytes": 0,
                    "held_docs": 0,
                }
                continue

            if self._requested_bytes > 0 and train_already == 0 and len(entries) < 2:
                raise ValueError(
                    f"Need at least 2 distinct accepted {split} documents "
                    f"for train and validation, found {len(entries)}"
                )

            target_bytes = (
                min(self._requested_bytes, max(1, int(total_b * self.max_holdout_fraction)))
                if self._requested_bytes > 0
                else 0
            )
            max_keep = len(entries) if train_already > 0 else max(0, len(entries) - 1)
            kept: list[_HeldEntry] = []
            held_b = 0
            for entry in entries:
                if len(kept) >= max_keep or held_b >= target_bytes:
                    break
                kept.append(entry)
                held_b += entry.text_bytes

            for entry in kept:
                self.val_docs.append(entry.doc)
                self.held_cleaned_digests.add(entry.c_digest)
                self.held_raw_digests.update(entry.raw_digests)
            self.val_bytes += held_b
            self.split_stats[split] = {
                "requested_bytes": self._requested_bytes,
                "target_bytes": target_bytes,
                "held_bytes": held_b,
                "total_bytes": total_b,
                "held_docs": len(kept),
            }
            for released in entries[len(kept) :]:
                yield released.doc

        self._heaps.clear()
        self._entries.clear()
        self._global_cd_to_split.clear()


def partition(
    documents: Iterable[Document],
    output: Path,
    splits: list[str],
    holdout_mb: float,
    seed: int,
    max_fraction: float = 0.10,
    *,
    temp_dir: Path | None = None,
    progress_cb: ProgressCallback | None = None,
    raw_text_provider: Any = None,
    exclude_filter: HoldoutFilter | CompositeHoldoutFilter | None = None,
) -> dict:
    """Group canonically identical text even when dedup is off. Never leave a language without train data."""
    stats: dict[str, Any] = {}
    requested = max(1, int(holdout_mb * 1024**2)) if holdout_mb else 0
    tmp_parent = Path(temp_dir) if temp_dir is not None else output
    tmp_parent.mkdir(parents=True, exist_ok=True)
    excluded_by_parent = 0

    with (
        TemporaryDirectory(dir=tmp_parent) as tmp,
        closing(sqlite3.connect(Path(tmp) / "split.db")) as db,
    ):
        db.executescript("""
            PRAGMA temp_store=FILE;
            PRAGMA cache_size=-8192;
            CREATE TABLE docs (
                split TEXT,
                rank BLOB,
                c_digest BLOB,
                r_digest BLOB,
                size INTEGER,
                payload BLOB
            );
            CREATE TABLE held (rank BLOB PRIMARY KEY);
        """)

        def rows():
            nonlocal excluded_by_parent
            for doc in documents:
                data = doc.text.encode("utf-8")
                c_digest = canonical_text_digest(doc.text)
                r_text = raw_text_provider(doc) if callable(raw_text_provider) else None
                r_digest = canonical_text_digest(r_text) if isinstance(r_text, str) else None
                if exclude_filter is not None and (
                    exclude_filter.contains_any_digest(c_digest)
                    or (r_digest is not None and exclude_filter.contains_any_digest(r_digest))
                ):
                    excluded_by_parent += 1
                    continue
                rank = holdout_rank(doc.text, seed)
                split = "code_switch" if doc.lang == "mixed" else doc.lang
                yield split, rank, c_digest, r_digest, len(data), canonical(asdict(doc))

        with db:
            db.executemany("INSERT INTO docs VALUES(?,?,?,?,?,?)", rows())
            if progress_cb is not None:
                progress_cb(
                    {
                        "phase": "holdout_index",
                        "message": "Indexing cleaned documents and selecting leak-free validation splits…",
                        "indeterminate": True,
                        "_force": True,
                    }
                )
            db.execute("CREATE INDEX ranked ON docs(split,rank,size)")
            for split in splits:
                total, groups = db.execute(
                    "SELECT COALESCE(SUM(size),0), COUNT(DISTINCT rank) FROM docs WHERE split=?",
                    (split,),
                ).fetchone()
                if requested and groups < 2:
                    raise ValueError(
                        f"Need at least 2 distinct accepted {split} documents "
                        f"for train and validation, found {groups}"
                    )
                # On tiny corpora the requested MiB can exceed the whole split.
                target = min(requested, max(1, int(total * max_fraction)))
                held_bytes = held_count = 0
                for rank, size, count in db.execute(
                    "SELECT rank,SUM(size),COUNT(*) FROM docs WHERE split=? GROUP BY rank ORDER BY rank",
                    (split,),
                ):
                    if held_bytes >= target or groups <= 1:
                        break
                    db.execute("INSERT OR IGNORE INTO held VALUES(?)", (rank,))
                    held_bytes += size
                    held_count += count
                    groups -= 1
                stats[split] = {
                    "requested_bytes": requested,
                    "target_bytes": target,
                    "held_bytes": held_bytes,
                    "total_bytes": total,
                    "held_docs": held_count,
                }

        counts = {"train": 0, "val": 0}
        total_rows = int(db.execute("SELECT COUNT(*) FROM docs").fetchone()[0])
        written = 0
        with (output / "train.jsonl").open("wb") as train, (output / "val.jsonl").open("wb") as val:
            for payload, held in db.execute(
                "SELECT payload, rank IN (SELECT rank FROM held) FROM docs ORDER BY rowid"
            ):
                (val if held else train).write(payload)
                counts["val" if held else "train"] += 1
                written += 1
                if progress_cb is not None and (
                    written == 1 or (written & 511) == 0 or written == total_rows
                ):
                    progress_cb(
                        {
                            "phase": "holdout_write",
                            "current": written,
                            "total": total_rows,
                            "unit": "docs",
                            "message": f"Writing train/val splits ({written:,} / {total_rows:,} docs)…",
                            "_force": written in (1, total_rows),
                        }
                    )

        if not counts["train"]:
            raise ValueError("No training documents survived cleaning and partitioning")

        # Persist deterministic durable holdout filter in bounded memory.
        filter_path = output / HOLDOUT_FILTER_FILENAME
        if exclude_filter is None:
            cleaned_cnt = int(
                db.execute(
                    "SELECT COUNT(DISTINCT c_digest) FROM docs WHERE rank IN (SELECT rank FROM held)"
                ).fetchone()[0]
            )
            raw_cnt = int(
                db.execute(
                    "SELECT COUNT(DISTINCT r_digest) FROM docs "
                    "WHERE r_digest IS NOT NULL AND rank IN (SELECT rank FROM held)"
                ).fetchone()[0]
            )
            cleaned_iter = (
                row[0]
                for row in db.execute(
                    "SELECT DISTINCT c_digest FROM docs WHERE rank IN (SELECT rank FROM held) "
                    "ORDER BY c_digest"
                )
            )
            raw_iter = (
                row[0]
                for row in db.execute(
                    "SELECT DISTINCT r_digest FROM docs "
                    "WHERE r_digest IS NOT NULL AND rank IN (SELECT rank FROM held) "
                    "ORDER BY r_digest"
                )
            )
            filter_stats = write_holdout_filter_from_sorted(
                filter_path,
                cleaned_iter,
                cleaned_cnt,
                raw_iter,
                raw_cnt,
            )
        else:
            parent_filters = (
                exclude_filter.filters
                if isinstance(exclude_filter, CompositeHoldoutFilter)
                else [exclude_filter]
            )
            local_cleaned = [
                row[0]
                for row in db.execute(
                    "SELECT DISTINCT c_digest FROM docs WHERE rank IN (SELECT rank FROM held) "
                    "ORDER BY c_digest"
                )
            ]
            local_raw = [
                row[0]
                for row in db.execute(
                    "SELECT DISTINCT r_digest FROM docs "
                    "WHERE r_digest IS NOT NULL AND rank IN (SELECT rank FROM held) "
                    "ORDER BY r_digest"
                )
            ]
            filter_stats = merge_holdout_filters(
                filter_path,
                parent_filters,
                extra_cleaned=local_cleaned,
                extra_raw=local_raw,
            )

        result: dict[str, Any] = {
            "counts": counts,
            "splits": stats,
            "canonical_version": HOLDOUT_CANONICAL_VERSION,
            "holdout_filter": filter_stats,
        }
        if excluded_by_parent:
            result["excluded_by_parent_holdout"] = excluded_by_parent
        return result


__all__ = [
    "HOLDOUT_CANONICAL_VERSION",
    "HOLDOUT_FILTER_FILENAME",
    "VALIDATION_BINDING_FILENAME",
    "VALIDATION_BINDING_VERSION",
    "CompositeHoldoutFilter",
    "HoldoutFilter",
    "StreamingHoldoutSelector",
    "VerifiedValidationBinding",
    "canonical_text_digest",
    "canonicalize_text",
    "cleaner_pipeline_fingerprint",
    "holdout_rank",
    "merge_holdout_filters",
    "normalize_stateless_cleaners",
    "partition",
    "read_documents",
    "resolve_checkpoint_holdout_filter",
    "verify_validation_binding",
    "write_holdout_filter",
    "write_holdout_filter_from_sorted",
    "write_validation_binding",
]
