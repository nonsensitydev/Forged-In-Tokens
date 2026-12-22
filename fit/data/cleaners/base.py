"""Cleaner plugin base abstraction, shared script telemetry helpers, and streaming PipelineRunner."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from types import TracebackType
from typing import Any, Self

import regex

from fit.core.registry import CLEANER_REGISTRY
from fit.data.records import Document

# Compiled Unicode script patterns (consistent across cleaners and telemetry).
_THAI_LETTER_RE = regex.compile(r"[\u0E01-\u0E4E]")
_THAI_LETTERS_ONLY_RE = regex.compile(r"[\u0E01-\u0E30\u0E32\u0E33\u0E40-\u0E46]")
_THAI_DIGIT_RE = regex.compile(r"[\u0E50-\u0E59]")
_LATIN_LETTER_RE = regex.compile(r"\p{Latin}")
_ASCII_LATIN_RE = regex.compile(r"[A-Za-z]")
_DIGIT_RE = regex.compile(r"[0-9\u0E50-\u0E59]")
_WS_RE = regex.compile(r"\s")
_PUNCT_RE = regex.compile(r"\p{P}")
_OTHER_LETTER_RE = regex.compile(r"[^\u0E01-\u0E4E\p{Latin}]")
_ANY_LETTER_RE = regex.compile(r"\p{L}")

_LENGTH_BUCKETS: tuple[tuple[str, int], ...] = (
    ("0-63", 64),
    ("64-127", 128),
    ("128-255", 256),
    ("256-511", 512),
    ("512-1023", 1024),
    ("1024-2047", 2048),
    ("2048-4095", 4096),
    ("4096-8191", 8192),
    ("8192-16383", 16384),
    ("16384+", 10**12),
)


def count_script_chars(text: str) -> dict[str, int]:
    """Count character script categories for quality filters, LID, and corpus histograms."""
    total = len(text)
    if total == 0:
        return {
            "total": 0,
            "non_whitespace": 0,
            "thai": 0,
            "latin": 0,
            "ascii_latin": 0,
            "digit": 0,
            "whitespace": 0,
            "punct": 0,
            "other_letter": 0,
            "other": 0,
        }

    thai = len(_THAI_LETTER_RE.findall(text))
    latin = len(_LATIN_LETTER_RE.findall(text))
    ascii_latin = len(_ASCII_LATIN_RE.findall(text))
    digit = len(_DIGIT_RE.findall(text))
    whitespace = len(_WS_RE.findall(text))
    punct = len(_PUNCT_RE.findall(text))
    all_letters = len(_ANY_LETTER_RE.findall(text))
    # Thai combining vowels/tone marks are Mn/Mc rather than L, so subtract only Thai L+M carefully.
    thai_letters_only = len(_THAI_LETTERS_ONLY_RE.findall(text))
    other_letter = max(0, all_letters - latin - thai_letters_only)
    non_whitespace = total - whitespace
    other = max(0, total - thai - latin - digit - whitespace - punct)
    return {
        "total": total,
        "non_whitespace": non_whitespace,
        "thai": thai,
        "latin": latin,
        "ascii_latin": ascii_latin,
        "digit": digit,
        "whitespace": whitespace,
        "punct": punct,
        "other_letter": other_letter,
        "other": other,
    }


def _length_bucket(char_len: int) -> str:
    for label, upper in _LENGTH_BUCKETS:
        if char_len < upper:
            return label
    return _LENGTH_BUCKETS[-1][0]


class CleanerPlugin(ABC):
    """Base contract for every FIT corpus cleaner / normalizer / router / deduper."""

    name: str = ""

    @abstractmethod
    def process(self, doc: Document) -> Document | None:
        """Process one Document. Return a (possibly modified) Document to keep, or None to drop."""

    def process_with_reason(self, doc: Document) -> tuple[Document | None, str | None]:
        """Process one Document and also report a machine-readable drop reason when dropped."""
        out = self.process(doc)
        return out, (None if out is not None else "filtered")

    def stats(self) -> dict[str, Any]:
        """Return optional JSON-serializable plugin-specific telemetry."""
        return {}

    def close(self) -> None:
        """Release any held resources (file handles, SQLite connections, temp dirs)."""
        return


@dataclass(slots=True)
class _StepRecord:
    name: str
    enabled: bool
    plugin: CleanerPlugin | None
    input_docs: int = 0
    kept_docs: int = 0
    dropped_docs: int = 0
    modified_docs: int = 0
    input_bytes: int = 0
    kept_bytes: int = 0
    drop_reasons: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        details = self.plugin.stats() if self.plugin is not None else {}
        return {
            "name": self.name,
            "enabled": self.enabled,
            "input_docs": self.input_docs,
            "kept_docs": self.kept_docs,
            "dropped_docs": self.dropped_docs,
            "modified_docs": self.modified_docs,
            "input_bytes": self.input_bytes,
            "kept_bytes": self.kept_bytes,
            "retention_rate": round(self.kept_docs / self.input_docs, 6)
            if self.input_docs
            else 0.0,
            "drop_reasons": dict(sorted(self.drop_reasons.items())),
            "details": details,
        }


def _extract_step_config(spec: Mapping[str, Any] | Any) -> tuple[str, bool, dict[str, Any]]:
    if hasattr(spec, "model_dump") and callable(spec.model_dump):
        raw = dict(spec.model_dump())
    elif isinstance(spec, Mapping):
        raw = dict(spec)
    else:
        raise TypeError(f"Cleaner step spec must be a mapping, got {type(spec).__name__}")

    name = raw.pop("name", None)
    if not name or not isinstance(name, str):
        raise ValueError("Cleaner step spec requires a string 'name'")
    enabled = bool(raw.pop("enabled", True))
    return name, enabled, raw


def _new_lang_bucket() -> dict[str, int]:
    return {
        "input_docs": 0,
        "kept_docs": 0,
        "dropped_docs": 0,
        "kept_bytes": 0,
        "kept_chars": 0,
    }


def _new_source_bucket() -> dict[str, int]:
    return {
        "input_docs": 0,
        "kept_docs": 0,
        "dropped_docs": 0,
        "kept_bytes": 0,
    }


class PipelineRunner:
    """Streaming cleaner pipeline with per-step, per-language, and per-source funnel telemetry."""

    def __init__(
        self,
        cleaners: list[dict[str, Any]],
        language: str = "en",
        *,
        sample_diffs_limit: int = 20,
    ) -> None:
        self.language = language
        self._sample_diffs_limit = max(0, int(sample_diffs_limit))
        self._closed = False
        self._steps: list[_StepRecord] = []

        # Instantiate enabled plugins upfront so invalid configs fail immediately.
        try:
            for spec in cleaners:
                name, enabled, params = _extract_step_config(spec)
                if not enabled:
                    self._steps.append(_StepRecord(name=name, enabled=False, plugin=None))
                    continue
                plugin = CLEANER_REGISTRY.create(name, **params)
                if not isinstance(plugin, CleanerPlugin):
                    raise TypeError(
                        f"Cleaner plugin {name!r} returned {type(plugin).__name__}, "
                        "expected CleanerPlugin"
                    )
                self._steps.append(_StepRecord(name=name, enabled=True, plugin=plugin))
        except Exception:
            self.close()
            raise

        self._input_docs = 0
        self._kept_docs = 0
        self._dropped_docs = 0
        self._input_bytes = 0
        self._kept_bytes = 0
        self._input_chars = 0
        self._kept_chars = 0
        self._per_language: dict[str, dict[str, int]] = {}
        self._per_source: dict[str, dict[str, int]] = {}
        self._length_histogram: dict[str, int] = {label: 0 for label, _ in _LENGTH_BUCKETS}
        self._script_composition: dict[str, int] = {
            "thai": 0,
            "latin": 0,
            "digit": 0,
            "whitespace_punct": 0,
            "other": 0,
        }
        self._sample_diffs: list[dict[str, Any]] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _record_sample(
        self,
        *,
        raw_doc: Document,
        final_doc: Document | None,
        dropped_by: str | None,
        reason: str | None,
    ) -> None:
        if len(self._sample_diffs) >= self._sample_diffs_limit:
            return
        max_preview = 320
        self._sample_diffs.append(
            {
                "doc_id": raw_doc.id,
                "source": raw_doc.source,
                "lang": final_doc.lang if final_doc is not None else raw_doc.lang,
                "confidence": round(
                    final_doc.confidence if final_doc is not None else raw_doc.confidence, 4
                ),
                "kept": final_doc is not None,
                "dropped_by": dropped_by,
                "reason": reason,
                "modified": final_doc is not None and final_doc.text != raw_doc.text,
                "raw_preview": raw_doc.text[:max_preview],
                "cleaned_preview": final_doc.text[:max_preview] if final_doc is not None else None,
            }
        )

    def run(
        self,
        documents: Iterable[Document],
        *,
        on_doc: Callable[[int, int, int], None] | None = None,
    ) -> Iterator[Document]:
        """Stream Documents through all enabled cleaners and yield accepted Documents."""
        if self._closed:
            raise RuntimeError("Cannot run a closed PipelineRunner")

        default_mono_lang = self.language if self.language in ("en", "th") else None

        for raw_doc in documents:
            doc = raw_doc
            if default_mono_lang is not None and doc.lang == "other":
                doc = replace(doc, lang=default_mono_lang, confidence=1.0)

            raw_bytes = len(doc.text.encode("utf-8"))
            raw_chars = len(doc.text)
            self._input_docs += 1
            self._input_bytes += raw_bytes
            self._input_chars += raw_chars

            src_bucket = self._per_source.setdefault(doc.source, _new_source_bucket())
            src_bucket["input_docs"] += 1

            dropped_by: str | None = None
            drop_reason: str | None = None
            current: Document | None = doc
            last_known_lang = doc.lang

            for step in self._steps:
                if not step.enabled or step.plugin is None:
                    continue
                assert current is not None
                in_text = current.text
                in_bytes = len(in_text.encode("utf-8"))
                step.input_docs += 1
                step.input_bytes += in_bytes

                nxt, reason = step.plugin.process_with_reason(current)
                if nxt is None:
                    step.dropped_docs += 1
                    rkey = reason or "filtered"
                    step.drop_reasons[rkey] = step.drop_reasons.get(rkey, 0) + 1
                    # If the step is a router that classified the doc before dropping, check last lang.
                    classified = getattr(step.plugin, "last_classified_lang", None)
                    if isinstance(classified, str) and classified:
                        last_known_lang = classified
                    dropped_by = step.name
                    drop_reason = rkey
                    current = None
                    break

                out_bytes = len(nxt.text.encode("utf-8"))
                step.kept_docs += 1
                step.kept_bytes += out_bytes
                if nxt.text != in_text:
                    step.modified_docs += 1
                last_known_lang = nxt.lang
                current = nxt

            lang_bucket = self._per_language.setdefault(last_known_lang, _new_lang_bucket())
            lang_bucket["input_docs"] += 1

            if current is None:
                self._dropped_docs += 1
                lang_bucket["dropped_docs"] += 1
                src_bucket["dropped_docs"] += 1
                self._record_sample(
                    raw_doc=doc,
                    final_doc=None,
                    dropped_by=dropped_by,
                    reason=drop_reason,
                )
                if on_doc is not None and (self._input_docs == 1 or (self._input_docs & 63) == 0):
                    on_doc(self._input_docs, self._kept_docs, self._dropped_docs)
                continue

            kept_bytes = len(current.text.encode("utf-8"))
            kept_chars = len(current.text)
            self._kept_docs += 1
            self._kept_bytes += kept_bytes
            self._kept_chars += kept_chars
            lang_bucket["kept_docs"] += 1
            lang_bucket["kept_bytes"] += kept_bytes
            lang_bucket["kept_chars"] += kept_chars
            src_bucket["kept_docs"] += 1
            src_bucket["kept_bytes"] += kept_bytes

            self._length_histogram[_length_bucket(kept_chars)] += 1
            counts = count_script_chars(current.text)
            self._script_composition["thai"] += counts["thai"]
            self._script_composition["latin"] += counts["latin"]
            self._script_composition["digit"] += counts["digit"]
            self._script_composition["whitespace_punct"] += counts["whitespace"] + counts["punct"]
            self._script_composition["other"] += counts["other"]

            self._record_sample(
                raw_doc=doc,
                final_doc=current,
                dropped_by=None,
                reason=None,
            )
            if on_doc is not None and (self._input_docs == 1 or (self._input_docs & 63) == 0):
                on_doc(self._input_docs, self._kept_docs, self._dropped_docs)
            yield current

        if on_doc is not None and self._input_docs > 0:
            on_doc(self._input_docs, self._kept_docs, self._dropped_docs)

    @property
    def stats(self) -> dict[str, Any]:
        """Return complete JSON-serializable funnel, language, source, and plugin telemetry."""
        per_lang = {}
        for lang, b in sorted(self._per_language.items()):
            per_lang[lang] = {
                **b,
                "retention_rate": round(b["kept_docs"] / b["input_docs"], 6)
                if b["input_docs"]
                else 0.0,
            }
        per_src = {}
        for src, b in sorted(self._per_source.items()):
            per_src[src] = {
                **b,
                "retention_rate": round(b["kept_docs"] / b["input_docs"], 6)
                if b["input_docs"]
                else 0.0,
            }
        return {
            "language": self.language,
            "input_docs": self._input_docs,
            "kept_docs": self._kept_docs,
            "dropped_docs": self._dropped_docs,
            "retention_rate": round(self._kept_docs / self._input_docs, 6)
            if self._input_docs
            else 0.0,
            "input_bytes": self._input_bytes,
            "kept_bytes": self._kept_bytes,
            "input_chars": self._input_chars,
            "kept_chars": self._kept_chars,
            "steps": [step.to_dict() for step in self._steps],
            "per_language": per_lang,
            "per_source": per_src,
            "length_histogram": dict(self._length_histogram),
            "script_composition": dict(self._script_composition),
            "sample_diffs": list(self._sample_diffs),
        }

    def close(self) -> None:
        """Close all instantiated cleaner plugins and free any temporary/disk resources."""
        if self._closed:
            return
        self._closed = True
        errors: list[Exception] = []
        for step in self._steps:
            if step.plugin is not None:
                try:
                    step.plugin.close()
                except Exception as exc:  # noqa: BLE001  # pragma: no cover - defensive cleanup
                    errors.append(exc)
        if errors:
            raise errors[0]
