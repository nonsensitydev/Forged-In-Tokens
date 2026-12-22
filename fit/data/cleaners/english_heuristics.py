"""English FineWeb / Gopher word-level heuristics, boilerplate stripping, and repetition checks."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import regex
from pydantic import Field, model_validator

from fit.core.registry import StrictParams
from fit.data.cleaners.base import CleanerPlugin
from fit.data.records import Document

# Classic Gopher + FineWeb English stopword set.
ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "be",
        "to",
        "of",
        "and",
        "that",
        "have",
        "with",
        "in",
        "is",
        "for",
        "on",
        "as",
        "are",
        "was",
        "it",
        "by",
        "from",
        "this",
        "not",
    }
)

_WORD_TOKEN_RE = regex.compile(r"\S+")
_ALPHA_WORD_RE = regex.compile(r"\p{L}")
_CLEAN_WORD_RE = regex.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*|\p{N}+")
_SYMBOL_RE = regex.compile(r"#|\.{3}|…")
_BULLET_LINE_RE = regex.compile(r"^\s*(?:[-*+•●▪◦‣⁃])\s+")
_ELLIPSIS_END_RE = regex.compile(r"(?:\.{3}|…)\s*$")
_TERMINAL_PUNCT_RE = regex.compile(r"[.!?][\"'”’)\]]*\s*$")

_BOILERPLATE_LINE_RE = regex.compile(
    r"(?i)(?:"
    r"\b(?:we use cookies|accept all cookies|manage cookies|cookie policy|cookie settings)\b|"
    r"\b(?:privacy policy|terms of service|terms of use|terms and conditions)\b|"
    r"\b(?:all rights reserved|copyright\s*©|©\s*\d{4})\b|"
    r"^\s*(?:skip to (?:main )?content|back to top|home\s*\|\s*about|sign in|log in|register)\s*$|"
    r"\b(?:subscribe to our newsletter|sign up for our newsletter|please enable javascript|"
    r"javascript is required|share this article|follow us on)\b"
    r")"
)


class EnglishGopherFinewebParams(StrictParams):
    min_words: int = Field(
        default=50,
        ge=1,
        description="Minimum word count (Gopher rule).",
    )
    max_words: int = Field(
        default=100_000,
        ge=1,
        description="Maximum word count (Gopher rule).",
    )
    mean_word_len: tuple[float, float] = Field(
        default=(3.0, 10.0),
        description="Allowed [min, max] mean word character length.",
    )
    max_symbol_word_ratio: float = Field(
        default=0.10,
        ge=0.0,
        le=1.0,
        description="Maximum ratio of hash/ellipsis symbols to total words.",
    )
    max_bullet_line_ratio: float = Field(
        default=0.90,
        ge=0.0,
        le=1.0,
        description="Maximum fraction of non-empty lines starting with bullet markers.",
    )
    max_ellipsis_line_ratio: float = Field(
        default=0.30,
        ge=0.0,
        le=1.0,
        description="Maximum fraction of non-empty lines ending with an ellipsis.",
    )
    min_terminal_punct_line_ratio: float = Field(
        default=0.12,
        ge=0.0,
        le=1.0,
        description="Minimum fraction of non-empty lines ending with sentence-terminal punctuation.",
    )
    min_stopword_count: int = Field(
        default=2,
        ge=0,
        description="Minimum distinct English stopwords required in the document.",
    )
    strip_boilerplate: bool = Field(
        default=True,
        description="Strip short web cookie/nav/copyright boilerplate lines before filtering.",
    )
    min_alpha_word_ratio: float = Field(
        default=0.80,
        ge=0.0,
        le=1.0,
        description="Minimum fraction of whitespace words containing at least one letter.",
    )
    max_dup_line_ratio: float = Field(
        default=0.30,
        ge=0.0,
        le=1.0,
        description="Maximum fraction of duplicate non-empty lines (checked when >=4 lines).",
    )
    max_top_ngram_ratio: float = Field(
        default=0.20,
        ge=0.0,
        le=1.0,
        description="Maximum fraction of total words covered by the single most frequent word 3-gram.",
    )

    @model_validator(mode="after")
    def _validate_ranges(self) -> EnglishGopherFinewebParams:
        if self.min_words > self.max_words:
            raise ValueError(
                f"min_words ({self.min_words}) cannot exceed max_words ({self.max_words})"
            )
        lo, hi = self.mean_word_len
        if lo <= 0 or hi <= 0 or lo > hi:
            raise ValueError(f"mean_word_len must satisfy 0 < min <= max, got {self.mean_word_len}")
        return self


class EnglishGopherFinewebCleaner(CleanerPlugin):
    name = "english_gopher_fineweb"

    def __init__(
        self,
        *,
        min_words: int = 50,
        max_words: int = 100_000,
        mean_word_len: tuple[float, float] | list[float] = (3.0, 10.0),
        max_symbol_word_ratio: float = 0.10,
        max_bullet_line_ratio: float = 0.90,
        max_ellipsis_line_ratio: float = 0.30,
        min_terminal_punct_line_ratio: float = 0.12,
        min_stopword_count: int = 2,
        strip_boilerplate: bool = True,
        min_alpha_word_ratio: float = 0.80,
        max_dup_line_ratio: float = 0.30,
        max_top_ngram_ratio: float = 0.20,
    ) -> None:
        self.min_words = min_words
        self.max_words = max_words
        self.mean_word_len = (float(mean_word_len[0]), float(mean_word_len[1]))
        self.max_symbol_word_ratio = max_symbol_word_ratio
        self.max_bullet_line_ratio = max_bullet_line_ratio
        self.max_ellipsis_line_ratio = max_ellipsis_line_ratio
        self.min_terminal_punct_line_ratio = min_terminal_punct_line_ratio
        self.min_stopword_count = min_stopword_count
        self.strip_boilerplate = strip_boilerplate
        self.min_alpha_word_ratio = min_alpha_word_ratio
        self.max_dup_line_ratio = max_dup_line_ratio
        self.max_top_ngram_ratio = max_top_ngram_ratio
        self._boilerplate_lines_stripped = 0

    def _strip_boilerplate_lines(self, text: str) -> str:
        out_lines: list[str] = []
        stripped_here = 0
        for line in text.splitlines():
            s = line.strip()
            if s and len(s) <= 220 and _BOILERPLATE_LINE_RE.search(s):
                stripped_here += 1
                continue
            out_lines.append(line)
        if stripped_here == 0:
            return text
        self._boilerplate_lines_stripped += stripped_here
        return "\n".join(out_lines).strip()

    def process(self, doc: Document) -> Document | None:
        return self.process_with_reason(doc)[0]

    def process_with_reason(self, doc: Document) -> tuple[Document | None, str | None]:
        text = doc.text
        if self.strip_boilerplate:
            text = self._strip_boilerplate_lines(text)

        raw_words = _WORD_TOKEN_RE.findall(text)
        num_words = len(raw_words)
        if num_words < self.min_words:
            return None, "too_few_words"
        if num_words > self.max_words:
            return None, "too_many_words"

        alpha_words = sum(1 for w in raw_words if _ALPHA_WORD_RE.search(w))
        if (alpha_words / num_words) < self.min_alpha_word_ratio:
            return None, "low_alpha_word_ratio"

        # Strip edge punctuation for accurate word length measurement.
        clean_words = _CLEAN_WORD_RE.findall(text)
        if not clean_words:
            return None, "too_few_words"
        mean_len = sum(len(w) for w in clean_words) / len(clean_words)
        lo_len, hi_len = self.mean_word_len
        if mean_len < lo_len or mean_len > hi_len:
            return None, "mean_word_len_out_of_range"

        symbol_hits = len(_SYMBOL_RE.findall(text))
        if (symbol_hits / num_words) > self.max_symbol_word_ratio:
            return None, "high_symbol_word_ratio"

        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        num_lines = len(lines)
        if num_lines > 0:
            bullet_lines = sum(1 for ln in lines if _BULLET_LINE_RE.match(ln))
            if (bullet_lines / num_lines) > self.max_bullet_line_ratio:
                return None, "high_bullet_line_ratio"

            ellipsis_lines = sum(1 for ln in lines if _ELLIPSIS_END_RE.search(ln))
            if (ellipsis_lines / num_lines) > self.max_ellipsis_line_ratio:
                return None, "high_ellipsis_line_ratio"

            terminal_lines = sum(1 for ln in lines if _TERMINAL_PUNCT_RE.search(ln))
            if (terminal_lines / num_lines) < self.min_terminal_punct_line_ratio:
                return None, "low_terminal_punct_line_ratio"

            if num_lines >= 4:
                line_counts = Counter(lines)
                dup_lines = sum(c - 1 for c in line_counts.values() if c > 1)
                if (dup_lines / num_lines) > self.max_dup_line_ratio:
                    return None, "duplicate_lines"

        lower_words = [w.lower() for w in clean_words]
        if self.min_stopword_count > 0:
            distinct_stops = {w for w in lower_words if w in ENGLISH_STOPWORDS}
            if len(distinct_stops) < self.min_stopword_count:
                return None, "low_stopword_count"

        if self.max_top_ngram_ratio < 1.0 and len(lower_words) >= 12:
            trigrams = [
                (lower_words[i], lower_words[i + 1], lower_words[i + 2])
                for i in range(len(lower_words) - 2)
            ]
            top_count = Counter(trigrams).most_common(1)[0][1]
            # Fraction of document words participating in the single most repeated trigram.
            top_ratio = min(1.0, (top_count * 3) / len(lower_words))
            if top_count >= 3 and top_ratio > self.max_top_ngram_ratio:
                return None, "word_ngram_concentration"

        out_doc = doc if text == doc.text else replace(doc, text=text)
        return out_doc, None

    def stats(self) -> dict[str, int]:
        return {"boilerplate_lines_stripped": self._boilerplate_lines_stripped}
