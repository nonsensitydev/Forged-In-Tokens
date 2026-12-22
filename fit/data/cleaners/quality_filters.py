"""Language-aware script ratio, length bounds, and unit-aware (word/char) n-gram repetition filters."""

from __future__ import annotations

from collections import Counter
from typing import Literal

import regex
from pydantic import Field, model_validator

from fit.core.registry import StrictParams
from fit.data.cleaners.base import CleanerPlugin, count_script_chars
from fit.data.records import Document

_WORD_RE = regex.compile(r"\p{L}+|\p{N}+")
_WS_RE = regex.compile(r"\s+")


class ScriptRatioParams(StrictParams):
    min_latin_ratio: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Minimum fraction of Latin script characters.",
    )
    max_latin_ratio: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Maximum fraction of Latin script characters.",
    )
    min_thai_ratio: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Minimum fraction of Thai script characters.",
    )
    max_thai_ratio: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Maximum fraction of Thai script characters.",
    )
    max_digit_ratio: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Maximum fraction of ASCII/Thai digit characters.",
    )
    max_other_ratio: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Maximum fraction of non-Thai, non-Latin, non-digit, non-punct characters.",
    )
    denominator: Literal["non_whitespace", "all", "alnum"] = Field(
        default="non_whitespace",
        description="Character denominator for ratio calculation.",
    )

    @model_validator(mode="after")
    def _validate_bounds(self) -> ScriptRatioParams:
        if (
            self.min_latin_ratio is not None
            and self.max_latin_ratio is not None
            and self.min_latin_ratio > self.max_latin_ratio
        ):
            raise ValueError("min_latin_ratio cannot exceed max_latin_ratio")
        if (
            self.min_thai_ratio is not None
            and self.max_thai_ratio is not None
            and self.min_thai_ratio > self.max_thai_ratio
        ):
            raise ValueError("min_thai_ratio cannot exceed max_thai_ratio")
        return self


class ScriptRatioFilter(CleanerPlugin):
    name = "script_ratio"

    def __init__(
        self,
        *,
        min_latin_ratio: float | None = None,
        max_latin_ratio: float | None = None,
        min_thai_ratio: float | None = None,
        max_thai_ratio: float | None = None,
        max_digit_ratio: float | None = None,
        max_other_ratio: float | None = None,
        denominator: Literal["non_whitespace", "all", "alnum"] = "non_whitespace",
    ) -> None:
        self.min_latin_ratio = min_latin_ratio
        self.max_latin_ratio = max_latin_ratio
        self.min_thai_ratio = min_thai_ratio
        self.max_thai_ratio = max_thai_ratio
        self.max_digit_ratio = max_digit_ratio
        self.max_other_ratio = max_other_ratio
        self.denominator = denominator

    def process(self, doc: Document) -> Document | None:
        return self.process_with_reason(doc)[0]

    def process_with_reason(self, doc: Document) -> tuple[Document | None, str | None]:
        counts = count_script_chars(doc.text)
        if self.denominator == "all":
            denom = counts["total"]
        elif self.denominator == "alnum":
            denom = counts["thai"] + counts["latin"] + counts["digit"] + counts["other_letter"]
        else:
            denom = counts["non_whitespace"]

        if denom == 0:
            return None, "empty_text"

        latin_r = counts["latin"] / denom
        thai_r = counts["thai"] / denom
        digit_r = counts["digit"] / denom
        other_r = counts["other"] / denom

        if self.min_latin_ratio is not None and latin_r < self.min_latin_ratio:
            return None, "below_min_latin_ratio"
        if self.max_latin_ratio is not None and latin_r > self.max_latin_ratio:
            return None, "above_max_latin_ratio"
        if self.min_thai_ratio is not None and thai_r < self.min_thai_ratio:
            return None, "below_min_thai_ratio"
        if self.max_thai_ratio is not None and thai_r > self.max_thai_ratio:
            return None, "above_max_thai_ratio"
        if self.max_digit_ratio is not None and digit_r > self.max_digit_ratio:
            return None, "above_max_digit_ratio"
        if self.max_other_ratio is not None and other_r > self.max_other_ratio:
            return None, "above_max_other_ratio"

        return doc, None


class LengthBoundsParams(StrictParams):
    min_chars: int = Field(default=0, ge=0, description="Minimum character length.")
    max_chars: int | None = Field(default=None, ge=1, description="Maximum character length.")
    min_words: int = Field(default=0, ge=0, description="Minimum whitespace word count.")
    max_words: int | None = Field(default=None, ge=1, description="Maximum whitespace word count.")
    min_bytes: int = Field(default=0, ge=0, description="Minimum UTF-8 byte length.")
    max_bytes: int | None = Field(default=None, ge=1, description="Maximum UTF-8 byte length.")
    strip_whitespace: bool = Field(
        default=True,
        description="Strip leading/trailing whitespace before measuring length.",
    )

    @model_validator(mode="after")
    def _validate_bounds(self) -> LengthBoundsParams:
        if self.max_chars is not None and self.min_chars > self.max_chars:
            raise ValueError("min_chars cannot exceed max_chars")
        if self.max_words is not None and self.min_words > self.max_words:
            raise ValueError("min_words cannot exceed max_words")
        if self.max_bytes is not None and self.min_bytes > self.max_bytes:
            raise ValueError("min_bytes cannot exceed max_bytes")
        return self


class LengthBoundsFilter(CleanerPlugin):
    name = "length_bounds"

    def __init__(
        self,
        *,
        min_chars: int = 0,
        max_chars: int | None = None,
        min_words: int = 0,
        max_words: int | None = None,
        min_bytes: int = 0,
        max_bytes: int | None = None,
        strip_whitespace: bool = True,
    ) -> None:
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.min_words = min_words
        self.max_words = max_words
        self.min_bytes = min_bytes
        self.max_bytes = max_bytes
        self.strip_whitespace = strip_whitespace

    def process(self, doc: Document) -> Document | None:
        return self.process_with_reason(doc)[0]

    def process_with_reason(self, doc: Document) -> tuple[Document | None, str | None]:
        text = doc.text.strip() if self.strip_whitespace else doc.text
        char_len = len(text)
        if char_len < self.min_chars:
            return None, "below_min_chars"
        if self.max_chars is not None and char_len > self.max_chars:
            return None, "above_max_chars"

        if self.min_bytes > 0 or self.max_bytes is not None:
            byte_len = len(text.encode("utf-8"))
            if byte_len < self.min_bytes:
                return None, "below_min_bytes"
            if self.max_bytes is not None and byte_len > self.max_bytes:
                return None, "above_max_bytes"

        if self.min_words > 0 or self.max_words is not None:
            word_count = len(text.split())
            if word_count < self.min_words:
                return None, "below_min_words"
            if self.max_words is not None and word_count > self.max_words:
                return None, "above_max_words"

        return doc, None


class NgramRepetitionParams(StrictParams):
    unit: Literal["word", "char"] = Field(
        default="word",
        description="N-gram unit: 'word' for English/whitespace languages, 'char' for Thai.",
    )
    n: int = Field(default=5, ge=2, le=64, description="N-gram length.")
    max_dup_ratio: float = Field(
        default=0.20,
        ge=0.0,
        le=1.0,
        description="Maximum fraction of n-gram occurrences that are duplicates.",
    )
    max_top_ngram_ratio: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional cap on the single most frequent n-gram's share of total n-grams.",
    )
    lowercase: bool = Field(default=True, description="Lowercase text before computing n-grams.")
    strip_whitespace: bool = Field(
        default=True,
        description="Strip whitespace before computing char-level n-grams (recommended for Thai).",
    )


class CharNgramRepParams(NgramRepetitionParams):
    unit: Literal["word", "char"] = Field(default="char", description="Character n-gram unit.")
    n: int = Field(default=12, ge=2, le=64, description="Character n-gram length.")


class WordNgramRepParams(NgramRepetitionParams):
    unit: Literal["word", "char"] = Field(default="word", description="Word n-gram unit.")
    n: int = Field(default=5, ge=2, le=64, description="Word n-gram length.")


class NgramRepetitionFilter(CleanerPlugin):
    name = "ngram_repetition"

    def __init__(
        self,
        *,
        unit: Literal["word", "char"] = "word",
        n: int = 5,
        max_dup_ratio: float = 0.20,
        max_top_ngram_ratio: float | None = None,
        lowercase: bool = True,
        strip_whitespace: bool = True,
        plugin_name: str = "ngram_repetition",
    ) -> None:
        self.name = plugin_name
        self.unit = unit
        self.n = n
        self.max_dup_ratio = max_dup_ratio
        self.max_top_ngram_ratio = max_top_ngram_ratio
        self.lowercase = lowercase
        self.strip_whitespace = strip_whitespace

    def process(self, doc: Document) -> Document | None:
        return self.process_with_reason(doc)[0]

    def process_with_reason(self, doc: Document) -> tuple[Document | None, str | None]:
        text = doc.text.lower() if self.lowercase else doc.text
        n = self.n

        if self.unit == "word":
            tokens = _WORD_RE.findall(text)
            if len(tokens) < n:
                return doc, None
            total = len(tokens) - n + 1
            counts = Counter(tuple(tokens[i : i + n]) for i in range(total))
        else:
            seq = _WS_RE.sub("", text) if self.strip_whitespace else text
            if len(seq) < n:
                return doc, None
            total = len(seq) - n + 1
            counts = Counter(seq[i : i + n] for i in range(total))

        dup_ratio = (total - len(counts)) / total
        if dup_ratio > self.max_dup_ratio:
            return None, f"{self.unit}_ngram_dup_ratio"

        if self.max_top_ngram_ratio is not None:
            top_count = counts.most_common(1)[0][1]
            if (top_count / total) > self.max_top_ngram_ratio:
                return None, f"{self.unit}_top_ngram_ratio"

        return doc, None
