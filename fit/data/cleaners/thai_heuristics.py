"""Non-whitespace-dependent Thai corpus quality heuristics, function-token affinity, and gambling/SEO spam filter."""

from __future__ import annotations

from collections import Counter

import regex
from pydantic import Field, model_validator

from fit.core.registry import StrictParams
from fit.data.cleaners.base import CleanerPlugin
from fit.data.records import Document

DEFAULT_THAI_AFFINITY_TOKENS: tuple[str, ...] = (
    "ที่",
    "และ",
    "ใน",
    "ของ",
    "การ",
    "เป็น",
    "ไม่",
    "ได้",
    "ว่า",
    "มี",
)

# High-precision Thai online gambling & SEO spam indicators.
# Strong promotional phrases (weight 2) almost never appear in legitimate prose;
# single general gambling words (weight 1) require >=2 co-occurring terms so news articles survive.
DEFAULT_STRONG_GAMBLING_SEO_TERMS: tuple[str, ...] = (
    "เครดิตฟรี",
    "แจกเครดิตฟรี",
    "ฝากถอนไม่มีขั้นต่ำ",
    "ฝาก-ถอนไม่มีขั้นต่ำ",
    "ฝากถอนออโต้",
    "ฝาก-ถอนออโต้",
    "เว็บตรงไม่ผ่านเอเย่นต์",
    "เว็บสล็อต",
    "สล็อตออนไลน์",
    "คาสิโนออนไลน์",
    "บาคาร่าออนไลน์",
    "หวยออนไลน์",
    "แทงบอลออนไลน์",
    "ปั่นสล็อต",
    "ทดลองเล่นสล็อต",
    "สมัครสมาชิกฟรี",
    "ยูฟ่าเบท",
    "ufabet",
    "pgslot",
    "pg slot",
    "joker123",
    "sagaming",
)

DEFAULT_GENERAL_GAMBLING_TERMS: tuple[str, ...] = (
    "สล็อต",
    "บาคาร่า",
    "แทงบอล",
    "เว็บพนัน",
    "แทงหวย",
    "ไฮโลออนไลน์",
    "เสือมังกร",
    "รูเล็ตออนไลน์",
    "คาสิโน",
    "เว็บตรง",
)

_WS_COLLAPSE_RE = regex.compile(r"\s+")
_SYMBOL_NOISE_RE = regex.compile(r"[^\p{L}\p{M}\p{N}\s.,!?;:\"'()\-–—/\u0E01-\u0E5B]")
_SAME_THAI_CHAR_RUN_RE = regex.compile(r"([\u0E01-\u0E4E])\1{5,}")


class ThaiHeuristicsParams(StrictParams):
    min_chars: int = Field(
        default=120,
        ge=0,
        description="Minimum collapsed character length for Thai documents.",
    )
    max_chars: int = Field(
        default=200_000,
        ge=1,
        description="Maximum collapsed character length for Thai documents.",
    )
    min_thai_affinity_hits: int = Field(
        default=2,
        ge=0,
        description="Minimum distinct Thai common function tokens required.",
    )
    affinity_tokens: list[str] = Field(
        default_factory=lambda: list(DEFAULT_THAI_AFFINITY_TOKENS),
        description="Thai common function tokens checked for linguistic affinity.",
    )
    filter_gambling_seo: bool = Field(
        default=True,
        description="Drop Thai online gambling and SEO spam documents.",
    )
    gambling_seo_terms: list[str] = Field(
        default_factory=lambda: list(DEFAULT_STRONG_GAMBLING_SEO_TERMS),
        description="Strong Thai gambling/SEO promotional phrases (weight 2 each).",
    )
    general_gambling_terms: list[str] = Field(
        default_factory=lambda: list(DEFAULT_GENERAL_GAMBLING_TERMS),
        description="General Thai gambling terms (weight 1 each).",
    )
    gambling_seo_score_threshold: int = Field(
        default=2,
        ge=1,
        description="Weighted gambling/SEO hit score at or above which a document is dropped.",
    )
    max_symbol_ratio: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Maximum ratio of non-standard noise symbols to non-whitespace characters.",
    )
    max_same_thai_char_run: int = Field(
        default=6,
        ge=2,
        description="Reject documents containing >= this many identical Thai characters in a row.",
    )
    max_duplicate_line_ratio: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="Maximum fraction of duplicate non-empty lines (checked when >=4 lines).",
    )

    @model_validator(mode="after")
    def _validate_bounds(self) -> ThaiHeuristicsParams:
        if self.min_chars > self.max_chars:
            raise ValueError(
                f"min_chars ({self.min_chars}) cannot exceed max_chars ({self.max_chars})"
            )
        return self


class ThaiHeuristicsFilter(CleanerPlugin):
    name = "thai_heuristics"

    def __init__(
        self,
        *,
        min_chars: int = 120,
        max_chars: int = 200_000,
        min_thai_affinity_hits: int = 2,
        affinity_tokens: list[str] | None = None,
        filter_gambling_seo: bool = True,
        gambling_seo_terms: list[str] | None = None,
        general_gambling_terms: list[str] | None = None,
        gambling_seo_score_threshold: int = 2,
        max_symbol_ratio: float = 0.25,
        max_same_thai_char_run: int = 6,
        max_duplicate_line_ratio: float = 0.35,
    ) -> None:
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.min_thai_affinity_hits = min_thai_affinity_hits
        self.affinity_tokens = tuple(
            affinity_tokens if affinity_tokens is not None else DEFAULT_THAI_AFFINITY_TOKENS
        )
        self.filter_gambling_seo = filter_gambling_seo
        self.strong_gambling_terms = tuple(
            t.lower()
            for t in (
                gambling_seo_terms
                if gambling_seo_terms is not None
                else DEFAULT_STRONG_GAMBLING_SEO_TERMS
            )
        )
        self.general_gambling_terms = tuple(
            t.lower()
            for t in (
                general_gambling_terms
                if general_gambling_terms is not None
                else DEFAULT_GENERAL_GAMBLING_TERMS
            )
        )
        self.gambling_seo_score_threshold = gambling_seo_score_threshold
        self.max_symbol_ratio = max_symbol_ratio
        self.max_same_thai_char_run = max_same_thai_char_run
        self.max_duplicate_line_ratio = max_duplicate_line_ratio
        self._same_char_run_re = regex.compile(
            rf"([\u0E01-\u0E4E])\1{{{max_same_thai_char_run - 1},}}"
        )

    def process(self, doc: Document) -> Document | None:
        return self.process_with_reason(doc)[0]

    def process_with_reason(self, doc: Document) -> tuple[Document | None, str | None]:
        text = doc.text
        collapsed = _WS_COLLAPSE_RE.sub(" ", text).strip()
        char_len = len(collapsed)

        if char_len < self.min_chars:
            return None, "too_short"
        if char_len > self.max_chars:
            return None, "too_long"

        non_ws_len = len(_WS_COLLAPSE_RE.sub("", text))
        if non_ws_len == 0:
            return None, "too_short"

        if self.min_thai_affinity_hits > 0:
            hits = sum(1 for tok in self.affinity_tokens if tok in text)
            if hits < self.min_thai_affinity_hits:
                return None, "low_thai_affinity"

        if self.filter_gambling_seo:
            lowered = text.lower()
            score = 0
            for term in self.strong_gambling_terms:
                if term in lowered:
                    score += 2
                    if score >= self.gambling_seo_score_threshold:
                        return None, "gambling_seo_spam"
            for term in self.general_gambling_terms:
                if term in lowered:
                    score += 1
                    if score >= self.gambling_seo_score_threshold:
                        return None, "gambling_seo_spam"

        if self.max_symbol_ratio < 1.0:
            symbol_count = len(_SYMBOL_NOISE_RE.findall(text))
            if (symbol_count / non_ws_len) > self.max_symbol_ratio:
                return None, "excessive_symbols"

        if self._same_char_run_re.search(text):
            return None, "excessive_char_repetition"

        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if len(lines) >= 4:
            counts = Counter(lines)
            dup_lines = sum(c - 1 for c in counts.values() if c > 1)
            if (dup_lines / len(lines)) > self.max_duplicate_line_ratio:
                return None, "duplicate_lines"

        return doc, None
