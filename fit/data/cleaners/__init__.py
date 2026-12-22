"""Built-in corpus cleaner plugins and streaming PipelineRunner."""

from __future__ import annotations

from typing import Any

from fit.core.registry import CLEANER_REGISTRY
from fit.data.cleaners.base import CleanerPlugin, PipelineRunner, count_script_chars
from fit.data.cleaners.custom_expr import (
    CustomExprFilter,
    CustomExprFilterParams,
    CustomRegexFilter,
    CustomRegexFilterParams,
    SafeExpressionEvaluator,
    UnsafeExpressionError,
    compile_to_polars_expr,
    parse_safe_expression,
)
from fit.data.cleaners.english_heuristics import (
    EnglishGopherFinewebCleaner,
    EnglishGopherFinewebParams,
)
from fit.data.cleaners.lid_router import (
    LidRouterCleaner,
    LidRouterParams,
    classify_language_heuristic,
)
from fit.data.cleaners.minhash_lsh import MinHashLshCleaner, MinHashLshParams
from fit.data.cleaners.quality_filters import (
    CharNgramRepParams,
    LengthBoundsFilter,
    LengthBoundsParams,
    NgramRepetitionFilter,
    NgramRepetitionParams,
    ScriptRatioFilter,
    ScriptRatioParams,
    WordNgramRepParams,
)
from fit.data.cleaners.thai_heuristics import ThaiHeuristicsFilter, ThaiHeuristicsParams
from fit.data.cleaners.thai_unicode import (
    StripZeroWidthCleaner,
    StripZeroWidthParams,
    ThaiNfcCleaner,
    ThaiNfcParams,
    ThaiToneNormalizeCleaner,
    ThaiToneNormalizeParams,
    Tis620MojibakeFilter,
    Tis620MojibakeParams,
    UnicodeNfcCleaner,
    UnicodeNfcParams,
)


def _char_ngram_rep_factory(**kwargs: Any) -> NgramRepetitionFilter:
    return NgramRepetitionFilter(plugin_name="char_ngram_rep", **kwargs)


def _word_ngram_rep_factory(**kwargs: Any) -> NgramRepetitionFilter:
    return NgramRepetitionFilter(plugin_name="word_ngram_rep", **kwargs)


def register_builtin_cleaners() -> None:
    """Register all built-in FIT corpus cleaners in CLEANER_REGISTRY (idempotent)."""
    entries = (
        (
            "unicode_nfc",
            UnicodeNfcCleaner,
            UnicodeNfcParams,
            "Normalize Unicode text to NFC form (and optionally normalize line endings).",
            ("en", "th", "th_en"),
        ),
        (
            "thai_nfc",
            ThaiNfcCleaner,
            ThaiNfcParams,
            "Apply Unicode NFC and compose decomposed Thai SARA AM (U+0E4D + U+0E32 -> U+0E33).",
            ("th", "th_en"),
        ),
        (
            "thai_tone_normalize",
            ThaiToneNormalizeCleaner,
            ThaiToneNormalizeParams,
            "Repair Thai tone-mark/vowel ordering, SARA AM tone order, double SARA E, and duplicate marks.",
            ("th", "th_en"),
        ),
        (
            "strip_zero_width",
            StripZeroWidthCleaner,
            StripZeroWidthParams,
            "Strip zero-width noise characters (U+200B/200C/200D/2060/FEFF) and invisible controls.",
            ("en", "th", "th_en"),
        ),
        (
            "tis620_mojibake",
            Tis620MojibakeFilter,
            Tis620MojibakeParams,
            "Reject documents corrupted by TIS-620/CP874/UTF-8 mojibake or U+FFFD replacement chars.",
            ("th", "th_en"),
        ),
        (
            "thai_heuristics",
            ThaiHeuristicsFilter,
            ThaiHeuristicsParams,
            "Non-whitespace Thai quality heuristics, function-token affinity, and gambling/SEO spam filter.",
            ("th", "th_en"),
        ),
        (
            "english_gopher_fineweb",
            EnglishGopherFinewebCleaner,
            EnglishGopherFinewebParams,
            "FineWeb/Gopher English word-level heuristics, stopword affinity, and web boilerplate stripper.",
            ("en", "th_en"),
        ),
        (
            "lid_router",
            LidRouterCleaner,
            LidRouterParams,
            "Streaming Thai/English/mixed LID classifier (fastText or zero-dep script fallback) with per-language route sub-pipelines.",
            ("th_en", "en", "th"),
        ),
        (
            "script_ratio",
            ScriptRatioFilter,
            ScriptRatioParams,
            "Filter documents by Thai, Latin, digit, and noise script character ratios.",
            ("en", "th", "th_en"),
        ),
        (
            "length_bounds",
            LengthBoundsFilter,
            LengthBoundsParams,
            "Filter documents by character, word, and UTF-8 byte length bounds.",
            ("en", "th", "th_en"),
        ),
        (
            "ngram_repetition",
            NgramRepetitionFilter,
            NgramRepetitionParams,
            "Unit-aware (word or char) n-gram repetition filter.",
            ("en", "th", "th_en"),
        ),
        (
            "char_ngram_rep",
            _char_ngram_rep_factory,
            CharNgramRepParams,
            "Thai-oriented character n-gram repetition filter preset (defaults: unit='char', n=12).",
            ("th", "th_en"),
        ),
        (
            "word_ngram_rep",
            _word_ngram_rep_factory,
            WordNgramRepParams,
            "English-oriented word n-gram repetition filter preset (defaults: unit='word', n=5).",
            ("en", "th_en"),
        ),
        (
            "minhash_lsh",
            MinHashLshCleaner,
            MinHashLshParams,
            "Disk-backed, memory-bounded, script-aware MinHash LSH deduplicator with cluster rehydration.",
            ("en", "th", "th_en"),
        ),
        (
            "custom_regex_filter",
            CustomRegexFilter,
            CustomRegexFilterParams,
            "Safe researcher regex filter/replacer (with ReDoS timeout) and optional safe AST expression.",
            ("en", "th", "th_en"),
        ),
        (
            "custom_expr_filter",
            CustomExprFilter,
            CustomExprFilterParams,
            "Safe restricted-AST / Polars-compatible researcher boolean expression filter (no eval).",
            ("en", "th", "th_en"),
        ),
    )

    for name, factory, params_model, description, languages in entries:
        if name not in CLEANER_REGISTRY:
            CLEANER_REGISTRY.register(
                name,
                factory,
                params_model,
                description,
                languages=languages,
            )


register_builtin_cleaners()

__all__ = [
    "CharNgramRepParams",
    "CleanerPlugin",
    "CustomExprFilter",
    "CustomExprFilterParams",
    "CustomRegexFilter",
    "CustomRegexFilterParams",
    "EnglishGopherFinewebCleaner",
    "EnglishGopherFinewebParams",
    "LengthBoundsFilter",
    "LengthBoundsParams",
    "LidRouterCleaner",
    "LidRouterParams",
    "MinHashLshCleaner",
    "MinHashLshParams",
    "NgramRepetitionFilter",
    "NgramRepetitionParams",
    "PipelineRunner",
    "SafeExpressionEvaluator",
    "ScriptRatioFilter",
    "ScriptRatioParams",
    "StripZeroWidthCleaner",
    "StripZeroWidthParams",
    "ThaiHeuristicsFilter",
    "ThaiHeuristicsParams",
    "ThaiNfcCleaner",
    "ThaiNfcParams",
    "ThaiToneNormalizeCleaner",
    "ThaiToneNormalizeParams",
    "Tis620MojibakeFilter",
    "Tis620MojibakeParams",
    "UnicodeNfcCleaner",
    "UnicodeNfcParams",
    "UnsafeExpressionError",
    "WordNgramRepParams",
    "classify_language_heuristic",
    "compile_to_polars_expr",
    "count_script_chars",
    "parse_safe_expression",
    "register_builtin_cleaners",
]
