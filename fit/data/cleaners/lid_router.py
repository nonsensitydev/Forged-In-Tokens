"""Streaming Language ID (LID) classifier and per-language cleaner sub-pipeline router."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import regex
from pydantic import Field

from fit.core.registry import CLEANER_REGISTRY, StrictParams
from fit.data.cleaners.base import CleanerPlugin, count_script_chars
from fit.data.cleaners.english_heuristics import ENGLISH_STOPWORDS
from fit.data.cleaners.thai_heuristics import DEFAULT_THAI_AFFINITY_TOKENS
from fit.data.records import Document

_LATIN_WORD_RE = regex.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*")
_CONF_BINS: tuple[str, ...] = (
    "0.0-0.1",
    "0.1-0.2",
    "0.2-0.3",
    "0.3-0.4",
    "0.4-0.5",
    "0.5-0.6",
    "0.6-0.7",
    "0.7-0.8",
    "0.8-0.9",
    "0.9-1.0",
)


def _conf_bin_label(confidence: float) -> str:
    idx = min(9, max(0, int(confidence * 10)))
    return _CONF_BINS[idx]


@dataclass(slots=True)
class _RouteStepStats:
    name: str
    plugin: CleanerPlugin
    input_docs: int = 0
    kept_docs: int = 0
    dropped_docs: int = 0
    drop_reasons: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "input_docs": self.input_docs,
            "kept_docs": self.kept_docs,
            "dropped_docs": self.dropped_docs,
            "drop_reasons": dict(sorted(self.drop_reasons.items())),
            "details": self.plugin.stats(),
        }


@dataclass(slots=True)
class _RouteFunnel:
    lang: str
    steps: list[_RouteStepStats]
    input_docs: int = 0
    kept_docs: int = 0
    dropped_docs: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_docs": self.input_docs,
            "kept_docs": self.kept_docs,
            "dropped_docs": self.dropped_docs,
            "retention_rate": round(self.kept_docs / self.input_docs, 6)
            if self.input_docs
            else 0.0,
            "steps": [s.to_dict() for s in self.steps],
        }


def classify_language_heuristic(
    text: str,
    *,
    mixed_min_script_ratio: float = 0.15,
) -> tuple[str, float]:
    """Zero-dependency Unicode script + stopword/affinity LID classifier.

    Returns ``(detected_lang, confidence)`` where ``detected_lang`` is one of
    ``"th"``, ``"en"``, ``"mixed"``, or ``"other"`` and ``confidence`` is in ``[0.0, 1.0]``.
    """
    counts = count_script_chars(text)
    thai = counts["thai"]
    latin = counts["latin"]
    other_alpha = counts["other_letter"]
    total_alpha = thai + latin + other_alpha

    if total_alpha == 0:
        return "other", 0.0

    thai_r = thai / total_alpha
    latin_r = latin / total_alpha
    other_r = other_alpha / total_alpha

    # Non-Thai / non-Latin dominant scripts (CJK, Cyrillic, Arabic, etc.)
    if other_r >= 0.25 and other_r >= max(thai_r, latin_r):
        return "other", round(min(0.99, 0.55 + 0.44 * other_r), 4)

    thai_affinity_hits = sum(1 for tok in DEFAULT_THAI_AFFINITY_TOKENS if tok in text)
    latin_words = [w.lower() for w in _LATIN_WORD_RE.findall(text)]
    en_stop_hits = sum(1 for w in latin_words if w in ENGLISH_STOPWORDS)
    en_stop_distinct = len({w for w in latin_words if w in ENGLISH_STOPWORDS})
    en_stop_ratio = en_stop_hits / len(latin_words) if latin_words else 0.0
    ascii_purity = counts["ascii_latin"] / latin if latin else 0.0

    # Bilingual Thai + English code-switching detection.
    if (
        thai_r >= mixed_min_script_ratio
        and latin_r >= mixed_min_script_ratio
        and (thai_r + latin_r) >= 0.80
        and thai >= 6
        and latin >= 6
    ):
        # Reward balanced bilingual signal + linguistic affinity; penalize non-ASCII Latin.
        script_coverage = thai_r + latin_r
        balance = 1.0 - abs(thai_r - latin_r)
        affinity_bonus = 0.0
        if thai_affinity_hits >= 1:
            affinity_bonus += 0.08
        if en_stop_distinct >= 1 or ascii_purity >= 0.92:
            affinity_bonus += 0.07
        conf = min(0.98, max(0.35, 0.55 * script_coverage + 0.28 * balance + affinity_bonus))
        if ascii_purity < 0.75:
            conf *= 0.7
        return "mixed", round(conf, 4)

    # Thai dominant.
    if thai_r >= 0.70 and thai_r >= latin_r:
        affinity_boost = min(0.14, thai_affinity_hits * 0.04)
        conf = min(0.99, 0.55 + 0.30 * thai_r + affinity_boost)
        return "th", round(conf, 4)

    # English (Latin dominant) — guard against French/German/Spanish/gibberish via ASCII purity + stopwords.
    if latin_r >= 0.70 and latin_r > thai_r:
        if len(latin_words) >= 5 and en_stop_distinct == 0:
            # Latin text with zero English stopwords is likely another language or gibberish.
            conf = round(max(0.10, 0.30 * ascii_purity * latin_r), 4)
            return ("other", round(1.0 - conf, 4)) if ascii_purity < 0.88 else ("en", conf)
        if ascii_purity < 0.85 and en_stop_ratio < 0.05:
            return "other", round(min(0.90, 0.50 + (1.0 - ascii_purity)), 4)

        stop_score = min(1.0, (en_stop_distinct / 4.0) * 0.6 + min(en_stop_ratio / 0.12, 1.0) * 0.4)
        conf = min(0.99, 0.40 * latin_r + 0.25 * ascii_purity + 0.34 * stop_score)
        return "en", round(conf, 4)

    # Borderline / mixed noise with significant other scripts.
    if thai_r > latin_r and thai_r >= 0.50:
        return "th", round(min(0.75, 0.40 + 0.35 * thai_r), 4)
    if latin_r > thai_r and latin_r >= 0.50 and (en_stop_distinct >= 1 or len(latin_words) < 5):
        return "en", round(min(0.75, 0.35 + 0.35 * latin_r * ascii_purity), 4)
    return "other", round(min(0.90, max(other_r, 0.35)), 4)


class LidRouterParams(StrictParams):
    backend: Literal["auto", "heuristic", "fasttext"] = Field(
        default="auto",
        description="LID backend: 'fasttext' if installed with model path, otherwise zero-dep heuristic.",
    )
    fasttext_model_path: str | None = Field(
        default=None,
        description="Optional path to a fastText LID binary (e.g. lid.176.bin).",
    )
    min_confidence: float = Field(
        default=0.45,
        ge=0.0,
        le=1.0,
        description="Minimum LID confidence required to route and retain a document.",
    )
    allow_mixed_th_en: bool = Field(
        default=True,
        description="Allow bilingual Thai+English code-switched documents.",
    )
    mixed_min_script_ratio: float = Field(
        default=0.15,
        gt=0.0,
        lt=0.5,
        description="Minimum alphabetic share of BOTH Thai and Latin to classify as 'mixed'.",
    )
    drop_other: bool = Field(
        default=True,
        description="Drop documents classified as 'other' (non-Thai/English).",
    )
    drop_unrouted: bool = Field(
        default=False,
        description="Drop documents whose detected language has no configured route sub-pipeline.",
    )
    routes: dict[str, list[str | dict[str, Any]]] = Field(
        default_factory=dict,
        description="Mapping from language ('th', 'en', 'mixed') to ordered cleaner sub-pipelines.",
    )


class LidRouterCleaner(CleanerPlugin):
    name = "lid_router"

    def __init__(
        self,
        *,
        backend: Literal["auto", "heuristic", "fasttext"] = "auto",
        fasttext_model_path: str | None = None,
        min_confidence: float = 0.45,
        allow_mixed_th_en: bool = True,
        mixed_min_script_ratio: float = 0.15,
        drop_other: bool = True,
        drop_unrouted: bool = False,
        routes: dict[str, list[str | dict[str, Any]]] | None = None,
    ) -> None:
        self.min_confidence = min_confidence
        self.allow_mixed_th_en = allow_mixed_th_en
        self.mixed_min_script_ratio = mixed_min_script_ratio
        self.drop_other = drop_other
        self.drop_unrouted = drop_unrouted
        self.last_classified_lang: str = "other"

        self._ft_model: Any = None
        self._active_backend: str = "heuristic"
        self._fallback_reason: str | None = None

        if backend in ("auto", "fasttext"):
            self._init_fasttext(backend=backend, model_path=fasttext_model_path)

        self._routes: dict[str, _RouteFunnel] = {}
        try:
            for lang_key, step_specs in (routes or {}).items():
                built_steps: list[_RouteStepStats] = []
                for item in step_specs:
                    if isinstance(item, str):
                        step_name = item
                        params: dict[str, Any] = {}
                        enabled = True
                    elif isinstance(item, dict):
                        raw = dict(item)
                        step_name = raw.pop("name", "")
                        enabled = bool(raw.pop("enabled", True))
                        params = raw
                    else:
                        raise TypeError(
                            f"Invalid route step for language {lang_key!r}: {type(item).__name__}"
                        )
                    if not enabled:
                        continue
                    if step_name == self.name:
                        raise ValueError("lid_router cannot recursively route to itself")
                    plugin = CLEANER_REGISTRY.create(step_name, **params)
                    if not isinstance(plugin, CleanerPlugin):
                        raise TypeError(f"Route plugin {step_name!r} is not a CleanerPlugin")
                    built_steps.append(_RouteStepStats(name=step_name, plugin=plugin))
                self._routes[lang_key] = _RouteFunnel(lang=lang_key, steps=built_steps)
        except Exception:
            self.close()
            raise

        self._detected_counts: dict[str, int] = {"th": 0, "en": 0, "mixed": 0, "other": 0}
        self._conf_histograms: dict[str, dict[str, int]] = {
            lang: {b: 0 for b in _CONF_BINS} for lang in ("th", "en", "mixed", "other")
        }

    def _init_fasttext(self, *, backend: str, model_path: str | None) -> None:
        if not model_path:
            if backend == "fasttext":
                raise ValueError("fasttext backend requires fasttext_model_path")
            self._active_backend = "heuristic"
            self._fallback_reason = "no_fasttext_model_path"
            return
        if not Path(model_path).is_file():
            if backend == "fasttext":
                raise FileNotFoundError(f"fastText model not found: {model_path}")
            self._active_backend = "heuristic_fallback"
            self._fallback_reason = f"missing_model:{model_path}"
            return
        try:
            import fasttext  # type: ignore[import-not-found]
        except ImportError:
            if backend == "fasttext":
                raise ImportError("fasttext package is not installed") from None
            self._active_backend = "heuristic_fallback"
            self._fallback_reason = "fasttext_not_installed"
            return
        self._ft_model = fasttext.load_model(str(model_path))
        self._active_backend = "fasttext"

    def _classify(self, text: str) -> tuple[str, float]:
        # Even with fastText, check bilingual TH+EN script mixing first because fastText
        # only predicts monolingual labels and would misclassify code-switched prose.
        h_lang, h_conf = classify_language_heuristic(
            text, mixed_min_script_ratio=self.mixed_min_script_ratio
        )
        if self._ft_model is None or h_lang == "mixed":
            return h_lang, h_conf

        single_line = " ".join(text.splitlines()).strip()
        if not single_line:
            return "other", 0.0
        labels, probs = self._ft_model.predict(single_line, k=1)
        if not labels:
            return "other", 0.0
        raw_label = str(labels[0]).replace("__label__", "").lower()
        conf = float(probs[0])
        if raw_label == "th":
            return "th", round(conf, 4)
        if raw_label == "en":
            return "en", round(conf, 4)
        return "other", round(conf, 4)

    def process(self, doc: Document) -> Document | None:
        return self.process_with_reason(doc)[0]

    def process_with_reason(self, doc: Document) -> tuple[Document | None, str | None]:
        detected_lang, confidence = self._classify(doc.text)
        self.last_classified_lang = detected_lang
        self._detected_counts[detected_lang] = self._detected_counts.get(detected_lang, 0) + 1
        hist = self._conf_histograms.setdefault(detected_lang, {b: 0 for b in _CONF_BINS})
        hist[_conf_bin_label(confidence)] += 1

        if detected_lang == "other" and self.drop_other:
            return None, "lid_other_language"
        if detected_lang == "mixed" and not self.allow_mixed_th_en:
            return None, "lid_mixed_disallowed"
        if confidence < self.min_confidence:
            return None, "lid_low_confidence"

        tagged = replace(doc, lang=detected_lang, confidence=confidence)
        funnel = self._routes.get(detected_lang)
        if funnel is None:
            if self.drop_unrouted:
                return None, f"lid_unrouted:{detected_lang}"
            return tagged, None

        funnel.input_docs += 1
        current: Document | None = tagged
        for step in funnel.steps:
            assert current is not None
            step.input_docs += 1
            nxt, reason = step.plugin.process_with_reason(current)
            if nxt is None:
                step.dropped_docs += 1
                rkey = reason or "filtered"
                step.drop_reasons[rkey] = step.drop_reasons.get(rkey, 0) + 1
                funnel.dropped_docs += 1
                return None, f"route:{detected_lang}:{step.name}:{rkey}"
            step.kept_docs += 1
            current = nxt

        funnel.kept_docs += 1
        return current, None

    def stats(self) -> dict[str, Any]:
        return {
            "active_backend": self._active_backend,
            "fallback_reason": self._fallback_reason,
            "detected_counts": dict(self._detected_counts),
            "confidence_histograms": {
                lang: dict(bins) for lang, bins in self._conf_histograms.items()
            },
            "routes": {lang: funnel.to_dict() for lang, funnel in sorted(self._routes.items())},
        }

    def close(self) -> None:
        for funnel in self._routes.values():
            for step in funnel.steps:
                step.plugin.close()
