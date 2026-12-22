"""Rust `tokenizers` BPE/Unigram lab, script-isolated pre-tokenizers, and Tokenization Tax audit."""

from __future__ import annotations

import heapq
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import regex
from pydantic import Field, field_validator, model_validator
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from fit.core.progress import ProgressCallback
from fit.core.registry import PRETOKENIZER_REGISTRY, TOKENIZER_REGISTRY, StrictParams
from fit.data.records import Document

DEFAULT_SPECIAL_TOKENS: tuple[str, str, str, str] = ("<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>")

# Thai letters, vowels, tone marks, and diacritics (excluding Thai digits U+0E50-U+0E59
# and punctuation U+0E4F/U+0E5A/U+0E5B so digits chunk cleanly as 1..3 digits).
_THAI_RUN_CLASS = r"\u0E01-\u0E3A\u0E40-\u0E4E"
_THAI_CHAR_RE = regex.compile(rf"[{_THAI_RUN_CLASS}]")
_LATIN_CHAR_RE = regex.compile(r"\p{Latin}")
_DIGIT_CHAR_RE = regex.compile(r"\p{N}")
_BYTE_FALLBACK_TOKEN_RE = regex.compile(r"^<0x[0-9A-Fa-f]{2}>$")


def _build_gpt2_byte_to_unicode() -> dict[int, str]:
    """Exact GPT-2 / HuggingFace ByteLevel byte-to-unicode bijection."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs, strict=True)}


_BYTE_TO_UNICODE: dict[int, str] = _build_gpt2_byte_to_unicode()
_UNICODE_TO_BYTE: dict[str, int] = {ch: b for b, ch in _BYTE_TO_UNICODE.items()}
_BYTE_LEVEL_ALPHABET: list[str] = [_BYTE_TO_UNICODE[b] for b in range(256)]
_BYTE_LEVEL_CHAR_SET: frozenset[str] = frozenset(_BYTE_LEVEL_ALPHABET)


def _decode_byte_level_token(token: str) -> bytes | None:
    """Invert ByteLevel Unicode mapping back to raw UTF-8 bytes, or None if not ByteLevel."""
    out = bytearray()
    for ch in token:
        b = _UNICODE_TO_BYTE.get(ch)
        if b is None:
            return None
        out.append(b)
    return bytes(out)


def _is_byte_level_tokenizer(tokenizer: Tokenizer) -> bool:
    """Detect whether the tokenizer uses a ByteLevel decoder."""
    try:
        state = json.loads(tokenizer.to_str())
    except (ValueError, TypeError):
        return False
    decoder = state.get("decoder")
    if not isinstance(decoder, dict):
        return False
    if decoder.get("type") == "ByteLevel":
        return True
    if decoder.get("type") == "Sequence":
        return any(
            isinstance(sub, dict) and sub.get("type") == "ByteLevel"
            for sub in decoder.get("decoders", [])
        )
    return False


def _validate_special_tokens(tokens: list[str]) -> list[str]:
    if len(tokens) < 4:
        raise ValueError(
            "special_tokens must contain at least 4 tokens in order [bos, eos, pad, unk]"
        )
    cleaned: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        if not isinstance(tok, str) or not tok.strip():
            raise ValueError(f"Invalid special token {tok!r}: must be a non-empty string")
        if tok in seen:
            raise ValueError(f"Duplicate special token {tok!r}")
        seen.add(tok)
        cleaned.append(tok)
    return cleaned


def _truncate_utf8_bytes(text: str, max_bytes: int) -> str:
    """Truncate string cleanly at a valid UTF-8 codepoint boundary <= max_bytes."""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    cut = raw[:max_bytes]
    while cut:
        try:
            return cut.decode("utf-8")
        except UnicodeDecodeError:
            cut = cut[:-1]
    return ""


# ---------------------------------------------------------------------------
# Serializable Rust Pre-Tokenizers (PRETOKENIZER_REGISTRY)
# ---------------------------------------------------------------------------


class PreTokenizerParams(StrictParams):
    digit_chunk_max: int = Field(
        default=3,
        ge=1,
        le=6,
        description="Maximum consecutive digits grouped into one pre-token chunk.",
    )


def gpt4_en_pattern(digit_chunk_max: int = 3) -> str:
    """English GPT-4-style regex: contractions, space-prefixed Latin, 1-N digits, no Thai-Latin glue."""
    return (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        rf"|[{_THAI_RUN_CLASS}]+"
        r"| ?\p{Latin}+"
        rf"|\p{{N}}{{1,{digit_chunk_max}}}"
        rf"| ?[^\s\p{{Latin}}{_THAI_RUN_CLASS}\p{{N}}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    )


def thai_native_pattern(digit_chunk_max: int = 3) -> str:
    """Thai-native regex: isolates Thai runs, punctuation, newlines, 1-N digits without space words."""
    return (
        rf"[{_THAI_RUN_CLASS}]+"
        r"|\p{Latin}+"
        rf"|\p{{N}}{{1,{digit_chunk_max}}}"
        rf"|[^\s{_THAI_RUN_CLASS}\p{{Latin}}\p{{N}}]+"
        r"|\r?\n+"
        r"|\s+"
    )


def bilingual_script_isolated_pattern(digit_chunk_max: int = 3) -> str:
    """Bilingual TH+EN regex: isolates Thai runs from space-prefixed Latin runs and 1-N digits."""
    return (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        rf"|[{_THAI_RUN_CLASS}]+"
        r"| ?\p{Latin}+"
        rf"|\p{{N}}{{1,{digit_chunk_max}}}"
        rf"|[^\s\p{{Latin}}{_THAI_RUN_CLASS}\p{{N}}]+"
        r"|\r?\n+"
        r"|\s+(?!\S)"
        r"|\s+"
    )


def build_gpt4_en_pretokenizer(digit_chunk_max: int = 3) -> pre_tokenizers.PreTokenizer:
    return pre_tokenizers.Split(Regex(gpt4_en_pattern(digit_chunk_max)), behavior="isolated")


def build_thai_native_pretokenizer(digit_chunk_max: int = 3) -> pre_tokenizers.PreTokenizer:
    return pre_tokenizers.Split(Regex(thai_native_pattern(digit_chunk_max)), behavior="isolated")


def build_bilingual_script_isolated_pretokenizer(
    digit_chunk_max: int = 3,
) -> pre_tokenizers.PreTokenizer:
    return pre_tokenizers.Split(
        Regex(bilingual_script_isolated_pattern(digit_chunk_max)), behavior="isolated"
    )


PRETOKENIZER_REGISTRY.register(
    "gpt4_en",
    build_gpt4_en_pretokenizer,
    PreTokenizerParams,
    "GPT-4-style English pre-tokenizer with contractions, space-prefixed Latin words, and 1-3 digit chunks.",
    languages=("en",),
)
PRETOKENIZER_REGISTRY.register(
    "thai_native",
    build_thai_native_pretokenizer,
    PreTokenizerParams,
    "Thai-native pre-tokenizer isolating Thai script runs, punctuation, newlines, and 1-3 digit chunks.",
    languages=("th",),
)
PRETOKENIZER_REGISTRY.register(
    "bilingual_script_isolated",
    build_bilingual_script_isolated_pretokenizer,
    PreTokenizerParams,
    "Bilingual Thai+English pre-tokenizer isolating Thai runs from space-prefixed Latin runs and digits with zero cross-script glue.",
    languages=("th", "en", "mixed"),
)


# ---------------------------------------------------------------------------
# Tokenizer Algorithm Plugins (TOKENIZER_REGISTRY)
# ---------------------------------------------------------------------------


class ByteLevelBPEParams(StrictParams):
    vocab_size: int = Field(default=32768, gt=0)
    special_tokens: list[str] = Field(default_factory=lambda: list(DEFAULT_SPECIAL_TOKENS))
    byte_fallback: bool = True
    min_frequency: int = Field(default=2, ge=1)
    max_token_length: int | None = Field(default=None, ge=1)

    @field_validator("special_tokens")
    @classmethod
    def _check_specials(cls, value: list[str]) -> list[str]:
        return _validate_special_tokens(value)

    @model_validator(mode="after")
    def _check_vocab_bounds(self) -> ByteLevelBPEParams:
        min_vocab = len(self.special_tokens) + (256 if self.byte_fallback else 1)
        if self.vocab_size < min_vocab:
            raise ValueError(
                f"vocab_size ({self.vocab_size}) must be >= {min_vocab} "
                f"(len(special_tokens)={len(self.special_tokens)}, byte_fallback={self.byte_fallback})"
            )
        return self


class UnigramLMParams(StrictParams):
    vocab_size: int = Field(default=32768, gt=0)
    special_tokens: list[str] = Field(default_factory=lambda: list(DEFAULT_SPECIAL_TOKENS))
    byte_fallback: bool = True
    shrinking_factor: float = Field(default=0.75, gt=0.0, lt=1.0)
    max_piece_length: int = Field(default=48, ge=1)
    n_sub_iterations: int = Field(default=2, ge=1)

    @field_validator("special_tokens")
    @classmethod
    def _check_specials(cls, value: list[str]) -> list[str]:
        return _validate_special_tokens(value)

    @model_validator(mode="after")
    def _check_vocab_bounds(self) -> UnigramLMParams:
        min_vocab = len(self.special_tokens) + (256 if self.byte_fallback else 1)
        if self.vocab_size < min_vocab:
            raise ValueError(
                f"vocab_size ({self.vocab_size}) must be >= {min_vocab} "
                f"(len(special_tokens)={len(self.special_tokens)}, byte_fallback={self.byte_fallback})"
            )
        return self


def _compose_pretokenizer(
    script_pretokenizer: pre_tokenizers.PreTokenizer,
) -> pre_tokenizers.PreTokenizer:
    return pre_tokenizers.Sequence(
        [
            script_pretokenizer,
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ]
    )


def _verify_special_token_order(tokenizer: Tokenizer, special_tokens: list[str]) -> dict[str, int]:
    ids: dict[str, int] = {}
    for expected_id, tok in enumerate(special_tokens):
        actual_id = tokenizer.token_to_id(tok)
        if actual_id != expected_id:
            raise RuntimeError(
                f"Special token {tok!r} expected at ID {expected_id}, got {actual_id}"
            )
        ids[tok] = actual_id
    return ids


@dataclass(frozen=True, slots=True)
class ByteLevelBPETrainerSpec:
    vocab_size: int
    special_tokens: list[str]
    byte_fallback: bool
    min_frequency: int
    max_token_length: int | None

    def train(
        self,
        texts: Iterable[str],
        script_pretokenizer: pre_tokenizers.PreTokenizer,
    ) -> Tokenizer:
        unk_token = self.special_tokens[3]
        tokenizer = Tokenizer(models.BPE(unk_token=unk_token))
        tokenizer.pre_tokenizer = _compose_pretokenizer(script_pretokenizer)
        tokenizer.decoder = decoders.ByteLevel()

        trainer_kwargs: dict[str, Any] = {
            "vocab_size": self.vocab_size,
            "min_frequency": self.min_frequency,
            "special_tokens": list(self.special_tokens),
            "initial_alphabet": list(_BYTE_LEVEL_ALPHABET) if self.byte_fallback else [],
            "show_progress": False,
        }
        if self.max_token_length is not None:
            trainer_kwargs["max_token_length"] = self.max_token_length
        trainer = trainers.BpeTrainer(**trainer_kwargs)
        tokenizer.train_from_iterator(texts, trainer=trainer)
        _verify_special_token_order(tokenizer, self.special_tokens)
        # Verify full Rust JSON serialization roundtrip immediately.
        return Tokenizer.from_str(tokenizer.to_str())


def _canonicalize_unigram_tokenizer(
    tokenizer: Tokenizer,
    special_tokens: list[str],
) -> Tokenizer:
    """Canonicalize Unigram vocab ordering and fallback scores for bit-exact repeatability.

    Rust `tokenizers`'s `UnigramTrainer::finalize()` iterates zero-frequency required
    single-character tokens (both unseen `initial_alphabet` bytes and pruned chars) from a
    randomized `HashSet` and assigns decreasing dummy scores (`base - 0.0001 * k`).
    Collapsing that synthetic `-0.0001` single-char progression to its deterministic base
    score and sorting ties lexicographically guarantees bit-exact identical IDs and SHA-256.
    """
    state = json.loads(tokenizer.to_str())
    vocab: list[list[Any]] = state["model"]["vocab"]
    n_specials = len(special_tokens)
    head = vocab[:n_specials]
    tail = [[str(piece), float(score)] for piece, score in vocab[n_specials:]]

    # Identify synthetic `-0.0001`-step single-character progression emitted by UnigramTrainer.
    single_chars = sorted(
        ((idx, piece, score) for idx, (piece, score) in enumerate(tail) if len(piece) == 1),
        key=lambda item: -item[2],
    )
    collapsed_indices: set[int] = set()
    prog_base_score: float | None = None
    if len(single_chars) >= 2:
        # Walk backwards from the lowest-scoring single char while consecutive steps == 0.0001.
        run_end = len(single_chars) - 1
        run_start = run_end
        while run_start > 0:
            step = single_chars[run_start - 1][2] - single_chars[run_start][2]
            if abs(step - 0.0001) < 1e-7:
                run_start -= 1
            else:
                break
        if run_start < run_end:
            prog_base_score = single_chars[run_start][2]
            for pos in range(run_start, run_end + 1):
                collapsed_indices.add(single_chars[pos][0])

    canonical_tail: list[list[Any]] = []
    for idx, (piece, score) in enumerate(tail):
        if idx in collapsed_indices and prog_base_score is not None:
            norm_score = round(prog_base_score, 9)
        else:
            norm_score = round(score, 9)
        canonical_tail.append([piece, norm_score])

    canonical_tail.sort(key=lambda item: (-item[1], item[0]))
    state["model"]["vocab"] = head + canonical_tail
    rebuilt = Tokenizer.from_str(json.dumps(state, ensure_ascii=False))
    _verify_special_token_order(rebuilt, special_tokens)
    return rebuilt


@dataclass(frozen=True, slots=True)
class UnigramLMTrainerSpec:
    vocab_size: int
    special_tokens: list[str]
    byte_fallback: bool
    shrinking_factor: float
    max_piece_length: int
    n_sub_iterations: int

    def train(
        self,
        texts: Iterable[str],
        script_pretokenizer: pre_tokenizers.PreTokenizer,
    ) -> Tokenizer:
        unk_token = self.special_tokens[3]
        tokenizer = Tokenizer(models.Unigram())
        tokenizer.pre_tokenizer = _compose_pretokenizer(script_pretokenizer)
        tokenizer.decoder = decoders.ByteLevel()

        trainer = trainers.UnigramTrainer(
            vocab_size=self.vocab_size,
            special_tokens=list(self.special_tokens),
            unk_token=unk_token,
            initial_alphabet=list(_BYTE_LEVEL_ALPHABET) if self.byte_fallback else [],
            shrinking_factor=self.shrinking_factor,
            max_piece_length=self.max_piece_length,
            n_sub_iterations=self.n_sub_iterations,
            show_progress=False,
        )
        tokenizer.train_from_iterator(texts, trainer=trainer)
        return _canonicalize_unigram_tokenizer(tokenizer, self.special_tokens)


def _create_byte_level_bpe(**params: Any) -> ByteLevelBPETrainerSpec:
    return ByteLevelBPETrainerSpec(**params)


def _create_unigram_lm(**params: Any) -> UnigramLMTrainerSpec:
    return UnigramLMTrainerSpec(**params)


TOKENIZER_REGISTRY.register(
    "byte_level_bpe",
    _create_byte_level_bpe,
    ByteLevelBPEParams,
    "Byte-level BPE tokenizer (Rust tokenizers) with lossless UTF-8 roundtrip and deterministic merges.",
    languages=("en", "th", "mixed"),
)
TOKENIZER_REGISTRY.register(
    "unigram_lm",
    _create_unigram_lm,
    UnigramLMParams,
    "Byte-level Unigram LM tokenizer (Rust tokenizers) with lossless UTF-8 roundtrip and canonicalized vocab IDs.",
    languages=("en", "th", "mixed"),
)


# ---------------------------------------------------------------------------
# Single-Pass Balanced Language Reservoir Sampler
# ---------------------------------------------------------------------------


def _normalize_weights(weights: dict[str, float] | None) -> dict[str, float] | None:
    if not weights:
        return None
    cleaned: dict[str, float] = {}
    total = 0.0
    for lang, raw_w in weights.items():
        if isinstance(raw_w, bool) or not isinstance(raw_w, (int, float)):
            raise TypeError(f"Weight for language {lang!r} must be a finite number")
        w = float(raw_w)
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"Weight for language {lang!r} must be finite and >= 0, got {raw_w}")
        if w > 0.0:
            cleaned[str(lang)] = w
            total += w
    if total <= 0.0:
        raise ValueError("language_sampling_weights must contain at least one positive weight")
    return {lang: w / total for lang, w in cleaned.items()}


def _push_reservoir(
    heap: list[tuple[float, int, int, str]],
    current_bytes: int,
    cap_bytes: int,
    priority_u: float,
    seq_idx: int,
    text: str,
) -> int:
    """Maintain a byte-bounded uniform random reservoir (keeping smallest priority_u items)."""
    raw_len = len(text.encode("utf-8"))
    if raw_len > cap_bytes:
        text = _truncate_utf8_bytes(text, cap_bytes)
        raw_len = len(text.encode("utf-8"))
        if raw_len == 0:
            return current_bytes

    if current_bytes + raw_len <= cap_bytes:
        heapq.heappush(heap, (-priority_u, seq_idx, raw_len, text))
        return current_bytes + raw_len

    # Only admit if better priority than worst item currently in reservoir, or reservoir is empty.
    if heap and priority_u >= -heap[0][0]:
        return current_bytes

    heapq.heappush(heap, (-priority_u, seq_idx, raw_len, text))
    current_bytes += raw_len
    while current_bytes > cap_bytes and len(heap) > 1:
        _, _, evicted_len, _ = heapq.heappop(heap)
        current_bytes -= evicted_len
    return current_bytes


def _select_to_target_bytes(
    items: list[tuple[float, int, int, str]],
    target_bytes: float,
) -> list[tuple[float, int, int, str]]:
    """Deterministically select lowest-priority (uniform random) prefix closest to target_bytes."""
    ordered = sorted(items, key=lambda x: (-x[0], x[1]))
    selected: list[tuple[float, int, int, str]] = []
    acc = 0
    for item in ordered:
        doc_bytes = item[2]
        if not selected:
            selected.append(item)
            acc += doc_bytes
            if acc >= target_bytes:
                break
            continue
        if acc + doc_bytes <= target_bytes:
            selected.append(item)
            acc += doc_bytes
        else:
            # Include one boundary doc only if it lands strictly closer to target_bytes.
            if abs((acc + doc_bytes) - target_bytes) < abs(target_bytes - acc):
                selected.append(item)
                acc += doc_bytes
            break
    return selected


def _sample_training_corpus(
    documents: Iterable[Document],
    sample_gb: float,
    language_sampling_weights: dict[str, float] | None,
    seed: int,
    *,
    progress_cb: ProgressCallback | None = None,
    total_docs: int | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Single-pass byte-bounded reservoir sampling with exact post-pass language rebalancing."""
    if isinstance(sample_gb, bool) or not isinstance(sample_gb, (int, float)):
        raise TypeError("sample_gb must be a positive finite number")
    sample_gb_f = float(sample_gb)
    if not math.isfinite(sample_gb_f) or sample_gb_f <= 0.0:
        raise ValueError(f"sample_gb must be positive and finite, got {sample_gb}")

    budget_bytes = max(1, round(sample_gb_f * (1024**3)))
    norm_weights = _normalize_weights(language_sampling_weights)
    rng = random.Random(seed)

    seen_docs_by_lang: Counter[str] = Counter()
    seen_bytes_by_lang: Counter[str] = Counter()
    total_seen_docs = 0
    total_seen_bytes = 0
    empty_docs_skipped = 0
    warnings: list[str] = []

    if norm_weights is not None:
        weighted_heaps: dict[str, list[tuple[float, int, int, str]]] = {
            lang: [] for lang in norm_weights
        }
        weighted_bytes: dict[str, int] = {lang: 0 for lang in norm_weights}
        weighted_caps: dict[str, int] = {
            lang: max(1, round(budget_bytes * w)) for lang, w in norm_weights.items()
        }
        fallback_heap: list[tuple[float, int, int, str]] = []
        fallback_bytes = 0

        for doc in documents:
            if not doc.text:
                empty_docs_skipped += 1
                continue
            doc_bytes = len(doc.text.encode("utf-8"))
            lang = doc.lang
            seen_docs_by_lang[lang] += 1
            seen_bytes_by_lang[lang] += doc_bytes
            total_seen_docs += 1
            total_seen_bytes += doc_bytes
            if progress_cb is not None and (total_seen_docs == 1 or (total_seen_docs & 255) == 0):
                progress_cb(
                    {
                        "phase": "tokenizer_sample",
                        "current": total_seen_docs,
                        "total": total_docs,
                        "unit": "docs",
                        "message": (
                            f"Sampling corpus for tokenizer ({total_seen_docs:,} docs, "
                            f"{total_seen_bytes / (1024**2):.1f} MB seen)…"
                        ),
                    }
                )

            u = rng.random()
            if lang in weighted_heaps:
                if fallback_heap:
                    fallback_heap.clear()
                    fallback_bytes = 0
                weighted_bytes[lang] = _push_reservoir(
                    weighted_heaps[lang],
                    weighted_bytes[lang],
                    weighted_caps[lang],
                    u,
                    total_seen_docs,
                    doc.text,
                )
            elif all(not h for h in weighted_heaps.values()):
                # Keep bounded fallback only while no weighted language has appeared yet.
                fallback_bytes = _push_reservoir(
                    fallback_heap, fallback_bytes, budget_bytes, u, total_seen_docs, doc.text
                )

        if total_seen_docs == 0:
            raise ValueError("Cannot train tokenizer on an empty document stream")

        present_langs = [lang for lang in norm_weights if weighted_bytes[lang] > 0]
        selected_records: list[tuple[str, float, int, int, str]] = []
        sampled_docs_by_lang: dict[str, int] = {}
        sampled_bytes_by_lang: dict[str, int] = {}

        if present_langs:
            missing_langs = [lang for lang in norm_weights if lang not in present_langs]
            if missing_langs:
                warnings.append(
                    f"Configured language_sampling_weights languages missing from stream: {sorted(missing_langs)}"
                )
            active_weight_sum = sum(norm_weights[lang] for lang in present_langs)
            active_weights = {
                lang: norm_weights[lang] / active_weight_sum for lang in present_langs
            }
            # Rebalance abundant languages down to match the scarcest weighted language's
            # implied balanced total so achieved byte shares closely match target weights.
            balanced_total = min(
                float(budget_bytes),
                min(weighted_bytes[lang] / active_weights[lang] for lang in present_langs),
            )
            for lang in sorted(present_langs):
                target_b = balanced_total * active_weights[lang]
                chosen = _select_to_target_bytes(weighted_heaps[lang], target_b)
                sampled_docs_by_lang[lang] = len(chosen)
                sampled_bytes_by_lang[lang] = sum(item[2] for item in chosen)
                for neg_u, seq_idx, doc_b, text in chosen:
                    selected_records.append((lang, -neg_u, seq_idx, doc_b, text))
        else:
            warnings.append(
                "No documents matched language_sampling_weights; falling back to unweighted sample"
            )
            for neg_u, seq_idx, doc_b, text in sorted(fallback_heap, key=lambda x: (-x[0], x[1])):
                selected_records.append(("fallback", -neg_u, seq_idx, doc_b, text))
            sampled_docs_by_lang["fallback"] = len(selected_records)
            sampled_bytes_by_lang["fallback"] = sum(item[3] for item in selected_records)
    else:
        all_heap: list[tuple[float, int, int, str]] = []
        all_bytes = 0
        lang_by_seq: dict[int, str] = {}

        for doc in documents:
            if not doc.text:
                empty_docs_skipped += 1
                continue
            doc_bytes = len(doc.text.encode("utf-8"))
            lang = doc.lang
            seen_docs_by_lang[lang] += 1
            seen_bytes_by_lang[lang] += doc_bytes
            total_seen_docs += 1
            total_seen_bytes += doc_bytes
            if progress_cb is not None and (total_seen_docs == 1 or (total_seen_docs & 255) == 0):
                progress_cb(
                    {
                        "phase": "tokenizer_sample",
                        "current": total_seen_docs,
                        "total": total_docs,
                        "unit": "docs",
                        "message": (
                            f"Sampling corpus for tokenizer ({total_seen_docs:,} docs, "
                            f"{total_seen_bytes / (1024**2):.1f} MB seen)…"
                        ),
                    }
                )

            u = rng.random()
            all_bytes = _push_reservoir(
                all_heap, all_bytes, budget_bytes, u, total_seen_docs, doc.text
            )
            lang_by_seq[total_seen_docs] = lang
            if len(lang_by_seq) > len(all_heap) * 2 + 64:
                live = {item[1] for item in all_heap}
                lang_by_seq = {k: v for k, v in lang_by_seq.items() if k in live}

        if total_seen_docs == 0:
            raise ValueError("Cannot train tokenizer on an empty document stream")

        selected_records = []
        sampled_docs_by_lang = defaultdict(int)
        sampled_bytes_by_lang = defaultdict(int)
        for neg_u, seq_idx, doc_b, text in sorted(all_heap, key=lambda x: (-x[0], x[1])):
            lang = lang_by_seq.get(seq_idx, "other")
            sampled_docs_by_lang[lang] += 1
            sampled_bytes_by_lang[lang] += doc_b
            selected_records.append((lang, -neg_u, seq_idx, doc_b, text))
        sampled_docs_by_lang = dict(sorted(sampled_docs_by_lang.items()))
        sampled_bytes_by_lang = dict(sorted(sampled_bytes_by_lang.items()))

    selected_records.sort(key=lambda item: (item[0], item[1], item[2]))
    sampled_texts = [item[4] for item in selected_records]
    total_sampled_docs = len(sampled_texts)
    total_sampled_bytes = sum(item[3] for item in selected_records)
    sampled_byte_share_by_lang = {
        lang: (b / total_sampled_bytes if total_sampled_bytes > 0 else 0.0)
        for lang, b in sorted(sampled_bytes_by_lang.items())
    }

    stats: dict[str, Any] = {
        "seed": int(seed),
        "budget_bytes": int(budget_bytes),
        "total_seen_docs": int(total_seen_docs),
        "total_seen_bytes": int(total_seen_bytes),
        "empty_docs_skipped": int(empty_docs_skipped),
        "seen_docs_by_lang": {k: int(v) for k, v in sorted(seen_docs_by_lang.items())},
        "seen_bytes_by_lang": {k: int(v) for k, v in sorted(seen_bytes_by_lang.items())},
        "total_sampled_docs": int(total_sampled_docs),
        "total_sampled_bytes": int(total_sampled_bytes),
        "sampled_docs_by_lang": {k: int(v) for k, v in sorted(sampled_docs_by_lang.items())},
        "sampled_bytes_by_lang": {k: int(v) for k, v in sorted(sampled_bytes_by_lang.items())},
        "sampled_byte_share_by_lang": {
            k: round(float(v), 6) for k, v in sorted(sampled_byte_share_by_lang.items())
        },
        "target_language_weights": (
            {k: round(float(v), 6) for k, v in sorted(norm_weights.items())}
            if norm_weights is not None
            else None
        ),
        "warnings": warnings,
    }
    if progress_cb is not None:
        progress_cb(
            {
                "phase": "tokenizer_sample",
                "current": total_seen_docs,
                "total": total_docs if total_docs is not None else total_seen_docs,
                "unit": "docs",
                "message": (
                    f"Sampled {total_sampled_docs:,} docs "
                    f"({total_sampled_bytes / (1024**2):.1f} MB) for tokenizer training"
                ),
                "_force": True,
            }
        )
    return sampled_texts, stats


# ---------------------------------------------------------------------------
# Public API: train_tokenizer & audit_tokenizer
# ---------------------------------------------------------------------------


def train_tokenizer(
    documents: Iterable[Document],
    config: dict[str, Any],
    seed: int = 1337,
    *,
    progress_cb: ProgressCallback | None = None,
    total_docs: int | None = None,
) -> tuple[Tokenizer, dict[str, Any]]:
    """Train a Rust `tokenizers` BPE or Unigram tokenizer on a streaming corpus."""
    if not isinstance(config, dict):
        raise TypeError("config must be a dict matching data.tokenizer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")

    plugin_name = str(config.get("plugin", "byte_level_bpe"))
    pretok_name = str(config.get("pre_tokenizer", "thai_native"))
    sample_gb = config.get("sample_gb", 2.0)
    lang_weights = config.get("language_sampling_weights")
    special_tokens = list(config.get("special_tokens", DEFAULT_SPECIAL_TOKENS))

    # Build pre-tokenizer via registry (strict validation).
    pretok_params: dict[str, Any] = dict(config.get("pre_tokenizer_params", {}))
    if "digit_chunk_max" in config:
        pretok_params["digit_chunk_max"] = config["digit_chunk_max"]
    script_pretokenizer = PRETOKENIZER_REGISTRY.create(pretok_name, **pretok_params)

    # Extract tokenizer plugin parameters (excluding orchestration-only keys).
    orchestration_keys = {
        "plugin",
        "params",
        "pre_tokenizer",
        "pre_tokenizer_params",
        "sample_gb",
        "language_sampling_weights",
        "digit_chunk_max",
    }
    algo_params = {k: v for k, v in config.items() if k not in orchestration_keys}
    algo_params.setdefault("special_tokens", special_tokens)
    options = TOKENIZER_REGISTRY.validate_options(
        plugin_name, config.get("params", {}), **algo_params
    )
    algo_spec = TOKENIZER_REGISTRY.get(plugin_name)(**options)

    sampled_texts, sampling_stats = _sample_training_corpus(
        documents=documents,
        sample_gb=sample_gb,
        language_sampling_weights=lang_weights,
        seed=seed,
        progress_cb=progress_cb,
        total_docs=total_docs,
    )

    if progress_cb is not None:
        progress_cb(
            {
                "phase": "tokenizer_train",
                "indeterminate": True,
                "message": (
                    f"Training {plugin_name} vocabulary (target {algo_spec.vocab_size:,} tokens) on "
                    f"{sampling_stats['total_sampled_bytes'] / (1024**2):.1f} MB "
                    f"({sampling_stats['total_sampled_docs']:,} docs)…"
                ),
                "_force": True,
            }
        )
    tokenizer = algo_spec.train(sampled_texts, script_pretokenizer)
    special_token_ids = _verify_special_token_order(tokenizer, algo_spec.special_tokens)

    stats: dict[str, Any] = {
        "plugin": plugin_name,
        "resolved_params": options,
        "resolved_pre_tokenizer_params": PRETOKENIZER_REGISTRY.validate(
            pretok_name, **pretok_params
        ),
        "pre_tokenizer": pretok_name,
        "requested_vocab_size": int(algo_spec.vocab_size),
        "actual_vocab_size": int(tokenizer.get_vocab_size()),
        "byte_fallback": bool(algo_spec.byte_fallback),
        "special_tokens": list(algo_spec.special_tokens),
        "special_token_ids": {k: int(v) for k, v in special_token_ids.items()},
        **sampling_stats,
    }
    return tokenizer, stats


def _classify_vocab_tokens(tokenizer: Tokenizer) -> dict[str, Any]:
    """Classify every token in the vocabulary into script/category buckets."""
    vocab = tokenizer.get_vocab()
    added_decoder = tokenizer.get_added_tokens_decoder()
    special_ids = {tid for tid, added in added_decoder.items() if getattr(added, "special", False)}
    is_byte_level = _is_byte_level_tokenizer(tokenizer)

    counts: dict[str, int] = {
        "special": 0,
        "thai": 0,
        "latin": 0,
        "cross_script_thai_latin": 0,
        "digits": 0,
        "punctuation_whitespace": 0,
        "byte_or_other": 0,
    }
    cross_script_samples: list[dict[str, Any]] = []
    byte_fallback_ids: set[int] = set()

    for token_str, token_id in sorted(vocab.items(), key=lambda item: item[1]):
        if token_id in special_ids:
            counts["special"] += 1
            continue

        if _BYTE_FALLBACK_TOKEN_RE.match(token_str):
            counts["byte_or_other"] += 1
            byte_fallback_ids.add(token_id)
            continue

        decoded_text: str | None = None
        if is_byte_level:
            raw_bytes = _decode_byte_level_token(token_str)
            if raw_bytes is None:
                decoded_text = token_str
            else:
                if len(raw_bytes) == 1 and raw_bytes[0] >= 0x80:
                    counts["byte_or_other"] += 1
                    byte_fallback_ids.add(token_id)
                    continue
                try:
                    decoded_text = raw_bytes.decode("utf-8")
                except UnicodeDecodeError:
                    # Partial multi-byte UTF-8 sequence (e.g. 1-2 bytes of a 3-byte Thai char).
                    counts["byte_or_other"] += 1
                    byte_fallback_ids.add(token_id)
                    continue
        else:
            decoded_text = tokenizer.decode([token_id], skip_special_tokens=False)

        has_thai = bool(_THAI_CHAR_RE.search(decoded_text))
        has_latin = bool(_LATIN_CHAR_RE.search(decoded_text))
        has_digit = bool(_DIGIT_CHAR_RE.search(decoded_text))

        if has_thai and has_latin:
            counts["cross_script_thai_latin"] += 1
            if len(cross_script_samples) < 50:
                cross_script_samples.append(
                    {"id": int(token_id), "token": token_str, "decoded": decoded_text}
                )
        elif has_thai:
            counts["thai"] += 1
        elif has_latin:
            counts["latin"] += 1
        elif has_digit:
            counts["digits"] += 1
        elif decoded_text and all(ord(ch) < 0x80 or not ch.isalpha() for ch in decoded_text):
            counts["punctuation_whitespace"] += 1
        else:
            counts["byte_or_other"] += 1

    total = max(1, len(vocab))
    pct = {k: round((v / total) * 100.0, 4) for k, v in counts.items()}
    return {
        "counts": counts,
        "pct": pct,
        "cross_script_glue_token_count": int(counts["cross_script_thai_latin"]),
        "cross_script_glue_tokens": cross_script_samples,
        "_byte_fallback_ids": byte_fallback_ids,
    }


def _find_unk_id(tokenizer: Tokenizer) -> int | None:
    for candidate in ("<|unk|>", "<unk>", "[UNK]"):
        tid = tokenizer.token_to_id(candidate)
        if tid is not None:
            return int(tid)
    try:
        state = json.loads(tokenizer.to_str())
    except (ValueError, TypeError):
        return None
    model = state.get("model", {})
    if isinstance(model.get("unk_id"), int):
        return int(model["unk_id"])
    unk_tok = model.get("unk_token")
    if isinstance(unk_tok, str):
        tid = tokenizer.token_to_id(unk_tok)
        if tid is not None:
            return int(tid)
    return None


def _build_zipf_summary(
    token_freqs: list[int],
    tokenizer: Tokenizer,
    max_curve_points: int = 200,
) -> dict[str, Any]:
    vocab_size = len(token_freqs)
    active_pairs = [(freq, tid) for tid, freq in enumerate(token_freqs) if freq > 0]
    active_pairs.sort(key=lambda item: (-item[0], item[1]))

    active_count = len(active_pairs)
    dead_count = vocab_size - active_count
    rare_count = sum(1 for freq, _ in active_pairs if freq <= 1)

    top_tokens = [
        {
            "rank": rank + 1,
            "token_id": int(tid),
            "freq": int(freq),
            "token": tokenizer.id_to_token(tid) or "",
        }
        for rank, (freq, tid) in enumerate(active_pairs[:30])
    ]

    curve: list[dict[str, Any]] = []
    if active_count <= max_curve_points:
        indices = list(range(active_count))
    else:
        log_max = math.log10(active_count)
        idx_set = {0, active_count - 1}
        for step in range(max_curve_points):
            idx = round(10 ** (log_max * step / (max_curve_points - 1))) - 1
            idx_set.add(max(0, min(active_count - 1, idx)))
        indices = sorted(idx_set)

    for idx in indices:
        freq, tid = active_pairs[idx]
        curve.append(
            {
                "rank": int(idx + 1),
                "freq": int(freq),
                "token_id": int(tid),
                "token": tokenizer.id_to_token(tid) or "",
            }
        )

    return {
        "vocab_size": int(vocab_size),
        "active_vocab_count": int(active_count),
        "dead_vocab_count": int(dead_count),
        "dead_vocab_pct": round((dead_count / vocab_size) * 100.0, 4) if vocab_size else 0.0,
        "rare_vocab_count": int(rare_count),
        "top_tokens": top_tokens,
        "rank_freq_curve": curve,
    }


def _finalize_bucket(bucket: dict[str, int]) -> dict[str, Any]:
    docs = bucket["doc_count"]
    chars = bucket["total_chars"]
    nbytes = bucket["total_bytes"]
    tokens = bucket["total_tokens"]
    bf_tokens = bucket["byte_fallback_tokens"]
    unk_tokens = bucket["unk_tokens"]
    rt_checked = bucket["roundtrip_checked"]
    rt_exact = bucket["roundtrip_exact"]

    return {
        "doc_count": int(docs),
        "total_chars": int(chars),
        "total_bytes": int(nbytes),
        "total_tokens": int(tokens),
        "chars_per_token": round(chars / tokens, 6) if tokens > 0 else 0.0,
        "bytes_per_token": round(nbytes / tokens, 6) if tokens > 0 else 0.0,
        "tokens_per_1k_chars": round((tokens / chars) * 1000.0, 6) if chars > 0 else 0.0,
        "tokens_per_kb": round((tokens / nbytes) * 1024.0, 6) if nbytes > 0 else 0.0,
        "byte_fallback_tokens": int(bf_tokens),
        "byte_fallback_pct": round((bf_tokens / tokens) * 100.0, 6) if tokens > 0 else 0.0,
        "unk_tokens": int(unk_tokens),
        "unk_pct": round((unk_tokens / tokens) * 100.0, 6) if tokens > 0 else 0.0,
        "roundtrip_checked": int(rt_checked),
        "roundtrip_exact": int(rt_exact),
        "roundtrip_exact_rate": round(rt_exact / rt_checked, 6) if rt_checked > 0 else 1.0,
    }


def audit_tokenizer(
    tokenizer: Tokenizer,
    documents: Iterable[Document],
    *,
    progress_cb: ProgressCallback | None = None,
    total_docs: int | None = None,
) -> dict[str, Any]:
    """Compute Tokenization Tax, fertility, byte fallback, roundtrip fidelity, and Zipf stats."""
    tokenizer = Tokenizer.from_str(tokenizer.to_str())
    tokenizer.encode_special_tokens = True
    vocab_size = int(tokenizer.get_vocab_size())
    vocab_info = _classify_vocab_tokens(tokenizer)
    byte_fallback_ids: set[int] = vocab_info.pop("_byte_fallback_ids")
    unk_id = _find_unk_id(tokenizer)

    token_freqs = [0] * vocab_size

    def _new_bucket() -> dict[str, int]:
        return {
            "doc_count": 0,
            "total_chars": 0,
            "total_bytes": 0,
            "total_tokens": 0,
            "byte_fallback_tokens": 0,
            "unk_tokens": 0,
            "roundtrip_checked": 0,
            "roundtrip_exact": 0,
        }

    overall = _new_bucket()
    by_lang: dict[str, dict[str, int]] = {}

    for doc in documents:
        text = doc.text
        lang = doc.lang or "other"
        lang_bucket = by_lang.get(lang)
        if lang_bucket is None:
            lang_bucket = _new_bucket()
            by_lang[lang] = lang_bucket

        enc = tokenizer.encode(text, add_special_tokens=False)
        ids = enc.ids
        decoded = tokenizer.decode(ids, skip_special_tokens=False)
        exact_rt = 1 if decoded == text else 0

        n_chars = len(text)
        n_bytes = len(text.encode("utf-8"))
        n_tokens = len(ids)
        n_bf = 0
        n_unk = 0
        for tid in ids:
            if 0 <= tid < vocab_size:
                token_freqs[tid] += 1
            if tid in byte_fallback_ids:
                n_bf += 1
            if unk_id is not None and tid == unk_id:
                n_unk += 1

        for bucket in (overall, lang_bucket):
            bucket["doc_count"] += 1
            bucket["total_chars"] += n_chars
            bucket["total_bytes"] += n_bytes
            bucket["total_tokens"] += n_tokens
            bucket["byte_fallback_tokens"] += n_bf
            bucket["unk_tokens"] += n_unk
            bucket["roundtrip_checked"] += 1
            bucket["roundtrip_exact"] += exact_rt

        if progress_cb is not None and (
            overall["doc_count"] == 1 or (overall["doc_count"] & 127) == 0
        ):
            progress_cb(
                {
                    "phase": "tokenizer_audit",
                    "current": overall["doc_count"],
                    "total": total_docs,
                    "unit": "docs",
                    "message": f"Auditing tokenizer fertility & roundtrip ({overall['doc_count']:,} docs)…",
                }
            )

    if progress_cb is not None:
        progress_cb(
            {
                "phase": "tokenizer_audit",
                "current": overall["doc_count"],
                "total": total_docs if total_docs is not None else overall["doc_count"],
                "unit": "docs",
                "message": f"Audited tokenizer across {overall['doc_count']:,} validation docs",
                "_force": True,
            }
        )

    overall_metrics = _finalize_bucket(overall)
    per_language = {lang: _finalize_bucket(b) for lang, b in sorted(by_lang.items())}

    # Cross-lingual Tokenization Tax matrix
    tax_ratios: dict[str, float | None] = {
        "th_to_en_tokens_per_1k_chars": None,
        "th_to_en_bytes_per_token": None,
        "th_to_en_chars_per_token": None,
        "th_to_en_tokens_per_kb": None,
    }
    if "th" in per_language and "en" in per_language:
        th_m = per_language["th"]
        en_m = per_language["en"]
        if en_m["tokens_per_1k_chars"] > 0:
            tax_ratios["th_to_en_tokens_per_1k_chars"] = round(
                th_m["tokens_per_1k_chars"] / en_m["tokens_per_1k_chars"], 6
            )
        if en_m["bytes_per_token"] > 0:
            tax_ratios["th_to_en_bytes_per_token"] = round(
                th_m["bytes_per_token"] / en_m["bytes_per_token"], 6
            )
        if en_m["chars_per_token"] > 0:
            tax_ratios["th_to_en_chars_per_token"] = round(
                th_m["chars_per_token"] / en_m["chars_per_token"], 6
            )
        if en_m["tokens_per_kb"] > 0:
            tax_ratios["th_to_en_tokens_per_kb"] = round(
                th_m["tokens_per_kb"] / en_m["tokens_per_kb"], 6
            )

    zipf = _build_zipf_summary(token_freqs, tokenizer)

    return {
        "vocab_size": int(vocab_size),
        "overall": overall_metrics,
        "per_language": per_language,
        "vocab_allocation": {
            "counts": vocab_info["counts"],
            "pct": vocab_info["pct"],
        },
        "cross_script_glue_token_count": vocab_info["cross_script_glue_token_count"],
        "cross_script_glue_tokens": vocab_info["cross_script_glue_tokens"],
        "tokenization_tax": {
            "per_language": per_language,
            "ratios": tax_ratios,
            "vocab_allocation_pct": vocab_info["pct"],
        },
        "zipf": zipf,
    }
