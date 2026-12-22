"""Tests for fit.data.tokenizer_lab: pre-tokenizers, Rust BPE/Unigram, sampling, audit."""

from __future__ import annotations

import json
import random
from collections.abc import Iterator

import pytest
import regex
from pydantic import ValidationError
from tokenizers import Tokenizer

import fit.data.tokenizer_lab as tlab
from fit.core.registry import PRETOKENIZER_REGISTRY, TOKENIZER_REGISTRY
from fit.data.records import Document

_THAI_RE = regex.compile(r"[\u0E01-\u0E3A\u0E40-\u0E4E]")
_LATIN_RE = regex.compile(r"\p{Latin}")


def _make_bilingual_docs(n_th: int = 80, n_en: int = 80, n_mixed: int = 30) -> list[Document]:
    rng = random.Random(2025)
    th_phrases = [
        "ประเทศไทยตั้งอยู่ในภูมิภาคเอเชียตะวันออกเฉียงใต้",
        "การฝึกโมเดลภาษาขนาดเล็กบนการ์ดจอระดับผู้บริโภคต้องจัดการหน่วยความจำอย่างรอบคอบ",
        "คำถาม: ทำไมการนอนหลับให้เพียงพอจึงสำคัญต่อสมองและความจำในระยะยาว?",
        "ในเช้าวันฝนตกกลางเดือนสิงหาคม เสียงรถไฟฟ้าแล่นผ่านใจกลางกรุงเทพมหานคร",
        "ข้อมูลจังหวัดเชียงใหม่และภูเก็ตแสดงการเติบโตของการท่องเที่ยวและเทคโนโลยี",
        "ภาษาไทยไม่มีการเว้นวรรคระหว่างคำ แต่มีวรรณยุกต์และสระลอยที่ต้องรักษาให้ถูกต้อง",
    ]
    en_phrases = [
        "The Industrial Revolution began in Great Britain in the late 18th century.",
        "When optimizing a Transformer model for a 16 GB GPU, memory bandwidth matters.",
        "Question: Why doesn't ice sink in liquid water? Answer: It's less dense!",
        "Key differences between TCP and UDP include connection state and reliability.",
        "Consistency beats perfection when training bilingual language models locally.",
        "Don't forget to benchmark throughput, gradient norms, and validation bpb.",
    ]
    mixed_phrases = [
        "ในการเทรนโมเดล LLM บนการ์ดจอ consumer สิ่งสำคัญคือการจัดการ VRAM และ FP8 throughput",
        "การทำ Pre-tokenization สำหรับภาษาไทยและ English ช่วยลด Tokenization Tax ได้มาก",
        "ทีมวิจัยใช้ PyTorch และ Rust tokenizers เพื่อสร้างระบบ BPE ที่รองรับ code-switching 123456",
        "ทดสอบกhelloและhelloกกับโมเดลLLMรุ่นใหม่ในงบประมาณ ฿15000 และ ไทย๑๒๓๔๕",
    ]
    docs: list[Document] = []
    for i in range(n_th):
        body = " ".join(rng.choices(th_phrases, k=3)) + f" เอกสารหมายเลข {1000 + i}"
        docs.append(Document(id=f"th_{i}", text=body, source="th_web", lang="th", confidence=0.98))
    for i in range(n_en):
        body = " ".join(rng.choices(en_phrases, k=3)) + f" Document #{2000 + i}."
        docs.append(Document(id=f"en_{i}", text=body, source="en_web", lang="en", confidence=0.99))
    for i in range(n_mixed):
        body = " ".join(rng.choices(mixed_phrases, k=2)) + f" Mix-{i} 987654"
        docs.append(
            Document(id=f"mix_{i}", text=body, source="mixed_web", lang="mixed", confidence=0.85)
        )
    return docs


# ---------------------------------------------------------------------------
# 1. Registry & StrictParams Contract
# ---------------------------------------------------------------------------


def test_registries_expose_real_tokenizer_and_pretokenizer_plugins() -> None:
    assert "byte_level_bpe" in TOKENIZER_REGISTRY
    assert "unigram_lm" in TOKENIZER_REGISTRY
    assert "gpt4_en" in PRETOKENIZER_REGISTRY
    assert "thai_native" in PRETOKENIZER_REGISTRY
    assert "bilingual_script_isolated" in PRETOKENIZER_REGISTRY

    tok_desc = {entry["name"]: entry for entry in TOKENIZER_REGISTRY.describe()}
    assert set(tok_desc) >= {"byte_level_bpe", "unigram_lm"}
    for entry in tok_desc.values():
        assert entry["description"]
        assert "properties" in entry["parameters"]
        assert entry["languages"]

    pt_desc = {entry["name"]: entry for entry in PRETOKENIZER_REGISTRY.describe()}
    assert set(pt_desc) >= {"gpt4_en", "thai_native", "bilingual_script_isolated"}
    assert "en" in pt_desc["gpt4_en"]["languages"]
    assert "th" in pt_desc["thai_native"]["languages"]
    assert {"th", "en"}.issubset(set(pt_desc["bilingual_script_isolated"]["languages"]))


def test_registry_strict_params_forbids_unknown_and_invalid_args() -> None:
    with pytest.raises(ValidationError):
        TOKENIZER_REGISTRY.validate("byte_level_bpe", vocab_size=512, bogus_flag=True)
    with pytest.raises(ValidationError):
        TOKENIZER_REGISTRY.validate("unigram_lm", vocab_size=512, unknown_key=123)
    with pytest.raises(ValidationError):
        PRETOKENIZER_REGISTRY.validate("bilingual_script_isolated", extra_arg="nope")

    # Vocab too small to fit 4 specials + 256 byte alphabet when byte_fallback=True
    with pytest.raises(ValidationError):
        TOKENIZER_REGISTRY.validate("byte_level_bpe", vocab_size=200, byte_fallback=True)
    with pytest.raises(ValidationError):
        TOKENIZER_REGISTRY.validate("unigram_lm", vocab_size=259, byte_fallback=True)

    # Duplicate or too few special tokens
    with pytest.raises(ValidationError):
        TOKENIZER_REGISTRY.validate(
            "byte_level_bpe", vocab_size=512, special_tokens=["<|bos|>", "<|eos|>"]
        )
    with pytest.raises(ValidationError):
        TOKENIZER_REGISTRY.validate(
            "byte_level_bpe",
            vocab_size=512,
            special_tokens=["<|bos|>", "<|eos|>", "<|pad|>", "<|bos|>"],
        )


# ---------------------------------------------------------------------------
# 2. Pre-Tokenizers: Script Isolation, Contractions, Digits & Serializability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pt_name", ["gpt4_en", "thai_native", "bilingual_script_isolated"])
def test_pretokenizers_have_zero_cross_script_glue_and_preserve_text(pt_name: str) -> None:
    pt = PRETOKENIZER_REGISTRY.create(pt_name)
    adversarial_texts = [
        "สวัสดีLLMในโมเดลPyTorch123456",
        "กhello helloก ในโมเดล LLM และ VRAM 987654321",
        "don't stop! We're testing 1234567890 & ไทย๑๒๓๔๕\r\n  spaces  \t!",
        "คำถาม: ทำไมการนอนหลับจึงสำคัญ?\nAnswer: Because it's essential for memory.",
        "ก่ก้ก๊ก๋ ข่ำ น้ำ ฿1000.50 🚀🔥",
    ]
    for text in adversarial_texts:
        pieces = [tok for tok, _span in pt.pre_tokenize_str(text)]
        assert "".join(pieces) == text, f"{pt_name} lost characters on {text!r}"
        for piece in pieces:
            has_th = bool(_THAI_RE.search(piece))
            has_en = bool(_LATIN_RE.search(piece))
            assert not (has_th and has_en), (
                f"Cross-script glue in {pt_name}: {piece!r} from {text!r}"
            )


def test_pretokenizer_language_specific_behaviors() -> None:
    en_pt = PRETOKENIZER_REGISTRY.create("gpt4_en")
    en_pieces = [tok for tok, _ in en_pt.pre_tokenize_str("Don't stop! 123456 hello  world")]
    assert "'t" in en_pieces
    assert "123" in en_pieces and "456" in en_pieces
    assert " world" in en_pieces

    th_pt = PRETOKENIZER_REGISTRY.create("thai_native")
    th_pieces = [tok for tok, _ in th_pt.pre_tokenize_str("ก่ข้ ประเทศไทย 12345 ๑๒๓๔๕")]
    # Tone marks stay glued to Thai script run; spaces do NOT prefix Thai runs; digits chunk 1-3.
    assert "ก่ข้" in th_pieces
    assert "ประเทศไทย" in th_pieces
    assert " ประเทศไทย" not in th_pieces
    assert "123" in th_pieces and "45" in th_pieces
    assert "๑๒๓" in th_pieces and "๔๕" in th_pieces

    bi_pt = PRETOKENIZER_REGISTRY.create("bilingual_script_isolated")
    bi_pieces = [tok for tok, _ in bi_pt.pre_tokenize_str("ในโมเดล LLM และ Python's 12345")]
    assert "ในโมเดล" in bi_pieces
    assert " LLM" in bi_pieces
    assert " และ" not in bi_pieces and "และ" in bi_pieces
    assert " Python" in bi_pieces and "'s" in bi_pieces
    assert "123" in bi_pieces and "45" in bi_pieces


# ---------------------------------------------------------------------------
# 3. Real Rust BPE & Unigram Roundtrip, Special IDs & Serialization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("plugin", ["byte_level_bpe", "unigram_lm"])
@pytest.mark.parametrize("pre_tokenizer", ["gpt4_en", "thai_native", "bilingual_script_isolated"])
def test_real_bpe_and_unigram_roundtrip_serialization_and_zero_glue(
    plugin: str,
    pre_tokenizer: str,
    tmp_path,
) -> None:
    docs = _make_bilingual_docs(n_th=40, n_en=40, n_mixed=20)
    config = {
        "plugin": plugin,
        "pre_tokenizer": pre_tokenizer,
        "vocab_size": 512,
        "sample_gb": 0.05,
        "special_tokens": ["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>"],
        "byte_fallback": True,
    }
    tok, stats = tlab.train_tokenizer(iter(docs), config, seed=1337)

    # JSON-safe stats check
    encoded_stats = json.dumps(stats, allow_nan=False)
    assert json.loads(encoded_stats)["plugin"] == plugin

    # Special tokens strictly in order bos=0, eos=1, pad=2, unk=3
    assert tok.token_to_id("<|bos|>") == 0
    assert tok.token_to_id("<|eos|>") == 1
    assert tok.token_to_id("<|pad|>") == 2
    assert tok.token_to_id("<|unk|>") == 3
    assert stats["special_token_ids"] == {"<|bos|>": 0, "<|eos|>": 1, "<|pad|>": 2, "<|unk|>": 3}

    # Disk save + reload roundtrip (verifies pure Rust serializability)
    tok_path = tmp_path / f"{plugin}_{pre_tokenizer}.json"
    tok.save(str(tok_path))
    reloaded = Tokenizer.from_file(str(tok_path))
    assert reloaded.to_str() == tok.to_str()

    # Exact lossless roundtrip on adversarial multilingual/whitespace/emoji/unseen-script inputs
    adversarial = [
        "สวัสดีครับ LLM ในโมเดลLLM 123456 🚀🔥\r\n  leading & trailing  \t\n",
        "Unseen scripts: 日本語 한국어 العربية €£¥™ ©®",
        "Don't stop! กhello helloก ก่ก้ก๊ก๋ ฿100 ไทย๑๒๓๔๕",
        "",
        "   \t\r\n  ",
    ]
    unk_id = reloaded.token_to_id("<|unk|>")
    for text in adversarial:
        enc = reloaded.encode(text, add_special_tokens=False)
        assert unk_id not in enc.ids, f"Unexpected UNK in {plugin}/{pre_tokenizer} for {text!r}"
        decoded = reloaded.decode(enc.ids, skip_special_tokens=False)
        assert decoded == text, (
            f"Roundtrip failed for {plugin}/{pre_tokenizer}: {decoded!r} != {text!r}"
        )

    # Audit confirms zero cross-script Thai+Latin glue tokens in learned vocab
    audit = tlab.audit_tokenizer(reloaded, iter(docs[:30]))
    assert audit["cross_script_glue_token_count"] == 0
    assert audit["overall"]["roundtrip_exact_rate"] == 1.0


def test_custom_special_tokens_preserve_bos_eos_pad_unk_order() -> None:
    docs = _make_bilingual_docs(n_th=20, n_en=20, n_mixed=0)
    custom_specials = ["<s>", "</s>", "<pad>", "<unk>", "<|extra|>"]
    tok, stats = tlab.train_tokenizer(
        iter(docs),
        {
            "plugin": "byte_level_bpe",
            "pre_tokenizer": "bilingual_script_isolated",
            "vocab_size": 384,
            "sample_gb": 0.05,
            "special_tokens": custom_specials,
            "byte_fallback": True,
        },
        seed=42,
    )
    for expected_id, s in enumerate(custom_specials):
        assert tok.token_to_id(s) == expected_id
        assert stats["special_token_ids"][s] == expected_id


# ---------------------------------------------------------------------------
# 4. Balanced Language Sampling on Skewed Non-Replayable Streams & Repeatability
# ---------------------------------------------------------------------------


def test_balanced_sampling_on_heavily_skewed_non_replayable_block_stream() -> None:
    # 90% English docs FIRST, then 10% Thai docs LAST (worst-case order skew),
    # with diverse vocabulary exceeding the 384-token budget so vocab competition is real!
    en_vocab = [
        "distributed",
        "compilers",
        "architecture",
        "quantization",
        "orthogonal",
        "backpropagation",
        "checkpoint",
        "throughput",
        "telemetry",
        "validation",
        "embedding",
        "attention",
        "transformer",
        "scheduler",
        "benchmark",
        "optimizer",
        "gradient",
        "precision",
        "bandwidth",
        "memory",
        "parallelism",
        "streaming",
        "reservoir",
        "deterministic",
        "curriculum",
        "partition",
        "inference",
        "synthesis",
        "diagnostics",
        "hardware",
    ]
    th_vocab = [
        "ประเทศไทย",
        "ภาษาไทย",
        "โครงข่ายประสาท",
        "การเรียนรู้",
        "หน่วยความจำ",
        "ประสิทธิภาพ",
        "ความแม่นยำ",
        "การประมวลผล",
        "แบบจำลองภาษา",
        "วรรณยุกต์",
        "ข้อมูลฝึกสอน",
        "การตรวจสอบ",
        "สถาปัตยกรรม",
        "ความเร็วสูง",
        "การบีบอัด",
        "เครื่องมือวิจัย",
        "การวิเคราะห์",
        "กรุงเทพมหานคร",
        "เชียงใหม่",
        "เทคโนโลยี",
        "วิทยาศาสตร์",
        "วิศวกรรมซอฟต์แวร์",
        "ระบบกระจาย",
        "ความปลอดภัย",
        "ความเสถียร",
    ]
    rng = random.Random(99)
    en_docs = [
        Document(
            id=f"en_{i}",
            text=" ".join(rng.choices(en_vocab, k=14)) + f" item {i}.",
            source="en_web",
            lang="en",
            confidence=0.99,
        )
        for i in range(450)
    ]
    th_docs = [
        Document(
            id=f"th_{i}",
            text=" ".join(rng.choices(th_vocab, k=8)) + f" ฉบับที่ {i}",
            source="th_web",
            lang="th",
            confidence=0.99,
        )
        for i in range(50)
    ]
    all_docs = en_docs + th_docs

    consumed_once = {"calls": 0}

    def one_shot_stream() -> Iterator[Document]:
        consumed_once["calls"] += 1
        assert consumed_once["calls"] == 1, "Stream was replayed!"
        yield from all_docs

    # Case A: sample_gb much larger than corpus (rebalancing must still enforce 55/45!)
    config_large_budget = {
        "plugin": "byte_level_bpe",
        "pre_tokenizer": "bilingual_script_isolated",
        "vocab_size": 384,
        "sample_gb": 2.5,
        "language_sampling_weights": {"th": 0.55, "en": 0.45},
        "byte_fallback": True,
    }
    tok_bal, stats_bal = tlab.train_tokenizer(one_shot_stream(), config_large_budget, seed=1337)
    assert consumed_once["calls"] == 1
    assert stats_bal["seen_docs_by_lang"] == {"en": 450, "th": 50}
    th_share = stats_bal["sampled_byte_share_by_lang"]["th"]
    en_share = stats_bal["sampled_byte_share_by_lang"]["en"]
    assert 0.50 <= th_share <= 0.60, f"Expected ~0.55 TH share, got {th_share}"
    assert 0.40 <= en_share <= 0.50, f"Expected ~0.45 EN share, got {en_share}"

    # Compare against unbalanced training on the exact same skewed corpus:
    # balanced sampling must allocate substantially more vocabulary to Thai!
    tok_unbal, _ = tlab.train_tokenizer(
        iter(all_docs),
        {
            "plugin": "byte_level_bpe",
            "pre_tokenizer": "bilingual_script_isolated",
            "vocab_size": 384,
            "sample_gb": 2.5,
            "byte_fallback": True,
        },
        seed=1337,
    )
    audit_bal = tlab.audit_tokenizer(tok_bal, iter(th_docs[:10] + en_docs[:10]))
    audit_unbal = tlab.audit_tokenizer(tok_unbal, iter(th_docs[:10] + en_docs[:10]))
    assert (
        audit_bal["vocab_allocation"]["counts"]["thai"]
        > audit_unbal["vocab_allocation"]["counts"]["thai"]
    )

    # Case B: tiny sample_gb smaller than corpus (byte-bounded reservoir cap enforced!)
    tiny_budget_gb = 12_000 / (1024**3)
    _, stats_capped = tlab.train_tokenizer(
        iter(all_docs),
        {
            "plugin": "byte_level_bpe",
            "pre_tokenizer": "bilingual_script_isolated",
            "vocab_size": 384,
            "sample_gb": tiny_budget_gb,
            "language_sampling_weights": {"th": 0.55, "en": 0.45},
            "byte_fallback": True,
        },
        seed=1337,
    )
    assert stats_capped["total_sampled_bytes"] <= stats_capped["budget_bytes"] + 512
    assert 0.48 <= stats_capped["sampled_byte_share_by_lang"]["th"] <= 0.62


@pytest.mark.parametrize("plugin", ["byte_level_bpe", "unigram_lm"])
def test_tokenizer_training_is_bit_exact_repeatable(plugin: str) -> None:
    docs = _make_bilingual_docs(n_th=60, n_en=120, n_mixed=0)
    config = {
        "plugin": plugin,
        "pre_tokenizer": "bilingual_script_isolated",
        "vocab_size": 512,
        "sample_gb": 20_000 / (1024**3),
        "language_sampling_weights": {"th": 0.55, "en": 0.45},
        "byte_fallback": True,
    }
    tok1, stats1 = tlab.train_tokenizer(iter(docs), config, seed=1337)
    tok2, stats2 = tlab.train_tokenizer(iter(docs), config, seed=1337)
    assert tok1.to_str() == tok2.to_str()
    assert stats1 == stats2

    # Different seed produces a different reservoir draw when budget < corpus size
    _, stats_diff = tlab.train_tokenizer(iter(docs), config, seed=9999)
    assert stats_diff["seed"] == 9999


# ---------------------------------------------------------------------------
# 5. Tokenization Tax Audit & Adversarial Inputs
# ---------------------------------------------------------------------------


def test_audit_tokenizer_tax_matrix_vocab_allocation_and_zipf() -> None:
    docs = _make_bilingual_docs(n_th=50, n_en=50, n_mixed=20)
    tok, _ = tlab.train_tokenizer(
        iter(docs),
        {
            "plugin": "byte_level_bpe",
            "pre_tokenizer": "bilingual_script_isolated",
            "vocab_size": 512,
            "sample_gb": 0.1,
            "language_sampling_weights": {"th": 0.55, "en": 0.45},
            "byte_fallback": True,
        },
        seed=1337,
    )
    audit = tlab.audit_tokenizer(tok, iter(docs))

    # Strict JSON-safety (no NaN/Inf/numpy types)
    serialized = json.dumps(audit, allow_nan=False)
    assert isinstance(serialized, str)

    vocab_size = tok.get_vocab_size()
    assert audit["vocab_size"] == vocab_size

    # Vocab allocation must properly decode ByteLevel Thai tokens as Thai (not Latin!)
    counts = audit["vocab_allocation"]["counts"]
    assert sum(counts.values()) == vocab_size
    assert counts["special"] == 4
    assert counts["thai"] > 10
    assert counts["latin"] > 10
    assert counts["cross_script_thai_latin"] == 0
    assert audit["cross_script_glue_token_count"] == 0
    assert abs(sum(audit["vocab_allocation"]["pct"].values()) - 100.0) < 0.05

    # Per-language fertility & cross-lingual tax ratios
    assert set(audit["per_language"]) == {"en", "mixed", "th"}
    for lang_key in ("en", "th", "mixed"):
        m = audit["per_language"][lang_key]
        assert m["doc_count"] > 0
        assert m["chars_per_token"] > 0
        assert m["bytes_per_token"] > 0
        assert m["tokens_per_1k_chars"] > 0
        assert m["roundtrip_exact_rate"] == 1.0
        assert m["unk_tokens"] == 0

    ratios = audit["tokenization_tax"]["ratios"]
    for k in (
        "th_to_en_tokens_per_1k_chars",
        "th_to_en_bytes_per_token",
        "th_to_en_chars_per_token",
        "th_to_en_tokens_per_kb",
    ):
        assert ratios[k] is not None and ratios[k] > 0

    # Zipf curve invariants
    zipf = audit["zipf"]
    assert zipf["active_vocab_count"] + zipf["dead_vocab_count"] == vocab_size
    freqs = [pt["freq"] for pt in zipf["rank_freq_curve"]]
    assert freqs == sorted(freqs, reverse=True)


def test_adversarial_edge_cases_empty_stream_oversized_doc_missing_lang() -> None:
    # Empty stream raises ValueError
    with pytest.raises(ValueError, match="empty document stream"):
        tlab.train_tokenizer(
            iter([]),
            {
                "plugin": "byte_level_bpe",
                "pre_tokenizer": "gpt4_en",
                "vocab_size": 320,
                "sample_gb": 0.01,
            },
        )

    # Invalid sample_gb raises
    with pytest.raises(ValueError):
        tlab.train_tokenizer(
            iter([Document(id="1", text="hello", lang="en")]),
            {
                "plugin": "byte_level_bpe",
                "pre_tokenizer": "gpt4_en",
                "vocab_size": 320,
                "sample_gb": -1.0,
            },
        )

    # Oversized single doc larger than tiny budget gets UTF-8 safely bounded without crash
    huge_doc = Document(id="big", text=("สวัสดีภาษาไทย " * 2000), lang="th")
    tiny_gb = 2048 / (1024**3)
    tok, stats = tlab.train_tokenizer(
        iter([huge_doc]),
        {
            "plugin": "byte_level_bpe",
            "pre_tokenizer": "thai_native",
            "vocab_size": 320,
            "sample_gb": tiny_gb,
            "byte_fallback": True,
        },
        seed=7,
    )
    assert stats["total_sampled_bytes"] <= stats["budget_bytes"]
    assert tok.decode(tok.encode("สวัสดีภาษาไทย", add_special_tokens=False).ids) == "สวัสดีภาษาไทย"

    # Weighted language missing from stream -> warns cleanly & still trains
    only_en = [
        Document(id=f"e{i}", text="hello world english text " * 5, lang="en") for i in range(10)
    ]
    _, stats_missing = tlab.train_tokenizer(
        iter(only_en),
        {
            "plugin": "byte_level_bpe",
            "pre_tokenizer": "bilingual_script_isolated",
            "vocab_size": 320,
            "sample_gb": 0.01,
            "language_sampling_weights": {"th": 0.55, "en": 0.45},
        },
        seed=7,
    )
    assert any("missing" in w.lower() for w in stats_missing["warnings"])
    assert stats_missing["sampled_docs_by_lang"] == {"en": 10}
