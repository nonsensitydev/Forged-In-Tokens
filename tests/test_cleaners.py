"""Comprehensive tests for FIT Phase 1 corpus cleaners, presets, dedup, LID routing, and exit gates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml
from pydantic import ValidationError

from fit.core.registry import CLEANER_REGISTRY
from fit.data.cleaners import (
    PipelineRunner,
    UnsafeExpressionError,
    compile_to_polars_expr,
)
from fit.data.parquet_stream import iter_documents
from fit.data.records import Document

PRESETS_DIR = Path(__file__).resolve().parents[1] / "fit" / "config" / "presets" / "languages"


def _load_preset_cleaners(lang_id: str) -> list[dict[str, Any]]:
    raw = yaml.safe_load((PRESETS_DIR / f"{lang_id}.yaml").read_text(encoding="utf-8"))
    return list(raw["data"]["cleaners"])


def _write_parquet_docs(path: Path, texts: list[str], column: str = "text") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({column: texts}).write_parquet(path)
    return path


# ---------------------------------------------------------------------------
# 1. Registry & Schema Introspection
# ---------------------------------------------------------------------------


def test_all_spec_cleaners_registered_with_strict_schemas() -> None:
    expected = {
        "unicode_nfc",
        "thai_nfc",
        "thai_tone_normalize",
        "strip_zero_width",
        "tis620_mojibake",
        "thai_heuristics",
        "english_gopher_fineweb",
        "lid_router",
        "script_ratio",
        "length_bounds",
        "ngram_repetition",
        "char_ngram_rep",
        "word_ngram_rep",
        "minhash_lsh",
        "custom_regex_filter",
        "custom_expr_filter",
    }
    registered = set(CLEANER_REGISTRY)
    assert expected.issubset(registered)

    described = CLEANER_REGISTRY.describe()
    # Must be JSON-serializable for GET /api/plugins.
    serialized = json.loads(json.dumps(described))
    assert len(serialized) >= len(expected)
    for entry in serialized:
        assert entry["name"]
        assert entry["description"]
        assert isinstance(entry["parameters"], dict)
        assert entry["languages"]

    # StrictParams (extra="forbid") must reject unknown parameter names.
    with pytest.raises(ValidationError):
        CLEANER_REGISTRY.validate("thai_heuristics", unknown_knob=123)


# ---------------------------------------------------------------------------
# 2. Phase 1 Exit Gate Fixture A: English (.parquet -> en.yaml preset)
# ---------------------------------------------------------------------------


def test_english_parquet_exit_gate_preset(tmp_path: Path) -> None:
    good_doc_1 = (
        "Skip to main content\n"
        "We use cookies to improve your experience on our website.\n"
        "The Industrial Revolution began in Great Britain during the late eighteenth century, "
        "transforming agrarian economies into industrial powerhouses driven by steam engines, "
        "mechanized textile mills, and expanding railway networks. Engineers redesigned metallurgy "
        "processes so iron and steel production scaled dramatically across regional factories. "
        "This shift reshaped urban labor markets, global trade routes, and scientific institutions "
        "for generations afterward.\n"
        "Copyright © 2026 Example Media Group. All rights reserved."
    )
    good_doc_2 = (
        "Modern transformer language models rely on careful memory management when training on "
        "a single sixteen gigabyte accelerator. Activation checkpointing trades modest extra "
        "compute during the backward pass for substantial reductions in peak device memory. "
        "Combined with fused cross-entropy kernels and well-packed sequences, researchers can "
        "train deep dense networks reliably without hitting out-of-memory failures or silent "
        "numerical drift. Deterministic data loaders, explicit precision rules, and atomic "
        "checkpoints ensure long runs recover cleanly from unexpected interruptions while "
        "preserving exact optimization trajectories across every training stage."
    )
    # Near-duplicate of good_doc_2 (1 word changed out of ~85 words -> true 5-gram Jaccard ~0.88 > 0.85)
    near_dup_doc_2 = good_doc_2.replace("sixteen", "desktop")

    too_short_doc = "Short English text with only nine simple words here."
    no_stopword_doc = (
        " ".join(
            [
                "Quantum",
                "mechanics",
                "photons",
                "electrons",
                "neutrons",
                "protons",
                "bosons",
                "fermions",
                "lattices",
                "crystals",
                "spectra",
                "magnets",
                "plasmas",
                "lasers",
                "optics",
                "acoustics",
                "solids",
                "liquids",
                "gases",
                "atoms",
                "nuclei",
                "quarks",
                "gluons",
                "muons",
                "leptons",
                "mesons",
                "baryons",
                "isotopes",
                "ions",
                "dipoles",
            ]
            * 2
        )
        + "."
    )
    long_word_len_doc = (
        "The supercalifragilisticexpialidocious internationalization conceptualizations "
        "electroencephalographically counterrevolutionaries disproportionately "
        "uncharacteristically antidisestablishmentarianism compartmentalization "
    ) * 8 + "and that is true."
    symbol_spam_doc = (
        "The quick brown #fox jumps over the lazy #dog while the bright #sun shines on the green #hill "
        "and #birds sing across the wide #valley every single #morning without #fail. "
    ) * 4 + "It ends cleanly."
    # Repeats a 30-word block twice across a 75-word doc: top 3-gram count is 2 (passes Gopher's count>=3 check),
    # while 5-gram duplicate ratio is ~0.35 > 0.20 (caught specifically by ngram_repetition).
    _block = (
        "In the history of modern computing systems, careful benchmarks reveal clear bottlenecks "
        "in memory bandwidth, cache locality, interconnect throughput, and scheduler latency "
        "across diverse scientific workloads on consumer hardware. "
    )
    repeated_ngram_doc = (
        _block
        + "Engineers therefore measure every subsystem independently before optimizing kernels "
        "or tuning communication schedules for larger training clusters. " + _block
    )

    pq_path = _write_parquet_docs(
        tmp_path / "en_fixture.parquet",
        [
            good_doc_1,
            good_doc_2,
            near_dup_doc_2,
            too_short_doc,
            no_stopword_doc,
            long_word_len_doc,
            symbol_spam_doc,
            repeated_ngram_doc,
        ],
    )

    cleaners = _load_preset_cleaners("en")
    sources = [{"name": "en_synth", "parquet_glob": str(pq_path), "text_column": "text"}]

    with PipelineRunner(cleaners=cleaners, language="en") as runner:
        kept = list(runner.run(iter_documents(sources)))
        stats = runner.stats

    assert len(kept) == 2
    assert all(d.lang == "en" for d in kept)
    # Boilerplate lines must be stripped from good_doc_1.
    assert "We use cookies" not in kept[0].text
    assert "All rights reserved" not in kept[0].text
    assert "Industrial Revolution" in kept[0].text
    assert "transformer language models" in kept[1].text

    # Verify step-by-step funnel reasons and JSON serializability.
    stats_json = json.loads(json.dumps(stats))
    assert stats_json["input_docs"] == 8
    assert stats_json["kept_docs"] == 2
    assert stats_json["dropped_docs"] == 6
    step_map = {s["name"]: s for s in stats_json["steps"]}
    assert step_map["english_gopher_fineweb"]["drop_reasons"]["too_few_words"] == 1
    assert step_map["english_gopher_fineweb"]["drop_reasons"]["low_stopword_count"] == 1
    assert step_map["english_gopher_fineweb"]["drop_reasons"]["mean_word_len_out_of_range"] == 1
    assert step_map["english_gopher_fineweb"]["drop_reasons"]["high_symbol_word_ratio"] == 1
    assert step_map["english_gopher_fineweb"]["details"]["boilerplate_lines_stripped"] == 3
    assert step_map["ngram_repetition"]["dropped_docs"] == 1
    assert step_map["minhash_lsh"]["dropped_docs"] == 1


# ---------------------------------------------------------------------------
# 3. Phase 1 Exit Gate Fixture B: Thai (.parquet -> th.yaml preset)
# ---------------------------------------------------------------------------


def test_thai_parquet_exit_gate_preset(tmp_path: Path) -> None:
    # Contains decomposed SARA AM (\u0E4D\u0E32 and \u0E4D\u0E49\u0E32), misordered tone+vowel (ท่ี -> ที่),
    # double SARA E (เเ -> แ), duplicate tone marks (่่), and zero-width chars (\u200B, \uFEFF).
    thai_dirty_good = (
        "\ufeffประเทศไทยตั้งอยู่ในภูมิภาคเอเชียตะวันออกเฉียงใต้ "
        "มีประวัติศาสตร์อันยาวนาน\u200bเเละวัฒนธรรมท\u0e48\u0e35\u0e48เป็นเอกลักษณ์ "
        "การท\u0e4d\u0e32เกษตรและการจัดการน\u0e4d\u0e49\u0e32ในลุ่มแม่น\u0e33\u0e49เจ้าพระยา"
        "เป็นรากฐานสำคัญของเศรษฐกิจไทยมาตั้งแต่อดีตจนถึงปัจจุบัน"
    )
    thai_good_2 = (
        "การพัฒนาปัญญาประดิษฐ์และโมเดลภาษาขนาดเล็กสำหรับภาษาไทยจำเป็นต้องอาศัยชุดข้อมูล"
        "ที่มีคุณภาพสูง ปราศจากข้อความขยะและอักขระที่เสียหายจากการแปลงรหัสภาษา "
        "รวมถึงการออกแบบตัวตัดคำที่ไม่พึ่งพาช่องว่างเพื่อให้โมเดลเรียนรู้โครงสร้างภาษาได้อย่างมีประสิทธิภาพ"
    )
    # Near-duplicate of thai_good_2 with different spacing & minor tweak -> caught by char-mode MinHash LSH.
    thai_near_dup_2 = thai_good_2.replace(" ", "")[:-4] + "มาก"

    # Legitimate Thai news article mentioning a single general term ("เว็บพนัน") must survive.
    thai_legit_news = (
        "กองบัญชาการตำรวจสืบสวนสอบสวนอาชญากรรมทางเทคโนโลยีได้แถลงผลการดำเนินการปราบปราม"
        "เครือข่ายเว็บพนันในพื้นที่ภาคกลาง โดยเจ้าหน้าที่สามารถตรวจยึดอุปกรณ์คอมพิวเตอร์และ"
        "หลักฐานทางการเงินได้เป็นจำนวนมากเพื่อนำมาประกอบสำนวนคดีตามกฎหมายต่อไป"
    )

    # Actual Thai gambling/SEO spam must be dropped.
    thai_gambling_spam = (
        "รวมเกมสล็อตออนไลน์และบาคาร่าเว็บตรงไม่ผ่านเอเย่นต์ แจกเครดิตฟรีทุกวัน "
        "ฝากถอนไม่มีขั้นต่ำด้วยระบบฝากถอนออโต้ สมัครสมาชิกฟรีวันนี้พร้อมรับโบนัสพิเศษ "
        "ที่เว็บพนันชั้นนำของประเทศไทยและบริการตลอดยี่สิบสี่ชั่วโมง"
    )

    # Real TIS-620/CP874 bytes decoded as Latin-1 mojibake.
    tis620_mojibake = (thai_good_2.encode("cp874")).decode("latin1")
    # Real UTF-8 Thai bytes decoded as Latin-1 mojibake.
    utf8_as_latin1_mojibake = (thai_good_2.encode("utf-8")).decode("latin1")
    # Low Thai affinity gibberish (no common Thai function tokens).
    low_affinity_thai = "กขคฆงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮ" * 4
    # Repetitive Thai text -> caught by char 12-gram repetition.
    char_rep_thai = ("การเรียนรู้ของเครื่องในยุคปัจจุบันมีความสำคัญและเป็นประโยชน์อย่างยิ่งต่อสังคมไทย ") * 5

    pq_path = _write_parquet_docs(
        tmp_path / "th_fixture.parquet",
        [
            thai_dirty_good,
            thai_good_2,
            thai_near_dup_2,
            thai_legit_news,
            thai_gambling_spam,
            tis620_mojibake,
            utf8_as_latin1_mojibake,
            low_affinity_thai,
            char_rep_thai,
        ],
    )

    cleaners = _load_preset_cleaners("th")
    sources = [{"name": "th_synth", "parquet_glob": str(pq_path), "text_column": "text"}]

    with PipelineRunner(cleaners=cleaners, language="th") as runner:
        kept = list(runner.run(iter_documents(sources)))
        stats = runner.stats

    assert len(kept) == 3
    assert all(d.lang == "th" for d in kept)

    repaired = kept[0].text
    assert "\u200b" not in repaired
    assert "\ufeff" not in repaired
    assert "\u0e4d" not in repaired  # NIKHAHIT composed into SARA AM
    assert "\u0e40\u0e40" not in repaired  # double SARA E -> SARA AE
    assert "และวัฒนธรรมที่เป็นเอกลักษณ์" in repaired
    assert "การทำเกษตร" in repaired
    assert "การจัดการน้ำในลุ่มแม่น้ำเจ้าพระยา" in repaired
    assert "อาชญากรรมทางเทคโนโลยี" in kept[2].text

    stats_json = json.loads(json.dumps(stats))
    step_map = {s["name"]: s for s in stats_json["steps"]}
    assert step_map["thai_nfc"]["details"]["sara_am_fixes"] >= 2
    assert step_map["thai_tone_normalize"]["details"]["tone_vowel_reorders"] >= 1
    assert step_map["thai_tone_normalize"]["details"]["sara_am_tone_reorders"] >= 1
    assert step_map["thai_tone_normalize"]["details"]["double_sara_e_fixes"] >= 1
    assert step_map["strip_zero_width"]["details"]["chars_stripped"] == 2
    assert step_map["tis620_mojibake"]["dropped_docs"] == 2
    assert step_map["thai_heuristics"]["drop_reasons"]["gambling_seo_spam"] == 1
    assert step_map["thai_heuristics"]["drop_reasons"]["low_thai_affinity"] == 1
    assert step_map["ngram_repetition"]["dropped_docs"] == 1
    assert step_map["minhash_lsh"]["dropped_docs"] == 1


# ---------------------------------------------------------------------------
# 4. Phase 1 Exit Gate Fixture C: Bilingual th_en (.parquet -> th_en.yaml preset)
# ---------------------------------------------------------------------------


def test_bilingual_th_en_parquet_exit_gate_preset(tmp_path: Path) -> None:
    th_doc = (
        "จังหวัดเชียงใหม่เป็นศูนย์กลางทางเศรษฐกิจและวัฒนธรรมของภาคเหนือในประเทศไทย "
        "มีภูมิประเทศที่เป็นภูเขาสลับซับซ้อนและอากาศที่เย็นสบายในช่วงฤดูหนาว "
        "นอกจากนี้ยังมีแหล่งท่องเที่ยวทางประวัติศาสตร์และวัดวาอารามที่สวยงามหลายแห่ง"
    )
    th_dup = th_doc.replace("หลายแห่ง", "มากมาย")  # Near duplicate -> char auto-shingle catches it.

    en_doc = (
        "Skip to content\n"
        "A bilingual language model requires balanced tokenization and clean per-language "
        "filtering so neither script starves the shared vocabulary budget. By isolating Thai "
        "characters from Latin words during pre-tokenization and routing documents through "
        "dedicated heuristic pipelines, engineers prevent cross-script glue tokens and preserve "
        "high data quality across both monolingual and code-switched domains. Careful validation "
        "on held-out Thai, English, and code-switched splits makes capacity imbalance visible "
        "early in pretraining before expensive compute is wasted on noisy corpora."
    )
    en_dup = en_doc.replace("Skip to content\n", "").replace("dedicated", "specialized")

    mixed_doc = (
        "ในการเทรนโมเดล LLM ขนาดกลางบนการ์ดจอ NVIDIA RTX 5060 Ti ที่มีหน่วยความจำ VRAM 16 GB "
        "สิ่งสำคัญที่สุดคือการจัดการ gradient checkpointing และการใช้ fused kernel อย่าง "
        "Liger-Kernel เพื่อลดการใช้ memory ของ cross-entropy logits โดยไม่ทำให้ accuracy ลดลง "
        "และสามารถติดตามค่า validation bpb ของทั้งภาษาไทยและ English ได้พร้อมกัน"
    )

    japanese_other_doc = (
        "東京は日本の首都であり、政治・経済・文化の中心地として世界的に知られています。"
        "多くの大学や研究機関が集まり、先端技術の開発が日々進められています。"
    )
    mojibake_doc = th_doc.encode("cp874").decode("latin1")
    en_bad_short = "This English document is way too short to pass Gopher word count."
    th_bad_spam = (
        "สล็อตออนไลน์ บาคาร่า เว็บตรงไม่ผ่านเอเย่นต์ แจกเครดิตฟรีทุกวัน ฝากถอนไม่มีขั้นต่ำ "
        "สมัครสมาชิกฟรีและรับโบนัสพิเศษที่เว็บพนันของเราได้ตลอดเวลา"
    )

    pq_path = _write_parquet_docs(
        tmp_path / "bilingual_fixture.parquet",
        [
            th_doc,
            th_dup,
            en_doc,
            en_dup,
            mixed_doc,
            japanese_other_doc,
            mojibake_doc,
            en_bad_short,
            th_bad_spam,
        ],
    )

    cleaners = _load_preset_cleaners("th_en")
    sources = [{"name": "bilingual_synth", "parquet_glob": str(pq_path), "text_column": "text"}]

    with PipelineRunner(cleaners=cleaners, language="th_en") as runner:
        kept = list(runner.run(iter_documents(sources)))
        stats = runner.stats

    assert len(kept) == 3
    kept_langs = {d.lang for d in kept}
    assert kept_langs == {"th", "en", "mixed"}
    assert all(d.confidence >= 0.45 for d in kept)

    stats_json = json.loads(json.dumps(stats))
    assert set(stats_json["per_language"].keys()) >= {"th", "en", "mixed", "other"}
    assert stats_json["per_language"]["th"]["kept_docs"] == 1
    assert stats_json["per_language"]["en"]["kept_docs"] == 1
    assert stats_json["per_language"]["mixed"]["kept_docs"] == 1
    assert stats_json["per_language"]["other"]["kept_docs"] == 0

    step_map = {s["name"]: s for s in stats_json["steps"]}
    lid_details = step_map["lid_router"]["details"]
    assert lid_details["detected_counts"]["th"] == 3  # th_doc, th_dup, th_bad_spam
    assert lid_details["detected_counts"]["en"] == 3  # en_doc, en_dup, en_bad_short
    assert lid_details["detected_counts"]["mixed"] == 1
    assert lid_details["detected_counts"]["other"] == 1  # japanese_other_doc
    assert lid_details["routes"]["th"]["dropped_docs"] == 1
    assert lid_details["routes"]["en"]["dropped_docs"] == 1
    assert lid_details["routes"]["mixed"]["kept_docs"] == 1

    # MinHash LSH in auto mode must have processed both word (EN) and char (TH/mixed) docs.
    lsh_details = step_map["minhash_lsh"]["details"]
    assert lsh_details["mode_counts"]["word"] == 2
    assert lsh_details["mode_counts"]["char"] == 3
    assert lsh_details["near_duplicates"] == 2


# ---------------------------------------------------------------------------
# 5. Disk-Backed MinHash LSH: Resource Cleanup, Persistence, Eviction, Rehydration
# ---------------------------------------------------------------------------


def test_minhash_lsh_disk_backed_cleanup_eviction_and_rehydration(tmp_path: Path) -> None:
    # 1. Temp SQLite cleanup on close()
    cleaner = CLEANER_REGISTRY.create(
        "minhash_lsh", shingle_mode="word", threshold=0.80, num_perm=64
    )
    temp_dir = cleaner._temp_dir
    assert temp_dir is not None and temp_dir.exists()
    base_text = (
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi"
    )
    assert cleaner.process(Document(id="1", text=base_text, lang="en")) is not None
    assert cleaner.process(Document(id="2", text=base_text, lang="en")) is None
    st = cleaner.stats()
    assert st["backend"] == "sqlite_lsh"
    assert st["clusters"]["total_clusters"] == 1
    assert st["clusters"]["max_cluster_size"] == 2
    cleaner.close()
    assert not temp_dir.exists()

    # 2. Persistent storage_path + cluster rehydration (logarithmic copies)
    db_file = tmp_path / "lsh" / "persist.sqlite3"
    rehyd = CLEANER_REGISTRY.create(
        "minhash_lsh",
        shingle_mode="word",
        threshold=0.85,
        num_perm=64,
        storage_path=str(db_file),
        rehydrate_clusters=True,
        max_cluster_copies=3,
    )
    kept_copies = [rehyd.process(Document(id=f"c{i}", text=base_text, lang="en")) for i in range(6)]
    kept_count = sum(1 for d in kept_copies if d is not None)
    # 1st kept (size=1), 2nd rehydrated (size=2 -> target=2), 4th rehydrated (size=4 -> target=3), capped at 3.
    assert kept_count == 3
    assert rehyd.stats()["rehydrated_docs"] == 2
    rehyd.close()
    assert db_file.exists()

    # 3. Sliding-window max_docs_in_index eviction bounds index growth.
    bounded = CLEANER_REGISTRY.create(
        "minhash_lsh",
        shingle_mode="word",
        threshold=0.85,
        num_perm=64,
        max_docs_in_index=3,
    )
    for i in range(6):
        text = (
            f"unique topic number {i} with distinct words aaa{i} bbb{i} ccc{i} ddd{i} eee{i} fff{i}"
        )
        assert bounded.process(Document(id=f"u{i}", text=text, lang="en")) is not None
    bst = bounded.stats()
    assert bst["indexed_docs"] == 3
    assert bst["evicted_docs"] == 3
    assert bst["clusters"]["total_clusters"] == 3
    first = "unique topic number 0 with distinct words aaa0 bbb0 ccc0 ddd0 eee0 fff0"
    assert bounded.process(Document(id="again", text=first, lang="en")) is not None
    bounded.close()


# ---------------------------------------------------------------------------
# 6. Safe Custom Regex & Safe Expression / Polars Plugin Security + Function
# ---------------------------------------------------------------------------


def test_custom_regex_and_safe_expr_functionality_and_security() -> None:
    # Regex replace mode
    repl = CLEANER_REGISTRY.create(
        "custom_regex_filter",
        pattern=r"https?://\S+",
        mode="replace",
        replacement="[URL]",
    )
    out = repl.process(Document(id="1", text="Visit https://example.com/a for info", lang="en"))
    assert out is not None and out.text == "Visit [URL] for info"

    # Regex ReDoS timeout protection (catastrophic backtracking must NOT hang)
    redos = CLEANER_REGISTRY.create(
        "custom_regex_filter",
        pattern=r"(a|aa)+$",
        mode="drop_if_match",
        timeout_s=0.02,
    )
    evil_doc = Document(id="redos", text="a" * 45 + "!", lang="en")
    res, reason = redos.process_with_reason(evil_doc)
    assert res is None
    assert reason == "regex_timeout"
    assert redos.stats()["regex_timeouts"] == 1

    # Safe expression filter
    expr_filter = CLEANER_REGISTRY.create(
        "custom_expr_filter",
        expr="char_len >= 20 and thai_ratio > 0.5 and not icontains('spam')",
    )
    assert (
        expr_filter.process(Document(id="ok", text="สวัสดีประเทศไทยยินดีต้อนรับทุกท่าน", lang="th"))
        is not None
    )
    assert (
        expr_filter.process(Document(id="bad", text="สวัสดีประเทศไทย SPAM โฆษณา", lang="th")) is None
    )
    assert (
        expr_filter.process(
            Document(id="en", text="Pure English text longer than twenty chars", lang="en")
        )
        is None
    )

    # Safe Polars pushdown helper executes on real DataFrame
    pl_expr = compile_to_polars_expr("char_len >= 5 and contains('fit') and not startswith('bad')")
    df = pl.DataFrame({"text": ["fit_ok", "bad_fit", "no", "fit"]})
    filtered = df.filter(pl_expr)["text"].to_list()
    assert filtered == ["fit_ok"]

    # Security: arbitrary code execution / attribute traversal / lambdas / imports MUST be rejected.
    unsafe_exprs = [
        "__import__('os').system('echo pwned')",
        "text.__class__.__mro__",
        "(lambda x: x)(1)",
        "[c for c in text]",
        "eval('1 + 1')",
        "open('/etc/passwd')",
    ]
    for bad in unsafe_exprs:
        with pytest.raises((ValidationError, UnsafeExpressionError)):
            CLEANER_REGISTRY.create("custom_expr_filter", expr=bad)


# ---------------------------------------------------------------------------
# 7. PipelineRunner Edge Cases: Disabled Steps, Length Bounds, Script Ratio, Close
# ---------------------------------------------------------------------------


def test_pipeline_runner_disabled_steps_length_bounds_and_closed_guard() -> None:
    cleaners = [
        {"name": "length_bounds", "enabled": True, "min_chars": 10, "max_chars": 50},
        {"name": "script_ratio", "enabled": False, "min_thai_ratio": 0.99},
    ]
    docs = [
        Document(id="1", text="short"),
        Document(id="2", text="valid english length"),
        Document(id="3", text="x" * 80),
    ]
    runner = PipelineRunner(cleaners=cleaners, language="en")
    kept = list(runner.run(docs))
    assert [d.id for d in kept] == ["2"]
    assert runner.stats["steps"][1]["enabled"] is False
    runner.close()
    runner.close()  # Idempotent close
    with pytest.raises(RuntimeError, match="closed"):
        list(runner.run(docs))


def test_mojibake_variants_and_gopher_line_rules_and_non_english_latin_lid() -> None:
    # UTF-8 Thai decoded as CP874/TIS-620 (produces เน€/เธ°/etc.) and U+FFFD replacement chars.
    moj = CLEANER_REGISTRY.create("tis620_mojibake", max_mojibake_ratio=0.02)
    sample_th = "ประเทศไทยตั้งอยู่ในภูมิภาคเอเชียตะวันออกเฉียงใต้มีประวัติศาสตร์อันยาวนาน"
    utf8_as_cp874 = sample_th.encode("utf-8").decode("cp874", errors="replace")
    res_cp874, reason_cp874 = moj.process_with_reason(Document(id="m1", text=utf8_as_cp874))
    assert res_cp874 is None and reason_cp874 in {"tis620_mojibake", "replacement_char_mojibake"}
    # Legitimate English/French loanwords with isolated accents must NOT trigger mojibake.
    clean_loan = Document(
        id="m2", text="The café served résumé reviews and naïve algorithms calmly."
    )
    assert moj.process(clean_loan) is not None

    # English Gopher bullet, ellipsis, and terminal punctuation line rules.
    eng = CLEANER_REGISTRY.create("english_gopher_fineweb", min_words=20)
    bullet_spam = "\n".join(
        [f"- item number {i} of the list and more words here." for i in range(10)]
    )
    assert eng.process_with_reason(Document(id="b1", text=bullet_spam)) == (
        None,
        "high_bullet_line_ratio",
    )

    ellipsis_spam = "\n".join(
        [
            f"The story continues with many additional words and descriptive details across every single sentence in chapter {i}..."
            for i in range(6)
        ]
    )
    assert eng.process_with_reason(Document(id="e1", text=ellipsis_spam)) == (
        None,
        "high_ellipsis_line_ratio",
    )

    no_punct_lines = "\n".join(
        [f"The quick brown fox jumps over the lazy dog line {i}" for i in range(6)]
    )
    assert eng.process_with_reason(Document(id="p1", text=no_punct_lines)) == (
        None,
        "low_terminal_punct_line_ratio",
    )

    # LID router rejects non-English Latin (e.g. French) instead of misrouting it as English.
    router = CLEANER_REGISTRY.create("lid_router", min_confidence=0.45, allow_mixed_th_en=True)
    french = Document(
        id="fr1",
        text=(
            "Bonjour à tous, aujourd'hui nous étudions l'architecture des systèmes distribués "
            "avec une grande précision et plusieurs expériences très intéressantes."
        ),
    )
    out_fr, reason_fr = router.process_with_reason(french)
    assert out_fr is None and reason_fr in {"lid_other_language", "lid_low_confidence"}
    router.close()

    # Combined pattern + expr on custom_regex_filter.
    combo = CLEANER_REGISTRY.create(
        "custom_regex_filter",
        pattern=r"\bSECRET\b",
        mode="replace",
        replacement="[REDACTED]",
        expr="char_len >= 15 and contains('[REDACTED]')",
    )
    out_c = combo.process(Document(id="c1", text="This SECRET token stays redacted."))
    assert out_c is not None and out_c.text == "This [REDACTED] token stays redacted."
    assert combo.process(Document(id="c2", text="No match here at all.")) is None
