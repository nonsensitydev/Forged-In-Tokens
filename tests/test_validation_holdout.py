"""Regression tests for leak-free holdout, canonical Unicode matching, bindings, legacy & resume."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import torch
from tokenizers import Tokenizer

from fit.config.composer import compose
from fit.config.schema import FitConfig
from fit.data import tokenizer_lab
from fit.data.holdout import (
    HOLDOUT_FILTER_FILENAME,
    VALIDATION_BINDING_FILENAME,
    HoldoutFilter,
    StreamingHoldoutSelector,
    canonical_text_digest,
    canonicalize_text,
    cleaner_pipeline_fingerprint,
    holdout_rank,
    merge_holdout_filters,
    read_documents,
    verify_validation_binding,
    write_holdout_filter,
)
from fit.data.packer import open_shard_memmap
from fit.data.pipeline import prepare
from fit.data.records import Document
from fit.runtime.streaming_loader import StreamingParquetLoader
from fit.runtime.trainer import Trainer, _find_latest_tokenizer


def _make_en_doc(rng: random.Random, tag: str) -> str:
    words = [
        "geology",
        "coastal",
        "currents",
        "ecology",
        "archaeology",
        "astronomy",
        "botany",
        "sampling",
        "minerals",
        "biodiversity",
        "migration",
        "sediment",
        "weather",
        "temperature",
        "farming",
        "villages",
        "history",
        "education",
        "language",
        "rivers",
        "forests",
        "libraries",
        "instruments",
        "circuits",
        "kernels",
        "tensors",
        "optimizers",
        "gradients",
        "checkpoints",
        "sequences",
        "shards",
        "algorithms",
        "telemetry",
        "compilers",
        "matrices",
        "spectra",
        "catalysts",
        "turbines",
        "orbits",
        "isotopes",
    ]
    picked = rng.sample(words, 26)
    return (
        f"Record {tag}: The researchers carefully examined {picked[0]}, {picked[1]}, and {picked[2]} "
        f"across {picked[3]} and {picked[4]} while measuring {picked[5]}, {picked[6]}, {picked[7]}, "
        f"and {picked[8]} under controlled laboratory settings. Additional experiments compared "
        f"{picked[9]}, {picked[10]}, {picked[11]}, {picked[12]}, and {picked[13]} against baseline "
        f"observations from {picked[14]}, {picked[15]}, {picked[16]}, and {picked[17]} in the field. "
        f"Final verification confirmed that {picked[18]}, {picked[19]}, {picked[20]}, {picked[21]}, "
        f"{picked[22]}, {picked[23]}, {picked[24]}, and {picked[25]} behaved consistently."
    )


def _make_th_doc(rng: random.Random, tag: str) -> str:
    topics = [
        "ระบบนิเวศลุ่มน้ำ",
        "การประมวลผลภาษาไทย",
        "คลังข้อมูลดิจิทัล",
        "เทคโนโลยีชีวภาพ",
        "การพยากรณ์อากาศ",
        "สถาปัตยกรรมคอมพิวเตอร์",
        "พลังงานหมุนเวียน",
        "วรรณกรรมร่วมสมัย",
        "เศรษฐศาสตร์มหภาค",
        "ดาราศาสตร์เชิงสังเกต",
        "การเกษตรแม่นยำสูง",
        "หุ่นยนต์อุตสาหกรรม",
    ]
    tails = [
        "เพื่อยกระดับความแม่นยำในการวิเคราะห์ข้อมูลภาคสนามอย่างต่อเนื่องและมีประสิทธิภาพ",
        "โดยอาศัยการตรวจสอบคุณภาพข้อความและการจัดกลุ่มเอกสารอัตโนมัติในห้องปฏิบัติการ",
        "พร้อมทั้งบันทึกสถิติการทดลองทุกขั้นตอนอย่างเป็นระบบและโปร่งใสสำหรับนักวิจัย",
        "ภายใต้มาตรฐานการคัดกรองและปรับเทียบอักขระยูนิโค้ดระดับสากลเพื่อให้แบบจำลองเรียนรู้ได้ดี",
    ]
    p = rng.sample(topics, 4)
    t1, t2 = rng.sample(tails, 2)
    return (
        f"บทความ {tag}: คณะผู้วิจัยได้สำรวจน้ำและ{p[0]}เชื่อมโยงกับ{p[1]} {t1} "
        f"จากนั้นจึงเปรียบเทียบผลกับกรณีศึกษาด้าน{p[2]}และ{p[3]} {t2}"
    )


def _tiny_cfg(
    sources: list[dict[str, Any]],
    *,
    lang: str = "th",
    val_splits: list[str] | None = None,
    val_holdout_mb: float = 0.05,
    cleaners: list[dict[str, Any]] | None = None,
    parent_checkpoint: str | None = None,
) -> FitConfig:
    splits = val_splits if val_splits is not None else ([lang] if lang != "th_en" else ["th", "en"])
    overrides: dict[str, Any] = {
        "experiment": {
            "device": "cpu",
            "seed": 1337,
            "verbosity": 1,
            "mode": "cpt" if parent_checkpoint else "scratch",
            "parent_checkpoint": parent_checkpoint,
        },
        "data": {
            "sources": sources,
            "tokenizer": {"vocab_size": 512, "sample_gb": 0.01},
            "packing": {
                "seq_len": 64,
                "shard_tokens": 1024,
                "val_holdout_mb": val_holdout_mb,
                "val_splits": splits,
            },
            "curriculum": [],
        },
        "model": {
            "d_model": 64,
            "n_layers": 2,
            "n_heads": 4,
            "n_kv_heads": 2,
            "head_dim": 16,
            "mlp_hidden_dim": 128,
        },
        "precision_and_kernels": {
            "compute_dtype": "float32",
            "fp8_backend": "none",
            "torch_compile": {"enabled": False},
            "grad_checkpointing": "none",
        },
        "optimizer": {
            "width_auto_scale": False,
            "matrix_2d": {"plugin": "normuon", "lr": 0.01},
            "other_params": {"plugin": "adamw", "lr": 1e-3},
            "schedule": {"total_tokens": 64 * 20, "warmup_tokens": 64},
            "batch": {"target_tokens_per_step": 64, "micro_batch_size": 1},
        },
        "telemetry_and_watchdog": {
            "log_t0_every_steps": 1,
            "log_t1_every_steps": 2,
            "eager_probe_t2_every_steps": 10,
            "val_eval_every_steps": 2,
            "samples_every_steps": 10,
            "checkpoint_every_tokens": 128,
            "eval_val_splits": splits,
        },
    }
    if cleaners is not None:
        overrides["data"]["cleaners"] = cleaners
    return compose("custom", lang, overrides)


def _decode_packed_sequences(bin_path: Path, tokenizer: Tokenizer, seq_len: int) -> list[str]:
    arr = np.asarray(open_shard_memmap(bin_path, seq_len=seq_len, dtype="uint16"))
    return [tokenizer.decode(row.tolist(), skip_special_tokens=True) for row in arr]


def test_canonicalize_and_holdout_filter_in_memory_and_mmap(tmp_path: Path) -> None:
    # Unicode NFC vs NFD, CRLF vs LF, BOM/ZWSP, Thai decomposed SARA AM & misordered tone+vowel
    en_nfc = "Caf\u00e9 study\nline two"
    en_nfd = "\ufeffCafe\u0301\u200b study\r\nline two  "
    assert canonicalize_text(en_nfc) == canonicalize_text(en_nfd)
    assert canonical_text_digest(en_nfc) == canonical_text_digest(en_nfd)
    assert holdout_rank(en_nfc, 42) == holdout_rank(en_nfd, 42)

    th_canon = "น้ำดีมากที่สุด"
    th_decomposed = "\ufeffน\u0e49\u0e4d\u0e32ด\u0e35มากท\u0e48\u0e35สุด\u200b\r\n"
    th_swapped = "น\u0e33\u0e49ดีมากท\u0e48\u0e35สุด"
    assert canonicalize_text(th_canon) == canonicalize_text(th_decomposed)
    assert canonicalize_text(th_canon) == canonicalize_text(th_swapped)
    assert canonical_text_digest(th_canon) == canonical_text_digest(th_decomposed)
    assert canonical_text_digest(th_canon) == canonical_text_digest(th_swapped)

    # Write holdout_filter.bin deterministically and test BOTH in-memory and mmap binary search
    cleaned_texts = [f"held document number {i}" for i in range(64)]
    raw_texts = [f"raw cookie banner\nheld document number {i}" for i in range(64)]
    f1 = tmp_path / "f1.bin"
    f2 = tmp_path / "f2.bin"
    s1 = write_holdout_filter(
        f1,
        [canonical_text_digest(t) for t in cleaned_texts],
        [canonical_text_digest(t) for t in raw_texts],
    )
    s2 = write_holdout_filter(
        f2,
        [canonical_text_digest(t) for t in reversed(cleaned_texts)],
        [canonical_text_digest(t) for t in reversed(raw_texts)],
    )
    assert s1["sha256"] == s2["sha256"]

    with (
        HoldoutFilter(f1, in_memory_limit=65_536) as mem_hf,
        HoldoutFilter(f1, in_memory_limit=0) as mmap_hf,
    ):
        assert not mem_hf.uses_mmap
        assert mmap_hf.uses_mmap
        for t in cleaned_texts + raw_texts:
            assert mem_hf.is_cleaned_excluded(t)
            assert mmap_hf.is_cleaned_excluded(t)
            assert mem_hf.is_raw_excluded(f"\ufeff{t}\r\n")
            assert mmap_hf.is_raw_excluded(f"\ufeff{t}\r\n")
        assert not mem_hf.is_cleaned_excluded("completely unseen document")
        assert not mmap_hf.is_cleaned_excluded("completely unseen document")

        # Merge with a second filter
        f3 = tmp_path / "f3.bin"
        extra = "brand new heldout doc"
        write_holdout_filter(f3, [canonical_text_digest(extra)])
        merged = tmp_path / "merged.bin"
        with HoldoutFilter(f3) as hf3:
            merge_holdout_filters(merged, [mem_hf, hf3])
        with HoldoutFilter(merged, in_memory_limit=0) as mhf:
            assert mhf.is_cleaned_excluded(cleaned_texts[0])
            assert mhf.is_cleaned_excluded(extra)
            assert not mhf.is_cleaned_excluded("still unseen")


def test_streaming_holdout_selector_zero_leakage_under_eviction_and_duplicates() -> None:
    # Force frequent heap eviction with a tiny cap_bytes while feeding interleaved duplicates
    selector = StreamingHoldoutSelector(
        ["en", "th"],
        val_holdout_mb=0.0005,  # ~524 bytes per split -> forces continuous eviction!
        seed=777,
        max_holdout_fraction=0.10,
    )
    base_en = [
        f"English sample doc {i:03d} with unique body text payload {i * 17}." for i in range(40)
    ]
    base_th = [
        f"เอกสารภาษาไทยตัวอย่างที่ {i:03d} สำหรับทดสอบน้ำและระบบคัดกรอง {i * 19}" for i in range(40)
    ]

    # Interleave early copies, Unicode variants, and late duplicates
    stream: list[Document] = []
    for round_idx in range(3):
        for i, txt in enumerate(base_en):
            variant = f"\ufeff{txt}\r\n" if round_idx == 2 else txt
            stream.append(Document(id=f"en_{round_idx}_{i}", text=variant, source="s", lang="en"))
        for i, txt in enumerate(base_th):
            variant = txt.replace("น้ำ", "น\u0e49\u0e4d\u0e32") if round_idx == 1 else txt
            stream.append(Document(id=f"th_{round_idx}_{i}", text=variant, source="s", lang="th"))

    yielded_train: list[Document] = []
    for doc in stream:
        yielded_train.extend(selector.process(doc, raw_text=doc.text))
    yielded_train.extend(selector.finalize())

    assert len(selector.val_docs) >= 2
    assert len(yielded_train) > 0
    val_digests = {canonical_text_digest(d.text) for d in selector.val_docs}
    train_digests = {canonical_text_digest(d.text) for d in yielded_train}
    assert val_digests == selector.held_cleaned_digests
    assert val_digests.isdisjoint(train_digests)


def test_streaming_prep_and_loader_exclude_all_val_occurrences_duplicates_unicode_multisource_epochs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = random.Random(2026)
    src_a_dir = tmp_path / "src_a"
    src_b_dir = tmp_path / "src_b"
    src_a_dir.mkdir()
    src_b_dir.mkdir()

    # Create 20 distinct Thai docs; plant exact duplicates + canonical Unicode variants across
    # multiple files and multiple sources.
    distinct_docs = [_make_th_doc(rng, f"UNIQ_{i:03d}") for i in range(20)]

    # File A1: first 12 docs + early duplicate of doc 0..3
    rows_a1 = [{"text": d} for d in distinct_docs[:12]] + [
        {"text": distinct_docs[i]} for i in range(4)
    ]
    pl.DataFrame(rows_a1).write_parquet(src_a_dir / "part_000.parquet")

    # File A2: remaining 8 docs + BOM/CRLF/decomposed SARA AM variants of ALL 20 docs!
    decomposed_nam = "น\u0e49\u0e4d\u0e32"
    swapped_nam = "น\u0e33\u0e49"
    rows_a2 = [{"text": d} for d in distinct_docs[12:]] + [
        {"text": f"\ufeff{d.replace('น้ำ', decomposed_nam)}\r\n"} for d in distinct_docs
    ]
    pl.DataFrame(rows_a2).write_parquet(src_a_dir / "part_001.parquet")

    # Source B: another full copy of all 20 docs with ZWSP + swapped SARA AM/tone!
    rows_b = [{"text": f"\u200b{d.replace('น้ำ', swapped_nam)}  "} for d in distinct_docs]
    pl.DataFrame(rows_b).write_parquet(src_b_dir / "extra.parquet")

    proj = tmp_path / "proj_stream"
    proj.mkdir()
    sources = [
        {"name": "src_a", "parquet_glob": str(src_a_dir), "text_column": "text"},
        {"name": "src_b", "parquet_glob": str(src_b_dir), "text_column": "text"},
    ]
    cfg = _tiny_cfg(sources, lang="th", val_splits=["th"], val_holdout_mb=0.05)

    # Spy on train_tokenizer to verify ZERO held-out canonical texts enter tokenizer training!
    orig_train_tok = tokenizer_lab.train_tokenizer
    seen_in_tok_train: list[bytes] = []

    def _spy_train_tokenizer(documents, *args, **kwargs):
        captured: list[Document] = []
        for d in documents:
            seen_in_tok_train.append(canonical_text_digest(d.text))
            captured.append(d)
        return orig_train_tok(iter(captured), *args, **kwargs)

    monkeypatch.setattr(tokenizer_lab, "train_tokenizer", _spy_train_tokenizer)

    artifacts = prepare(proj, cfg.model_dump(mode="python"), until="tokenizer_streaming")
    tok_art = artifacts["tokenizer"]
    tok_dir = tok_art.path
    tok_file = tok_dir / "tokenizer.json"
    filter_file = tok_dir / HOLDOUT_FILTER_FILENAME
    binding_file = tok_dir / VALIDATION_BINDING_FILENAME

    assert tok_file.is_file()
    assert filter_file.is_file()
    assert binding_file.is_file()
    assert (tok_dir / "val_th.bin").is_file()

    # Verify zero leakage into tokenizer training
    with HoldoutFilter(filter_file) as hf:
        assert hf.cleaned_count >= 1
        assert len(seen_in_tok_train) > 0
        leaked_to_tok = [d for d in seen_in_tok_train if hf.contains_any_digest(d)]
        assert leaked_to_tok == []

        held_tags = {
            f"UNIQ_{i:03d}" for i, txt in enumerate(distinct_docs) if hf.is_cleaned_excluded(txt)
        }
        assert len(held_tags) >= 1

    # Verify binding passes cleanly
    binding = verify_validation_binding(
        tok_dir,
        tokenizer_path=tok_file,
        cleaners=[c.model_dump(mode="python") for c in cfg.data.cleaners],
        language_preset=cfg.presets.language,
        require_binding=True,
        require_cleaner_match=True,
        data_mode="streaming_parquet",
    )
    assert binding is not None

    # Stream 3 FULL EPOCHS through StreamingParquetLoader and verify ZERO held-out tags leak!
    tok = Tokenizer.from_file(str(tok_file))
    loader = StreamingParquetLoader(
        sources,
        tokenizer=tok,
        cleaners=[c.model_dump(mode="python") for c in cfg.data.cleaners],
        language_preset=cfg.presets.language,
        seq_len=64,
        val_dir=tok_dir,
        tokenizer_path=tok_file,
        dedup_window=0,  # Disable sliding recent-dup window so duplicates across epochs are tested strictly by holdout_filter!
    )
    try:
        batches = 0
        while loader.epoch < 3:
            mb = loader.next_micro_batch(2, torch.device("cpu"))
            batches += 1
            for seq_row in mb["input_ids"].tolist():
                decoded = tok.decode(seq_row, skip_special_tokens=True)
                for tag in held_tags:
                    assert tag not in decoded, f"Held-out doc {tag} leaked at epoch {loader.epoch}!"
            assert batches < 500
        # Every held-out doc has >= 3 copies per epoch across 3 epochs!
        assert loader.holdout_excluded_total >= len(held_tags) * 3 * 3
    finally:
        loader.close()


def test_packed_prep_excludes_canonical_unicode_duplicates_and_binds_validation(
    tmp_path: Path,
) -> None:
    rng = random.Random(9001)
    src_a = tmp_path / "a.parquet"
    src_b = tmp_path / "b.parquet"

    distinct_en = [_make_en_doc(rng, f"PK_{i:03d}") for i in range(18)]
    # Plant canonical Unicode equivalents (NFD accent + BOM + CRLF) across two sources,
    # with cleaners=[] so canonical Unicode grouping in holdout.partition() is tested directly!
    rows_a = [{"text": f"Caf\u00e9 {d}"} for d in distinct_en]
    rows_b = [{"text": f"\ufeffCafe\u0301 {d}\r\n"} for d in distinct_en]
    pl.DataFrame(rows_a).write_parquet(src_a)
    pl.DataFrame(rows_b).write_parquet(src_b)

    proj = tmp_path / "proj_pack"
    proj.mkdir()
    sources = [
        {"name": "src_a", "parquet_glob": str(src_a), "text_column": "text"},
        {"name": "src_b", "parquet_glob": str(src_b), "text_column": "text"},
    ]
    cfg = _tiny_cfg(sources, lang="en", val_splits=["en"], val_holdout_mb=0.05, cleaners=[])
    arts = prepare(proj, cfg.model_dump(mode="python"), until="pack")

    clean_dir = arts["clean"].path
    pack_dir = arts["pack"].path
    tok_file = arts["tokenizer"].path / "tokenizer.json"

    train_docs = list(read_documents(clean_dir / "train.jsonl"))
    val_docs = list(read_documents(clean_dir / "val.jsonl"))
    assert len(train_docs) + len(val_docs) == len(rows_a) + len(rows_b)
    assert len(val_docs) >= 2  # Both NFC and NFD copies grouped together into val!
    assert {canonical_text_digest(d.text) for d in val_docs}.isdisjoint(
        canonical_text_digest(d.text) for d in train_docs
    )

    assert (clean_dir / HOLDOUT_FILTER_FILENAME).is_file()
    assert (pack_dir / HOLDOUT_FILTER_FILENAME).is_file()
    assert (pack_dir / VALIDATION_BINDING_FILENAME).is_file()

    # Verify packed shard tokens contain ZERO held-out tags
    tok = Tokenizer.from_file(str(tok_file))
    held_tags = {f"PK_{i:03d}" for i in range(18) if any(f"PK_{i:03d}" in d.text for d in val_docs)}
    assert held_tags
    for shard in sorted(pack_dir.glob("shard_*.bin")):
        for decoded in _decode_packed_sequences(shard, tok, seq_len=64):
            for tag in held_tags:
                assert tag not in decoded

    # Verify the new packed artifact can ALSO safely bind a streaming_parquet Trainer!
    trainer = Trainer(
        proj,
        cfg,
        pack_dir=pack_dir,
        tokenizer_path=tok_file,
        data_mode="streaming_parquet",
        max_steps=2,
        install_signal_handlers=False,
    )
    res = trainer.train()
    assert res["step"] == 2
    assert res["holdout_excluded_docs"] >= len(held_tags)


def test_continued_training_parent_holdout_excludes_base_val_in_packed_and_streaming(
    tmp_path: Path,
) -> None:
    rng = random.Random(5150)
    base_pq = tmp_path / "base.parquet"
    cont_pq = tmp_path / "continued.parquet"

    base_docs = [_make_en_doc(rng, f"BASE_{i:03d}") for i in range(16)]
    new_docs = [_make_en_doc(rng, f"CONT_{i:03d}") for i in range(16)]
    pl.DataFrame({"text": base_docs}).write_parquet(base_pq)
    # Continued training corpus overlaps with ALL base docs (including Unicode variants of base val!)
    pl.DataFrame({"text": [f"\ufeff{d}\r\n" for d in base_docs] + new_docs}).write_parquet(cont_pq)

    # 1. Base project (packed + 2 training steps -> checkpoint with validation_binding)
    base_proj = tmp_path / "base_proj"
    base_proj.mkdir()
    base_cfg = _tiny_cfg(
        [{"name": "base", "parquet_glob": str(base_pq), "text_column": "text"}],
        lang="en",
        val_splits=["en"],
        val_holdout_mb=0.05,
        cleaners=[],
    )
    base_arts = prepare(base_proj, base_cfg.model_dump(mode="python"), until="pack")
    base_pack = base_arts["pack"].path
    base_tok = base_arts["tokenizer"].path / "tokenizer.json"
    base_val_docs = list(read_documents(base_arts["clean"].path / "val.jsonl"))
    base_val_digests = {canonical_text_digest(d.text) for d in base_val_docs}
    base_val_tags = {
        f"BASE_{i:03d}" for i in range(16) if any(f"BASE_{i:03d}" in d.text for d in base_val_docs)
    }
    assert base_val_tags

    base_trainer = Trainer(
        base_proj,
        base_cfg,
        pack_dir=base_pack,
        tokenizer_path=base_tok,
        data_mode="packed",
        run_id="base_run",
        max_steps=2,
        install_signal_handlers=False,
    )
    base_out = base_trainer.train()
    base_ckpt = Path(base_out["last_checkpoint"])

    # 2. Continued training Stage 2 in PACKED mode referencing experiment.parent_checkpoint
    cont_proj = tmp_path / "cont_proj"
    cont_proj.mkdir()
    cont_cfg = _tiny_cfg(
        [{"name": "cont", "parquet_glob": str(cont_pq), "text_column": "text"}],
        lang="en",
        val_splits=["en"],
        val_holdout_mb=0.05,
        cleaners=[],
        parent_checkpoint=str(base_ckpt),
    )
    cont_arts = prepare(cont_proj, cont_cfg.model_dump(mode="python"), until="pack")
    cont_train_docs = list(read_documents(cont_arts["clean"].path / "train.jsonl"))
    cont_train_digests = {canonical_text_digest(d.text) for d in cont_train_docs}
    # Zero base held-out docs leak into Stage 2 packed train split!
    assert base_val_digests.isdisjoint(cont_train_digests)
    assert cont_arts["clean"].stats.get("excluded_by_parent_holdout", 0) == len(base_val_docs)

    # Stage 2's holdout_filter.bin carries the union of base + Stage 2 held-out digests
    with HoldoutFilter(cont_arts["pack"].path / HOLDOUT_FILTER_FILENAME) as cont_hf:
        for digest in base_val_digests:
            assert cont_hf.contains_cleaned_digest(digest)

    # 3. Continued training Stage 2 in STREAMING mode with parent_checkpoint set
    cont_stream_proj = tmp_path / "cont_stream_proj"
    cont_stream_proj.mkdir()
    cont_stream_cfg = _tiny_cfg(
        [{"name": "cont", "parquet_glob": str(cont_pq), "text_column": "text"}],
        lang="en",
        val_splits=["en"],
        val_holdout_mb=0.05,
        cleaners=[],
        parent_checkpoint=str(base_ckpt),
    )
    # Build Stage 2 streaming artifacts (automatically excludes base val too!)
    s2_arts = prepare(
        cont_stream_proj,
        cont_stream_cfg.model_dump(mode="python"),
        until="tokenizer_streaming",
    )
    s2_dir = s2_arts["tokenizer"].path
    s2_tok = s2_dir / "tokenizer.json"
    s2_trainer = Trainer(
        cont_stream_proj,
        cont_stream_cfg,
        pack_dir=s2_dir,
        tokenizer_path=s2_tok,
        data_mode="streaming_parquet",
        run_id="cont_stream_run",
        max_steps=3,
        install_signal_handlers=False,
    )
    # Inspect streaming loader over 2 epochs to confirm ZERO base val tags leak
    tok_obj = Tokenizer.from_file(str(s2_tok))
    while s2_trainer.loader.epoch < 2:
        mb = s2_trainer.loader.next_micro_batch(1, torch.device("cpu"))
        decoded = tok_obj.decode(mb["input_ids"][0].tolist(), skip_special_tokens=True)
        for tag in base_val_tags:
            assert tag not in decoded
    s2_trainer._close_resources()
    s2_trainer.storage.close()


def test_legacy_unsafe_direct_validation_fails_closed_with_actionable_guidance(
    tmp_path: Path,
) -> None:
    rng = random.Random(31415)
    pq = tmp_path / "data.parquet"
    pl.DataFrame({"text": [_make_en_doc(rng, f"LEG_{i:03d}") for i in range(16)]}).write_parquet(pq)

    proj = tmp_path / "legacy_proj"
    proj.mkdir()
    cfg = _tiny_cfg(
        [{"name": "src", "parquet_glob": str(pq), "text_column": "text"}],
        lang="en",
        val_splits=["en"],
        val_holdout_mb=0.05,
        cleaners=[],
    )
    arts = prepare(proj, cfg.model_dump(mode="python"), until="tokenizer_streaming")
    valid_dir = arts["tokenizer"].path

    # 1. Simulate legacy tokenizer_streaming directory (has tokenizer.json + val_en.bin, NO binding/filter)
    legacy_dir = tmp_path / "legacy_tok_dir"
    shutil.copytree(valid_dir, legacy_dir)
    (legacy_dir / VALIDATION_BINDING_FILENAME).unlink()
    (legacy_dir / HOLDOUT_FILTER_FILENAME).unlink()

    with pytest.raises(ValueError, match="Unsafe legacy direct validation") as exc_info:
        Trainer(
            proj,
            cfg,
            pack_dir=legacy_dir,
            tokenizer_path=legacy_dir / "tokenizer.json",
            data_mode="streaming_parquet",
            max_steps=1,
            install_signal_handlers=False,
        )
    msg = str(exc_info.value)
    assert "tokenizer_streaming" in msg
    assert "holdout_filter.bin" in msg

    # Even if pack_dir=None, auto-discovery from tokenizer_path.parent catches legacy val_*.bin!
    with pytest.raises(ValueError, match="Unsafe legacy direct validation"):
        Trainer(
            proj,
            cfg,
            pack_dir=None,
            tokenizer_path=legacy_dir / "tokenizer.json",
            data_mode="streaming_parquet",
            max_steps=1,
            install_signal_handlers=False,
        )

    # 2. Bare tokenizer without any val_dir when eval_val_splits is configured -> fails closed!
    bare_tok_dir = tmp_path / "bare_tok"
    bare_tok_dir.mkdir()
    shutil.copyfile(valid_dir / "tokenizer.json", bare_tok_dir / "tokenizer.json")
    with pytest.raises(ValueError, match="bound validation and holdout exclusion"):
        Trainer(
            proj,
            cfg,
            pack_dir=None,
            tokenizer_path=bare_tok_dir / "tokenizer.json",
            data_mode="streaming_parquet",
            max_steps=1,
            install_signal_handlers=False,
        )

    # 3. Legacy pack dir without validation_binding: allowed in packed mode, FAILS CLOSED in streaming mode!
    pack_arts = prepare(proj, cfg.model_dump(mode="python"), until="pack")
    legacy_pack_dir = tmp_path / "legacy_pack"
    shutil.copytree(pack_arts["pack"].path, legacy_pack_dir)
    (legacy_pack_dir / VALIDATION_BINDING_FILENAME).unlink()
    (legacy_pack_dir / HOLDOUT_FILTER_FILENAME).unlink()
    pack_tok = pack_arts["tokenizer"].path / "tokenizer.json"

    with pytest.raises(ValueError, match="Unsafe legacy direct validation"):
        Trainer(
            proj,
            cfg,
            pack_dir=legacy_pack_dir,
            tokenizer_path=pack_tok,
            data_mode="streaming_parquet",
            max_steps=1,
            install_signal_handlers=False,
        )
    # Packed mode remains backward-compatible for legacy packed shards (already segregated)
    packed_trainer = Trainer(
        proj,
        cfg,
        pack_dir=legacy_pack_dir,
        tokenizer_path=pack_tok,
        data_mode="packed",
        max_steps=1,
        install_signal_handlers=False,
    )
    assert packed_trainer.train()["step"] == 1

    # 4. Legacy streaming_parquet checkpoint (missing validation_binding) fails closed on resume!
    good_trainer = Trainer(
        proj,
        cfg,
        pack_dir=valid_dir,
        tokenizer_path=valid_dir / "tokenizer.json",
        data_mode="streaming_parquet",
        run_id="good_stream_run",
        max_steps=2,
        install_signal_handlers=False,
    )
    out = good_trainer.train()
    legacy_ckpt = tmp_path / "legacy_stream_ckpt"
    shutil.copytree(Path(out["last_checkpoint"]), legacy_ckpt)
    st_path = legacy_ckpt / "trainer_state.json"
    st = json.loads(st_path.read_text(encoding="utf-8"))
    st.pop("validation_binding", None)
    st_path.write_text(json.dumps(st), encoding="utf-8")

    with pytest.raises(ValueError, match="legacy streaming_parquet checkpoint"):
        Trainer(
            proj,
            cfg,
            pack_dir=valid_dir,
            tokenizer_path=valid_dir / "tokenizer.json",
            data_mode="streaming_parquet",
            run_id="good_stream_run",
            resume_checkpoint=legacy_ckpt,
            max_steps=1,
            install_signal_handlers=False,
        )


def test_binding_mismatches_and_cleaner_bypass_fail_closed(tmp_path: Path) -> None:
    rng = random.Random(2718)
    pq = tmp_path / "en.parquet"
    pl.DataFrame({"text": [_make_en_doc(rng, f"CLN_{i:03d}") for i in range(18)]}).write_parquet(pq)

    proj = tmp_path / "cleaner_proj"
    proj.mkdir()
    sources = [{"name": "en", "parquet_glob": str(pq), "text_column": "text"}]

    # Build streaming tokenizer + val with default English cleaners (includes minhash_lsh)
    cfg_default = _tiny_cfg(sources, lang="en", val_splits=["en"], val_holdout_mb=0.05)
    arts = prepare(proj, cfg_default.model_dump(mode="python"), until="tokenizer_streaming")
    val_dir = arts["tokenizer"].path
    tok_file = val_dir / "tokenizer.json"

    # 1. Stripping stateful minhash_lsh ONLY still matches stateless cleaner fingerprint!
    cleaners_no_minhash = [
        c.model_dump(mode="python") for c in cfg_default.data.cleaners if c.name != "minhash_lsh"
    ]
    assert cleaner_pipeline_fingerprint(cfg_default.data.cleaners, "en") == (
        cleaner_pipeline_fingerprint(cleaners_no_minhash, "en")
    )
    cfg_no_minhash = _tiny_cfg(
        sources, lang="en", val_splits=["en"], val_holdout_mb=0.05, cleaners=cleaners_no_minhash
    )
    ok_trainer = Trainer(
        proj,
        cfg_no_minhash,
        pack_dir=val_dir,
        tokenizer_path=tok_file,
        data_mode="streaming_parquet",
        max_steps=1,
        install_signal_handlers=False,
    )
    assert ok_trainer.train()["step"] == 1

    # 2. Bypassing cleaners (cleaners=[]) in streaming mode FAILS CLOSED!
    cfg_bypass = _tiny_cfg(sources, lang="en", val_splits=["en"], val_holdout_mb=0.05, cleaners=[])
    with pytest.raises(ValueError, match="cleaner pipeline mismatch"):
        Trainer(
            proj,
            cfg_bypass,
            pack_dir=val_dir,
            tokenizer_path=tok_file,
            data_mode="streaming_parquet",
            max_steps=1,
            install_signal_handlers=False,
        )

    # 3. Changing a stateless cleaner parameter (strip_boilerplate=False) FAILS CLOSED!
    altered = [c.model_dump(mode="python") for c in cfg_default.data.cleaners]
    for step in altered:
        if step["name"] == "english_gopher_fineweb":
            step["strip_boilerplate"] = False
    cfg_altered = _tiny_cfg(
        sources, lang="en", val_splits=["en"], val_holdout_mb=0.05, cleaners=altered
    )
    with pytest.raises(ValueError, match="cleaner pipeline mismatch"):
        Trainer(
            proj,
            cfg_altered,
            pack_dir=val_dir,
            tokenizer_path=tok_file,
            data_mode="streaming_parquet",
            max_steps=1,
            install_signal_handlers=False,
        )

    # 4. Wrong tokenizer paired with bound val_dir FAILS CLOSED!
    other_tok = tmp_path / "wrong_tokenizer.json"
    other_tok.write_text(tok_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Tokenizer/validation binding mismatch"):
        Trainer(
            proj,
            cfg_default,
            pack_dir=val_dir,
            tokenizer_path=other_tok,
            data_mode="streaming_parquet",
            max_steps=1,
            install_signal_handlers=False,
        )

    # 5. Tampered holdout_filter.bin FAILS CLOSED!
    tampered_dir = tmp_path / "tampered_dir"
    shutil.copytree(val_dir, tampered_dir)
    hf_path = tampered_dir / HOLDOUT_FILTER_FILENAME
    raw_bytes = bytearray(hf_path.read_bytes())
    raw_bytes[-1] ^= 0xFF
    hf_path.write_bytes(bytes(raw_bytes))
    with pytest.raises(ValueError, match="Holdout exclusion filter digest mismatch"):
        Trainer(
            proj,
            cfg_default,
            pack_dir=tampered_dir,
            tokenizer_path=tampered_dir / "tokenizer.json",
            data_mode="streaming_parquet",
            max_steps=1,
            install_signal_handlers=False,
        )

    # 6. _find_latest_tokenizer prefers co-located streaming val_dir even if an older pack exists!
    _ = prepare(proj, cfg_default.model_dump(mode="python"), until="pack")
    cfg_seed2 = cfg_default.model_dump(mode="python")
    cfg_seed2["experiment"]["seed"] = 9999
    newer_stream = prepare(proj, cfg_seed2, until="tokenizer_streaming")["tokenizer"].path
    found_tok, found_val = _find_latest_tokenizer(proj)
    assert found_tok.resolve() == (newer_stream / "tokenizer.json").resolve()
    assert found_val is not None and found_val.resolve() == newer_stream.resolve()


def test_streaming_trainer_pause_resume_and_cross_binding_resume_rejected(
    tmp_path: Path,
) -> None:
    rng = random.Random(8888)
    pq = tmp_path / "corpus.parquet"
    docs = [_make_en_doc(rng, f"RES_{i:03d}") for i in range(18)]
    pl.DataFrame({"text": docs + docs[:6]}).write_parquet(pq)

    proj = tmp_path / "resume_proj"
    proj.mkdir()
    sources = [{"name": "c", "parquet_glob": str(pq), "text_column": "text"}]
    cfg = _tiny_cfg(sources, lang="en", val_splits=["en"], val_holdout_mb=0.05, cleaners=[])
    arts1 = prepare(proj, cfg.model_dump(mode="python"), until="tokenizer_streaming")
    dir1 = arts1["tokenizer"].path

    # Train 2 steps -> checkpoint saved with validation_binding + finite val_bpb
    t1 = Trainer(
        proj,
        cfg,
        pack_dir=dir1,
        tokenizer_path=dir1 / "tokenizer.json",
        data_mode="streaming_parquet",
        run_id="stream_res_run",
        max_steps=2,
        install_signal_handlers=False,
    )
    out1 = t1.train()
    assert out1["step"] == 2
    assert "val_bpb/overall" in out1["val_bpb"]
    ckpt2 = Path(out1["last_checkpoint"])
    state2 = json.loads((ckpt2 / "trainer_state.json").read_text(encoding="utf-8"))
    assert state2["validation_binding"] is not None
    assert (
        state2["loader_state"]["holdout_filter_sha256"]
        == (state2["validation_binding"]["holdout_filter_sha256"])
    )

    # Resume seamlessly for 2 more steps with the SAME bound validation artifact
    t2 = Trainer(
        proj,
        cfg,
        pack_dir=dir1,
        tokenizer_path=dir1 / "tokenizer.json",
        data_mode="streaming_parquet",
        run_id="stream_res_run",
        resume_checkpoint=ckpt2,
        max_steps=2,
        install_signal_handlers=False,
    )
    out2 = t2.train()
    assert out2["step"] == 4
    assert "val_bpb/overall" in out2["val_bpb"]

    # Attempting to resume the SAME checkpoint against a DIFFERENT seed's holdout set FAILS CLOSED!
    cfg2_dict = cfg.model_dump(mode="python")
    cfg2_dict["experiment"]["seed"] = 4321
    arts2 = prepare(proj, cfg2_dict, until="tokenizer_streaming")
    dir2 = arts2["tokenizer"].path
    cfg2 = FitConfig.model_validate(cfg2_dict)

    with pytest.raises(ValueError, match="Cannot resume"):
        Trainer(
            proj,
            cfg2,
            pack_dir=dir2,
            tokenizer_path=dir2 / "tokenizer.json",
            data_mode="streaming_parquet",
            run_id="stream_res_run",
            resume_checkpoint=ckpt2,
            max_steps=1,
            install_signal_handlers=False,
        )
