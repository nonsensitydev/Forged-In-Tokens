"""Tests for fit.data.packer: BOS Best-Fit, rollover, splitting, masks, curriculum, MP."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from tokenizers import Tokenizer, models, pre_tokenizers

import fit.data.packer as packer_mod
import fit.data.tokenizer_lab as tlab
from fit.core.registry import PACKER_REGISTRY
from fit.data.records import Document, TokenDocument


@pytest.fixture(scope="module")
def bilingual_tokenizer() -> Tokenizer:
    docs = [
        Document(
            id=f"seed_th_{i}",
            text="ประเทศไทยมีภาษาไทยและวรรณยุกต์ที่สวยงาม การเทรนโมเดลภาษาและข้อมูลขนาดใหญ่ " * 2,
            source="th_web",
            lang="th",
        )
        for i in range(40)
    ] + [
        Document(
            id=f"seed_en_{i}",
            text="The quick brown fox jumps over the lazy dog while training neural language models. "
            * 2,
            source="en_web",
            lang="en",
        )
        for i in range(40)
    ]
    tok, _ = tlab.train_tokenizer(
        iter(docs),
        {
            "plugin": "byte_level_bpe",
            "pre_tokenizer": "bilingual_script_isolated",
            "vocab_size": 512,
            "sample_gb": 0.05,
            "language_sampling_weights": {"th": 0.55, "en": 0.45},
            "byte_fallback": True,
        },
        seed=1337,
    )
    return tok


def _make_nonuniform_docs(
    count: int = 350,
    seed: int = 123,
    include_oversized: bool = True,
) -> list[Document]:
    rng = random.Random(seed)
    th_unit = "การเรียนรู้ของเครื่องและการประมวลผลภาษาธรรมชาติภาษาไทย "
    en_unit = "distributed pretraining optimization throughput validation perplexity "
    docs: list[Document] = []
    for i in range(count):
        lang = "th" if i % 2 == 0 else "en"
        unit = th_unit if lang == "th" else en_unit
        if include_oversized and i in (10, 85, 170):
            # Oversized doc (> 2.5x seq_len=2048 tokens)
            reps = 260
        else:
            # Realistic nonuniform lognormal length distribution spanning ~25 to ~1600 tokens
            reps = max(2, min(95, int(rng.lognormvariate(2.5, 0.95))))
        text = f"doc{i} " + (unit * reps) + f"end{i}"
        docs.append(Document(id=f"d_{i:04d}", text=text, source=f"{lang}_web", lang=lang))
    return docs


def _reconstruct_docs_from_shards(
    output_dir: Path,
    shard_entries: list[dict],
    seq_len: int,
    dtype: str,
    bos_id: int,
    eos_id: int,
    strip_bos_eos: bool = True,
) -> dict[str, list[int]]:
    chunks_by_doc: dict[str, list[tuple[int, list[int]]]] = defaultdict(list)
    for entry in shard_entries:
        bin_path = output_dir / entry["file"]
        idx_path = output_dir / entry["idx_file"]
        mm = packer_mod.open_shard_memmap(bin_path, seq_len=seq_len, dtype=dtype)
        try:
            header, seqs, footer = packer_mod.read_shard_index(idx_path)
            assert header["format"] == packer_mod.IDX_FORMAT_VERSION
            assert footer["num_sequences"] == len(seqs) == mm.shape[0]
            for seq_rec in seqs:
                row = mm[seq_rec["seq_idx"]].tolist()
                for span in seq_rec["docs"]:
                    seg = row[span["start"] : span["start"] + span["length"]]
                    if strip_bos_eos:
                        assert seg[0] == bos_id
                        assert seg[-1] == eos_id
                        payload = seg[1:-1]
                    else:
                        payload = seg
                    chunks_by_doc[span["doc_id"]].append((span["chunk_idx"], payload))
        finally:
            del mm

    reconstructed: dict[str, list[int]] = {}
    for doc_id, chunk_list in chunks_by_doc.items():
        chunk_list.sort(key=lambda item: item[0])
        # Chunk indices must be strictly contiguous 0..k-1
        assert [c[0] for c in chunk_list] == list(range(len(chunk_list)))
        reconstructed[doc_id] = [tok for _, payload in chunk_list for tok in payload]
    return reconstructed


# ---------------------------------------------------------------------------
# 1. Registry & StrictParams Contract
# ---------------------------------------------------------------------------


def test_packer_registry_contract_and_strict_validation() -> None:
    assert "bos_best_fit" in PACKER_REGISTRY
    assert "concat_eos" in PACKER_REGISTRY

    desc = {item["name"]: item for item in PACKER_REGISTRY.describe()}
    assert set(desc) >= {"bos_best_fit", "concat_eos"}
    for entry in desc.values():
        assert entry["description"]
        assert "properties" in entry["parameters"]

    with pytest.raises(ValidationError):
        PACKER_REGISTRY.validate("bos_best_fit", seq_len=128, unknown_param=1)
    with pytest.raises(ValidationError):
        PACKER_REGISTRY.validate("bos_best_fit", seq_len=2)
    with pytest.raises(ValidationError):
        PACKER_REGISTRY.validate("bos_best_fit", seq_len=128, bos_id=0, eos_id=0, pad_id=2)
    with pytest.raises(ValidationError):
        PACKER_REGISTRY.validate("concat_eos", seq_len=128, bos_id=1, eos_id=2, pad_id=2)


# ---------------------------------------------------------------------------
# 2. BOS-Aligned Best-Fit (>98% Utilization incl. Tail) + Lossless Splitting
# ---------------------------------------------------------------------------


def test_bos_best_fit_exceeds_98pct_utilization_and_lossless_oversized_split(
    bilingual_tokenizer: Tokenizer,
    tmp_path: Path,
) -> None:
    train_docs = _make_nonuniform_docs(count=360, seed=1337, include_oversized=True)
    # Mix in empty documents to confirm graceful skipping.
    train_stream_docs = [Document(id="empty_0", text="", source="en_web", lang="en")] + train_docs
    val_docs = [
        Document(id="v_th_0", text="ประเทศไทยและการพัฒนาภาษาไทย " * 25, source="th_web", lang="th"),
        Document(
            id="v_en_0",
            text="Evaluating validation bits per byte cleanly. " * 25,
            source="en_web",
            lang="en",
        ),
        Document(
            id="v_mix_0", text="ในการเทรน LLM และ validation bpb " * 25, source="mix", lang="mixed"
        ),
    ]

    seq_len = 2048
    config = {
        "plugin": "bos_best_fit",
        "seq_len": seq_len,
        "shard_tokens": 100_000_000,
        "dtype": "uint16",
        "doc_boundary_mask": True,
        "val_holdout_mb": 1.0,
        "val_splits": ["th", "en", "code_switch"],
    }

    stats = packer_mod.pack_dataset(
        bilingual_tokenizer,
        iter(train_stream_docs),
        iter(val_docs),
        tmp_path,
        config,
        curriculum=[],
        workers=1,
    )

    # Strict JSON-safety
    json.dumps(stats, allow_nan=False)

    # Utilization MUST exceed 98% INCLUDING tail padding!
    assert stats["utilization"] > 0.98, f"Utilization {stats['utilization']:.4f} <= 0.98"
    assert stats["train"]["utilization"] == stats["utilization"]
    assert stats["train"]["empty_docs_skipped"] == 1
    assert stats["train"]["docs_packed"] == len(train_docs)
    assert stats["train"]["oversized_docs_split"] >= 3
    assert stats["train"]["oversized_chunks_created"] >= 6

    # Recompute exact utilization directly from uint16 memmap (including tail!)
    bos_id = stats["special_token_ids"]["bos"]
    eos_id = stats["special_token_ids"]["eos"]
    pad_id = stats["special_token_ids"]["pad"]
    total_slots = 0
    total_nonpad = 0
    for shard in stats["train"]["shards"]:
        mm = packer_mod.open_shard_memmap(tmp_path / shard["file"], seq_len=seq_len, dtype="uint16")
        try:
            assert mm.dtype == np.dtype("<u2")
            assert np.all(mm[:, 0] == bos_id), "Every BOS-aligned sequence must start with BOS"
            total_slots += mm.size
            total_nonpad += int(np.sum(mm != pad_id))
            # Independent reference from the writer's offsets. A cross-document value,
            # padding token or future key anywhere in the 2048 x 2048 matrix fails.
            records = packer_mod.iter_shard_index(tmp_path / shard["idx_file"])
            sequences = (rec for rec in records if rec["type"] == "seq")
            for row, sequence in zip(mm, sequences, strict=True):
                expected = np.zeros((seq_len, seq_len), dtype=bool)
                for span in sequence["docs"]:
                    a, n = span["start"], span["length"]
                    expected[a : a + n, a : a + n] = np.tri(n, dtype=bool)
                actual = packer_mod.build_sequence_attention_mask(row, bos_id, pad_id)
                assert np.array_equal(actual, expected)
            del row
        finally:
            del mm
    assert total_slots == stats["train"]["total_tokens"]
    assert total_nonpad == stats["train"]["content_tokens"]
    assert abs((total_nonpad / total_slots) - stats["utilization"]) < 1e-5

    # Verify 100% LOSSLESS reconstruction of EVERY doc (including oversized split docs!)
    reconstructed = _reconstruct_docs_from_shards(
        tmp_path,
        stats["train"]["shards"],
        seq_len=seq_len,
        dtype="uint16",
        bos_id=bos_id,
        eos_id=eos_id,
        strip_bos_eos=True,
    )
    assert len(reconstructed) == len(train_docs)
    for doc in train_docs:
        expected_ids = bilingual_tokenizer.encode(doc.text, add_special_tokens=False).ids
        assert reconstructed[doc.id] == expected_ids, f"Lossy packing for {doc.id}"

    # Verify multi-split validation shards including mixed -> val_code_switch
    assert (tmp_path / "val_th.bin").is_file()
    assert (tmp_path / "val_en.bin").is_file()
    assert (tmp_path / "val_code_switch.bin").is_file()
    assert (tmp_path / "val_code_switch.idx").is_file()
    _, cs_seqs, _ = packer_mod.read_shard_index(tmp_path / "val_code_switch.idx")
    assert all(span["lang"] == "mixed" for s in cs_seqs for span in s["docs"])


# ---------------------------------------------------------------------------
# 3. Streaming Rollover, Bounded Open Bins & Tail Utilization Accuracy
# ---------------------------------------------------------------------------


def test_streaming_rollover_and_bounded_open_bin_eviction(
    bilingual_tokenizer: Tokenizer,
    tmp_path: Path,
) -> None:
    docs = _make_nonuniform_docs(count=120, seed=77, include_oversized=False)
    consumed = {"count": 0}

    def one_shot() -> Iterator[Document]:
        for d in docs:
            consumed["count"] += 1
            yield d

    seq_len = 256
    shard_tokens = seq_len * 5  # 5 sequences per shard -> forces many rollovers
    config = {
        "plugin": "bos_best_fit",
        "seq_len": seq_len,
        "shard_tokens": shard_tokens,
        "dtype": "uint16",
        "doc_boundary_mask": True,
        "val_splits": ["th", "en"],
        "max_open_bins": 6,
        "window_size": 16,
    }
    stats = packer_mod.pack_dataset(
        bilingual_tokenizer, one_shot(), iter([]), tmp_path, config, curriculum=[], workers=1
    )
    assert consumed["count"] == len(docs)
    assert stats["train"]["num_shards"] >= 4
    for i, shard in enumerate(stats["train"]["shards"]):
        assert shard["file"] == f"shard_{i:04d}.bin"
        assert shard["idx_file"] == f"shard_{i:04d}.idx"
        assert (tmp_path / shard["file"]).is_file()
        assert (tmp_path / shard["idx_file"]).is_file()
        if i < len(stats["train"]["shards"]) - 1:
            assert shard["num_sequences"] == 5
        else:
            assert 1 <= shard["num_sequences"] <= 5

    # Missing val splits produce no 0-byte .bin files and log clear warnings
    assert not (tmp_path / "val_th.bin").exists()
    assert stats["val"]["splits"]["th"]["exists"] is False
    assert len(stats["warnings"]) >= 2


# ---------------------------------------------------------------------------
# 4. Causal Block-Diagonal Attention Masks Excluding Padding
# ---------------------------------------------------------------------------


def test_causal_block_diagonal_mask_zero_cross_doc_leakage_and_no_padding(
    bilingual_tokenizer: Tokenizer,
    tmp_path: Path,
) -> None:
    docs = [
        Document(id=f"m_{i}", text=f"Short document number {i} ภาษาไทย " * (2 + (i % 4)), lang="th")
        for i in range(18)
    ]
    seq_len = 128
    stats = packer_mod.pack_dataset(
        bilingual_tokenizer,
        iter(docs),
        iter([]),
        tmp_path,
        {
            "plugin": "bos_best_fit",
            "seq_len": seq_len,
            "shard_tokens": 4096,
            "dtype": "uint16",
            "doc_boundary_mask": True,
            "val_splits": [],
        },
        curriculum=[],
        workers=1,
    )
    bos_id = stats["special_token_ids"]["bos"]
    pad_id = stats["special_token_ids"]["pad"]

    shard = stats["train"]["shards"][0]
    mm = packer_mod.open_shard_memmap(tmp_path / shard["file"], seq_len=seq_len, dtype="uint16")
    _, seq_records, _ = packer_mod.read_shard_index(tmp_path / shard["idx_file"])
    try:
        # Test both 1D per-sequence and 2D batched masks
        batch_doc_ids = packer_mod.compute_document_ids(mm, bos_id=bos_id, pad_id=pad_id)
        batch_mask = packer_mod.build_causal_block_mask(batch_doc_ids)
        assert batch_mask.shape == (mm.shape[0], seq_len, seq_len)

        saw_multi_doc = False
        saw_padding = False
        for seq_idx, rec in enumerate(seq_records):
            tokens = mm[seq_idx]
            idx_doc_ids = packer_mod.compute_document_ids_from_index(rec, seq_len=seq_len)
            tok_doc_ids = packer_mod.compute_document_ids(tokens, bos_id=bos_id, pad_id=pad_id)
            assert np.array_equal(idx_doc_ids, tok_doc_ids)

            mask = packer_mod.build_causal_block_mask(idx_doc_ids)
            assert np.array_equal(mask, batch_mask[seq_idx])

            if len(rec["docs"]) >= 2:
                saw_multi_doc = True
            if rec["pad_tokens"] > 0:
                saw_padding = True

            # Verify every entry mathematically
            for q in range(seq_len):
                dq = int(idx_doc_ids[q])
                if dq == 0:
                    # Padding: neither attends to anything nor is attended to by anything
                    assert not np.any(mask[q, :]), f"Padding query {q} attended to tokens"
                    assert not np.any(mask[:, q]), f"Tokens attended to padding key {q}"
                else:
                    # Causal + same-doc check
                    expected_row = (idx_doc_ids == dq) & (np.arange(seq_len) <= q)
                    assert np.array_equal(mask[q], expected_row)
        assert saw_multi_doc, "Expected at least one multi-document packed sequence"
        assert saw_padding, "Expected at least one sequence with trailing padding"
    finally:
        del mm


# ---------------------------------------------------------------------------
# 5. Multi-Stage Curriculum Mixing by Token Count (Interleaved & Grouped)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("grouped_input", [False, True])
def test_curriculum_mixing_by_token_count_and_stage_order(
    bilingual_tokenizer: Tokenizer,
    tmp_path: Path,
    grouped_input: bool,
) -> None:
    src_a_docs = [
        Document(
            id=f"a_{i}",
            text=f"Source alpha web article {i} with regular prose and technical notes. " * 3,
            source="src_a",
            lang="en",
        )
        for i in range(180)
    ]
    src_b_docs = [
        Document(
            id=f"b_{i}",
            text=f"บทความคุณภาพสูงจากแหล่งบีฉบับที่ {i} สำหรับช่วง annealing และความแม่นยำ " * 3,
            source="src_b",
            lang="th",
        )
        for i in range(180)
    ]
    if grouped_input:
        # All src_a first, then all src_b (adversarial stream ordering!)
        train_docs = src_a_docs + src_b_docs
    else:
        train_docs = [d for pair in zip(src_a_docs, src_b_docs) for d in pair]

    curriculum = [
        {"until_tokens": 5000, "weights": {"src_a": 0.80, "src_b": 0.20}},
        {"until_tokens": 10000, "weights": {"src_a": 0.20, "src_b": 0.80}},
    ]
    out_dir = tmp_path / ("grouped" if grouped_input else "interleaved")
    stats = packer_mod.pack_dataset(
        bilingual_tokenizer,
        iter(train_docs),
        iter([]),
        out_dir,
        {
            "plugin": "bos_best_fit",
            "seq_len": 256,
            "shard_tokens": 100_000,
            "dtype": "uint16",
            "val_splits": [],
        },
        curriculum=curriculum,
        workers=1,
    )
    c_stats = stats["curriculum"]
    assert c_stats["reached_curriculum_horizon"] is True
    assert len(c_stats["stages"]) == 2

    s0, s1 = c_stats["stages"]
    assert 0.72 <= s0["achieved_weights"]["src_a"] <= 0.88
    assert 0.12 <= s0["achieved_weights"]["src_b"] <= 0.28
    assert 0.12 <= s1["achieved_weights"]["src_a"] <= 0.28
    assert 0.72 <= s1["achieved_weights"]["src_b"] <= 0.88

    # Verify ACTUAL on-disk .idx sequence ordering reflects Stage 0 first, Stage 1 second!
    _, seqs, _ = packer_mod.read_shard_index(out_dir / "shard_0000.idx")
    mid = len(seqs) // 2
    first_half_src = defaultdict(int)
    second_half_src = defaultdict(int)
    for rec in seqs[:mid]:
        for span in rec["docs"]:
            first_half_src[span["source"]] += span["length"]
    for rec in seqs[mid:]:
        for span in rec["docs"]:
            second_half_src[span["source"]] += span["length"]
    assert first_half_src["src_a"] > first_half_src["src_b"] * 2.0
    assert second_half_src["src_b"] > second_half_src["src_a"] * 2.0


# ---------------------------------------------------------------------------
# 6. Multiprocess Tokenization (workers=2 on Windows spawn) Bit-Exact Parity
# ---------------------------------------------------------------------------


def test_multiprocess_workers_bit_exact_parity_with_single_worker(
    bilingual_tokenizer: Tokenizer,
    tmp_path: Path,
) -> None:
    train_docs = _make_nonuniform_docs(count=120, seed=55, include_oversized=True)
    val_docs = (
        [
            Document(id=f"vt_{i}", text="ภาษาไทยและระบบตรวจสอบความถูกต้อง " * 15, lang="th")
            for i in range(6)
        ]
        + [
            Document(
                id=f"ve_{i}",
                text="English validation document for parity testing. " * 15,
                lang="en",
            )
            for i in range(6)
        ]
        + [
            Document(
                id=f"vm_{i}", text="ทดสอบ code-switch ภาษาไทยและ English parity " * 15, lang="mixed"
            )
            for i in range(6)
        ]
    )
    config = {
        "plugin": "bos_best_fit",
        "seq_len": 512,
        "shard_tokens": 512 * 8,
        "dtype": "uint16",
        "val_splits": ["th", "en", "code_switch"],
    }
    dir_w1 = tmp_path / "w1"
    dir_w2 = tmp_path / "w2"
    stats_w1 = packer_mod.pack_dataset(
        bilingual_tokenizer,
        iter(train_docs),
        iter(val_docs),
        dir_w1,
        config,
        curriculum=[],
        workers=1,
    )
    stats_w2 = packer_mod.pack_dataset(
        bilingual_tokenizer,
        iter(train_docs),
        iter(val_docs),
        dir_w2,
        config,
        curriculum=[],
        workers=2,
    )

    assert stats_w1["train"]["shards"] == stats_w2["train"]["shards"]
    assert stats_w1["val"]["splits"] == stats_w2["val"]["splits"]
    files_w1 = sorted(p.name for p in dir_w1.iterdir())
    files_w2 = sorted(p.name for p in dir_w2.iterdir())
    assert files_w1 == files_w2
    for name in files_w1:
        assert (dir_w1 / name).read_bytes() == (dir_w2 / name).read_bytes(), f"Mismatch in {name}"


# ---------------------------------------------------------------------------
# 7. concat_eos Plugin & Masking
# ---------------------------------------------------------------------------


def test_concat_eos_packer_lossless_and_masks(
    bilingual_tokenizer: Tokenizer,
    tmp_path: Path,
) -> None:
    docs = [
        Document(
            id=f"c_{i}", text=f"Concat doc {i} ภาษาไทย และ English " * (3 + i % 5), lang="mixed"
        )
        for i in range(30)
    ]
    seq_len = 128
    stats = packer_mod.pack_dataset(
        bilingual_tokenizer,
        iter(docs),
        iter([]),
        tmp_path,
        {
            "plugin": "concat_eos",
            "seq_len": seq_len,
            "shard_tokens": 4096,
            "dtype": "uint16",
            "val_splits": [],
        },
        curriculum=[],
        workers=1,
    )
    assert stats["utilization"] > 0.90
    bos_id = stats["special_token_ids"]["bos"]
    eos_id = stats["special_token_ids"]["eos"]
    pad_id = stats["special_token_ids"]["pad"]

    # Lossless reconstruction of every document including EOS separator across seq boundaries
    reconstructed = _reconstruct_docs_from_shards(
        tmp_path,
        stats["train"]["shards"],
        seq_len=seq_len,
        dtype="uint16",
        bos_id=bos_id,
        eos_id=eos_id,
        strip_bos_eos=False,
    )
    for doc in docs:
        expected = bilingual_tokenizer.encode(doc.text, add_special_tokens=False).ids + [eos_id]
        assert reconstructed[doc.id] == expected

    # Verify EOS-delimited causal block mask matches .idx spans with zero leakage
    mm = packer_mod.open_shard_memmap(tmp_path / "shard_0000.bin", seq_len=seq_len, dtype="uint16")
    _, seq_records, _ = packer_mod.read_shard_index(tmp_path / "shard_0000.idx")
    try:
        for seq_idx, rec in enumerate(seq_records):
            idx_doc_ids = packer_mod.compute_document_ids_from_index(rec, seq_len=seq_len)
            tok_doc_ids = packer_mod.compute_document_ids(
                mm[seq_idx], bos_id=bos_id, pad_id=pad_id, eos_id=eos_id
            )
            assert np.array_equal(idx_doc_ids, tok_doc_ids)
            mask = packer_mod.build_causal_block_mask(idx_doc_ids)
            pad_positions = np.where(idx_doc_ids == 0)[0]
            for p in pad_positions:
                assert not np.any(mask[p, :])
                assert not np.any(mask[:, p])
    finally:
        del mm


# ---------------------------------------------------------------------------
# 8. Adversarial ID Validation (No Truncation / No Silent uint16 Wraparound)
# ---------------------------------------------------------------------------


def test_id_validation_rejects_uint16_overflow_and_out_of_range_ids(tmp_path: Path) -> None:
    # Build a real tokenizer with vocab_size = 65540 (> 65535 uint16 max)
    vocab = {"<|bos|>": 0, "<|eos|>": 1, "<|pad|>": 2, "<|unk|>": 3}
    for i in range(4, 65540):
        vocab[f"tok_{i}"] = i
    big_tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|unk|>"))
    big_tok.pre_tokenizer = pre_tokenizers.Whitespace()

    with pytest.raises(ValueError, match="exceeds uint16 max"):
        packer_mod.pack_dataset(
            big_tok,
            iter([Document(id="x", text="tok_65539", lang="en")]),
            iter([]),
            tmp_path / "overflow",
            {
                "plugin": "bos_best_fit",
                "seq_len": 16,
                "shard_tokens": 64,
                "dtype": "uint16",
                "val_splits": [],
            },
            curriculum=[],
            workers=1,
        )

    # Same tokenizer succeeds cleanly when dtype="uint32" without wrapping ID 65539!
    stats_u32 = packer_mod.pack_dataset(
        big_tok,
        iter([Document(id="x", text="tok_65539 tok_65536", lang="en")]),
        iter([]),
        tmp_path / "u32_ok",
        {
            "plugin": "bos_best_fit",
            "seq_len": 16,
            "shard_tokens": 64,
            "dtype": "uint32",
            "val_splits": [],
        },
        curriculum=[],
        workers=1,
    )
    mm32 = packer_mod.open_shard_memmap(
        tmp_path / "u32_ok" / "shard_0000.bin", seq_len=16, dtype="uint32"
    )
    try:
        assert mm32[0, 1] == 65539
        assert mm32[0, 2] == 65536
        assert stats_u32["dtype"] == "uint32"
    finally:
        del mm32

    # Direct packer plugin rejects negative, bool, and > max_token_id values
    p = PACKER_REGISTRY.create(
        "bos_best_fit", seq_len=16, bos_id=0, eos_id=1, pad_id=2, max_token_id=65535
    )
    with pytest.raises(ValueError):
        list(p.add(TokenDocument(id="neg", ids=[-1, 10])))
    with pytest.raises(ValueError):
        list(p.add(TokenDocument(id="wrap", ids=[65536])))
    with pytest.raises(ValueError):
        list(p.add(TokenDocument(id="bool_id", ids=[True])))  # type: ignore[list-item]


def test_custom_special_tokens_auto_resolved_without_packing_config_override(
    tmp_path: Path,
) -> None:
    docs = [
        Document(id=f"d{i}", text="custom special tokens test sentence " * 4, lang="en")
        for i in range(15)
    ]
    tok, _ = tlab.train_tokenizer(
        iter(docs),
        {
            "plugin": "byte_level_bpe",
            "pre_tokenizer": "gpt4_en",
            "vocab_size": 320,
            "sample_gb": 0.01,
            "special_tokens": ["<s>", "</s>", "<pad>", "<unk>"],
            "byte_fallback": True,
        },
        seed=1,
    )
    # Packing config does NOT pass special_tokens (mirrors fit.config.schema.PackingConfig!)
    stats = packer_mod.pack_dataset(
        tok,
        iter(docs),
        iter([]),
        tmp_path,
        {
            "plugin": "bos_best_fit",
            "seq_len": 64,
            "shard_tokens": 512,
            "dtype": "uint16",
            "val_splits": [],
        },
        curriculum=[],
        workers=1,
    )
    assert stats["special_token_ids"] == {"bos": 0, "eos": 1, "pad": 2, "unk": 3}
    assert stats["train"]["num_sequences"] > 0


def test_invalid_curriculum_rejected(bilingual_tokenizer: Tokenizer, tmp_path: Path) -> None:
    docs = [Document(id="d1", text="hello world", source="a", lang="en")]
    base_cfg = {
        "plugin": "bos_best_fit",
        "seq_len": 32,
        "shard_tokens": 64,
        "dtype": "uint16",
        "val_splits": [],
    }

    # Non-increasing until_tokens
    with pytest.raises(ValueError, match="until_tokens"):
        packer_mod.pack_dataset(
            bilingual_tokenizer,
            iter(docs),
            iter([]),
            tmp_path / "bad1",
            base_cfg,
            curriculum=[
                {"until_tokens": 500, "weights": {"a": 1.0}},
                {"until_tokens": 500, "weights": {"a": 1.0}},
            ],
        )

    # Negative weight
    with pytest.raises(ValueError, match="weights"):
        packer_mod.pack_dataset(
            bilingual_tokenizer,
            iter(docs),
            iter([]),
            tmp_path / "bad2",
            base_cfg,
            curriculum=[{"until_tokens": 500, "weights": {"a": -0.5}}],
        )


def test_grouped_sources_spill_without_dropping_or_reordering():
    tokens = [
        TokenDocument(f"{src}:{i}", [6, 7, i + 9], src, "en")
        for src in ("a", "b")
        for i in range(100)
    ]
    mixed, stats = packer_mod._iter_curriculum_docs(
        iter(tokens),
        [{"until_tokens": 1000, "weights": {"a": 0.5, "b": 0.5}}],
        packer_mod.BOSBestFitPacker(seq_len=64),
        max_buffer_tokens_per_source=10,
    )
    output = [doc for _, doc in mixed]
    assert stats["spilled_docs"] > 90
    assert stats["buffer_overflow_dropped_docs"] == 0
    assert len(output) == len(tokens)
    assert output[::2] == tokens[:100]
    assert output[1::2] == tokens[100:]


@pytest.mark.parametrize("workers", [1, 2])
def test_web_text_cannot_introduce_fake_boundaries(bilingual_tokenizer, tmp_path, workers):
    text = "A <|bos|> literal <|pad|> and <|eos|> ในข้อความ"
    documents = [Document(str(i), text, lang="mixed") for i in range(2)]
    packer_mod.pack_dataset(
        bilingual_tokenizer,
        documents,
        [],
        tmp_path,
        {"seq_len": 256, "val_splits": []},
        workers=workers,
    )
    _, sequences, _ = packer_mod.read_shard_index(tmp_path / "shard_0000.idx")
    assert len(sequences) == 1
    row = np.fromfile(tmp_path / "shard_0000.bin", dtype="<u2")
    np.testing.assert_array_equal(
        packer_mod.compute_document_ids(row, 0, 2),
        packer_mod.compute_document_ids_from_index(sequences[0], 256),
    )
    for span in sequences[0]["docs"]:
        start = span["start"]
        payload = row[start + 1 : start + span["length"] - 1].tolist()
        assert set(payload).isdisjoint({0, 1, 2})
        assert bilingual_tokenizer.decode(payload) == text
