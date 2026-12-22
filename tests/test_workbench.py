"""Black-box Phase 1 checks through the same CLI and files a researcher uses."""

import hashlib
import json
import os
import random
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import regex
import yaml
from tokenizers import Tokenizer

from fit.core.registry import catalog
from fit.data.holdout import read_documents
from fit.data.parquet_stream import inspect_sources, iter_documents
from fit.data.pipeline import resolve_sources


def command(*args, ok=True):
    proc = subprocess.run(
        [sys.executable, "-m", "fit.cli", *map(str, args)],
        check=False,
        capture_output=True,
        encoding="utf-8",
        timeout=120,
        env=dict(os.environ, PYTHONUTF8="1", TOKENIZERS_PARALLELISM="false"),
    )
    assert (proc.returncode == 0) == ok, (proc.stdout, proc.stderr)
    return proc.stdout if ok else proc.stderr


def sample_docs(language: str, count: int):
    rng = random.Random(142)
    words = [
        "geology",
        "coastal",
        "currents",
        "ecology",
        "archaeology",
        "astronomy",
        "botany",
        "sampling",
        "maps",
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
        "navigation",
        "rivers",
        "mountains",
        "orchards",
        "elevation",
        "communities",
        "pottery",
        "lakes",
        "glaciers",
        "bridges",
        "settlements",
        "writing",
        "agriculture",
        "research",
        "equipment",
        "specimens",
        "signals",
        "soil",
        "seasons",
        "pressure",
        "tides",
        "sunlight",
        "turtles",
        "waterways",
        "observation",
        "transport",
    ]
    phrases = [
        "ภูมิประเทศ",
        "ประวัติศาสตร์",
        "ชุมชน",
        "การเกษตร",
        "แม่น้ำ",
        "ทะเลสาบ",
        "สายน้ำ",
        "ภูเขา",
        "วิถีชีวิต",
        "การศึกษา",
        "วัฒนธรรม",
        "การเดินเรือ",
        "งานวิจัย",
        "พื้นที่ป่า",
        "ดินเหนียว",
        "การประมง",
        "โรงเรียน",
        "สะพานไม้",
        "ระบบนิเวศ",
        "น้ำฝน",
        "ฤดูกาล",
        "สภาพอากาศ",
        "พื้นที่ราบ",
        "แหล่งแร่",
        "ภูมิปัญญา",
        "ที่อยู่อาศัย",
        "ภาษา",
        "การเปลี่ยนแปลง",
        "การค้าขาย",
        "โบราณสถาน",
        "ทุ่งหญ้า",
    ]
    for _ in range(count):
        rng.shuffle(words)
        rng.shuffle(phrases)
        english = (
            f"The local researchers studied {words[0]} and {words[1]} at several sites. "
            f"In the field they gathered evidence on {words[2]}, {words[3]} and {words[4]}. "
            f"A survey of {words[5]} and {words[6]} led to questions about {words[7]}. "
            f"Later that year, {words[8]} became a focus for the team working on {words[9]}. "
            f"Students examined {words[10]} alongside {words[11]} before preparing reports "
            f"on {words[12]}, {words[13]} and {words[14]} for their community."
        )
        thai = "นักวิจัยศึกษาความสัมพันธ์ของ" + "และ".join(phrases[:12]) + "ใน" + "ที่".join(phrases[12:])
        yield {"en": english, "th": thai, "mixed": thai + english[:230]}[language]


def test_glob_preserves_one_source_and_freezes_inventory(tmp_path):
    for directory in ("web", "news"):
        (tmp_path / directory).mkdir()
        pl.DataFrame({"text": [directory]}).write_parquet(tmp_path / directory / "part.parquet")
    sources = resolve_sources([{"name": "shared", "parquet_glob": "**/*.parquet"}], tmp_path)
    inspection = inspect_sources(sources)
    assert inspection["source_count"] == 1
    assert inspection["total_files"] == 2
    inventory = {"shared": [Path(f["path"]) for f in inspection["sources"][0]["files"]]}
    pl.DataFrame({"text": ["after snapshot"]}).write_parquet(tmp_path / "new.parquet")
    docs = list(iter_documents(sources, inventory=inventory))
    assert {d.text for d in docs} == {"web", "news"}
    assert {d.source for d in docs} == {"shared"}
    assert len({d.id for d in docs}) == 2


def test_cli_bilingual_multifile_holdout_and_repeat(tmp_path):
    root = tmp_path / "bilingual"
    for language in ("en", "th", "mixed"):
        pl.DataFrame({"text": list(sample_docs(language, 10))}).write_parquet(
            tmp_path / f"{language}.parquet"
        )
    command("init", "--lang", "th_en", "-p", root, "--set", "experiment.device=cpu")
    args = ("prepare", "-p", root, "--parquet", tmp_path / "*.parquet", "--until", "clean")
    result = json.loads(command(*args))
    assert set(result) == {"raw", "clean"}
    assert result["raw"]["stats"]["files"] == 3
    stats = result["clean"]["stats"]
    assert stats["counts"] == {"train": 27, "val": 3}
    assert set(stats["splits"]) == {"th", "en", "code_switch"}
    assert result == json.loads(command(*args))


def test_plugin_inventory_has_schemas():
    plugins = catalog()
    assert len(plugins) == 12
    for group, names in {
        "cleaner": (
            "unicode_nfc thai_nfc thai_tone_normalize strip_zero_width tis620_mojibake "
            "thai_heuristics english_gopher_fineweb lid_router script_ratio length_bounds "
            "ngram_repetition minhash_lsh custom_regex_filter"
        ),
        "tokenizer": "byte_level_bpe unigram_lm",
        "pretokenizer": "gpt4_en thai_native bilingual_script_isolated",
        "packer": "bos_best_fit concat_eos",
    }.items():
        assert set(names.split()) <= {item["name"] for item in plugins[group]}
        assert all(
            item["description"] and item["parameters"]["type"] == "object"
            for item in plugins[group]
        )


def test_cli_composition_preserves_utf8_and_rejects_misaligned_vocab():
    resolved = yaml.safe_load(
        command(
            "cli",
            "compose",
            "--model",
            "800m_dense",
            "--lang",
            "th_en",
            "--set",
            "model.qk_norm=false",
        )
    )
    assert resolved["model"]["d_model"] == 1536
    assert resolved["model"]["qk_norm"] is False
    assert resolved["data"]["tokenizer"]["vocab_size"] == 49152
    cleaners = {rule["name"]: rule for rule in resolved["data"]["cleaners"]}
    assert cleaners["minhash_lsh"]["seed"] == 1
    assert cleaners["lid_router"]["routes"]["th"][1]["unit"] == "char"
    assert cleaners["lid_router"]["routes"]["en"][1]["unit"] == "word"
    assert "ประเทศไทย" in resolved["telemetry_and_watchdog"]["probe_prompts"][0]["text"]
    assert "vocab" in command("compose", "--set", "data.tokenizer.vocab_size=32769", ok=False)


@pytest.mark.parametrize("lang", ["en", "th", "th_en"])
def test_parquet_to_verified_shards(tmp_path, lang):
    root = tmp_path / "project"
    parquet = tmp_path / f"{lang}.parquet"
    languages = ["en", "th", "mixed"] if lang == "th_en" else [lang]
    corpus = [doc for language in languages for doc in sample_docs(language, 10)]
    pl.DataFrame({"text": corpus}).write_parquet(parquet, row_group_size=3)
    command(
        "init",
        "-p",
        root,
        "--lang",
        lang,
        "--set",
        "experiment.device=cpu",
        "--set",
        "data.tokenizer.vocab_size=512",
    )
    assert "already exists" in command("init", "-p", root, ok=False)
    assert json.loads(command("inspect", "-p", root, "--parquet", parquet))
    args = ("prepare", "-p", root, "--parquet", parquet)
    first = json.loads(command(*args))
    assert set(first) == {"raw", "clean", "tokenizer", "pack"}
    clean = Path(first["clean"]["path"])
    train = list(read_documents(clean / "train.jsonl"))
    val = list(read_documents(clean / "val.jsonl"))
    assert {d.lang for d in val} == set(languages) == {d.lang for d in train}
    assert {d.text for d in val}.isdisjoint(d.text for d in train)
    assert {d.id for d in val}.isdisjoint(d.id for d in train)
    tok_dir = Path(first["tokenizer"]["path"])
    assert json.loads((tok_dir / "tax.json").read_bytes())
    tokenizer = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    if lang == "th_en":
        pairs = tmp_path / "parallel.jsonl"
        pairs.write_text('{"th":"ท้องฟ้าเป็นสีฟ้า","en":"The sky is blue."}\n', encoding="utf-8")
        report = json.loads(command("audit", tok_dir / "tokenizer.json", pairs))
        assert report["pairs"] == 1
        assert report["languages"]["th"]["tokens_per_sentence"] == len(
            tokenizer.encode("ท้องฟ้าเป็นสีฟ้า").ids
        )
        # Check the entire *trained* vocabulary, including tokens absent from test phrases.
        for token_id in tokenizer.get_vocab().values():
            piece = tokenizer.decode([token_id])
            assert not (regex.search(r"\p{Thai}", piece) and regex.search(r"\p{Latin}", piece))
    pack = Path(first["pack"]["path"])
    shards = sorted(pack.glob("shard_*.bin"))
    assert shards
    for shard in shards:
        assert shard.with_suffix(".idx").stat().st_size
        ids = np.fromfile(shard, dtype="<u2").reshape(-1, 2048)
        assert np.all(ids[:, 0] == tokenizer.token_to_id("<|bos|>"))
        assert ids.max() < tokenizer.get_vocab_size()
    for language in languages:
        split = "code_switch" if language == "mixed" else language
        assert (pack / f"val_{split}.bin").stat().st_size > 0
    for stage in first.values():
        folder = Path(stage["path"])
        manifest = (folder / "manifest.json").read_bytes()
        assert hashlib.sha256(manifest).hexdigest() == stage["id"]
        spec = json.loads(manifest)
        assert spec["language_preset"] == lang
        assert {"config.resolved.yaml", "env_versions.json", "git_diff.patch"} <= spec[
            "outputs"
        ].keys()
        for name, digest in spec["outputs"].items():
            assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
    if lang == "th_en":
        repeat = json.loads(command(*args))
        assert {k: x["id"] for k, x in repeat.items()} == {k: x["id"] for k, x in first.items()}
    with closing(sqlite3.connect(root / "fit.db")) as db:
        assert db.execute("SELECT count(*) FROM projects").fetchone() == (1,)
        assert db.execute("SELECT count(*) FROM artifacts").fetchone() == (4 + len(languages),)
    assert json.loads(command("verify", "-p", root))["artifacts_verified"] == 4 + len(languages)
    with shards[0].open("ab") as stream:
        stream.write(b"\x00")
    assert "changed" in command("verify", "-p", root, ok=False)
