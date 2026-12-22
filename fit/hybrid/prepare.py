"""Offline Parquet -> deterministic rolling uint16 shards, with a private resumable index."""

import argparse
import hashlib
import json
import re
import sqlite3
import unicodedata
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
import polars as pl
from tokenizers import Tokenizer

from fit.core.lineage import sha256

WORDS = [
    "สวัสดี",
    "คุณ",
    "ผม",
    "ค่ะ",
    "ขอบคุณ",
    "ไม่",
    "ใช่",
    "เรียน",
    "ภาษาไทย",
    "ประเทศไทย",
    "การศึกษา",
    "กรุงเทพมหานคร",
    "อย่างไร",
    "วิทยาศาสตร์",
    "สังคม",
    "สิ่งแวดล้อม",
    "ความรู้",
    "ปัญญาประดิษฐ์",
    "เพราะ",
    "คอมพิวเตอร์",
    "ข้อมูล",
    "ตัวอย่าง",
    "ผู้ใช้งาน",
    "ประวัติศาสตร์",
    "คุณภาพ",
    "ประชาชน",
    "อธิบาย",
    "พลังงาน",
    "โรงเรียน",
    "โรงพยาบาล",
    "สถานการณ์",
    "การเดินทาง",
    "ความรับผิดชอบ",
    "การเปลี่ยนแปลง",
    "เศรษฐกิจ",
    "ประเทศ",
    "พระอาทิตย์",
    "น้ำ",
    "ต้นไม้",
    "ประชาธิปไตย",
    "มหาวิทยาลัย",
    "ภาพยนตร์",
    "รถไฟ",
    "สุขภาพ",
    "กระบวนการ",
    "ประสบการณ์",
    "ประโยชน์",
    "ปัจจุบัน",
    "รับประทาน",
    "เทคโนโลยี",
]
CHAT = [
    "สวัสดีครับ วันนี้คุณเป็นอย่างไรบ้าง",
    "ช่วยอธิบายว่าทำไมท้องฟ้าจึงเป็นสีฟ้า",
    "แล้วถ้าฝนตกจะเกิดอะไรขึ้น",
    "ถ้ามีเงิน ๑๐๐ บาท ฉันควรซื้ออะไรดี",
    "ขอสรุปอีกครั้งเป็นภาษาง่าย ๆ ได้ไหม",
    "ระบบ AI นี้รองรับภาษาไทยหรือเปล่า",
]
SOURCE = {
    "fineweb2_thai": "text",
    "thai_wiki_v3": "text",
    "wangchanlion_curated": "text",
    "thaisum": "body",
    "prd_news": "Detail",
    "blognone_news": "txt",
    "thailaw_v1": "text",
    "thai_financial": "text",
}
THAI = re.compile("[ก-๙]")
BAD = re.compile(r"�|<\||(?:สล็อต|คาสิโน|หวยออนไลน์|เครดิตฟรี|แทงบอล|เว็บพนัน)|([^\s])\1{10}")
INVISIBLE = re.compile("[\u200b-\u200d\ufeff\u2060]")
GRAIN = 2048
BULK = 18_500_000_000
COOLDOWN = 1_500_000_000


def atomic(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), "utf8")
    tmp.replace(path)


def audit(tok):
    if tok.get_vocab_size() != 32768 or [
        tok.token_to_id(f"<|{s}|>") for s in ("bos", "eos", "pad", "unk")
    ] != list(range(4)):
        raise ValueError("Expected FIT 32768 Thai vocabulary with BOS/EOS/PAD/UNK IDs 0..3")
    counts = [len(tok.encode(w).ids) for w in WORDS]
    seq = [tok.encode(t).ids for t in CHAT]
    stats = {
        "words": len(counts),
        "tokens_per_word": sum(counts) / len(counts),
        "p95": float(np.percentile(counts, 95)),
        "word_counts": dict(zip(WORDS, counts, strict=True)),
        "chat_chars_per_token": sum(map(len, CHAT)) / sum(map(len, seq)),
        "partial_utf8_tokens": sum("�" in tok.decode([i]) for ids in seq for i in ids),
        "roundtrip": all(tok.decode(ids) == t for t, ids in zip(CHAT, seq, strict=True)),
    }
    stats["passed"] = (
        stats["tokens_per_word"] <= 2
        and stats["p95"] <= 4
        and stats["roundtrip"]
        and stats["chat_chars_per_token"] > 2
        and not stats["partial_utf8_tokens"]
    )
    return stats


def clean(text, confidence):
    if not text or len(text) > 60000 or len(text) < 200 or (confidence or 0) < 0.95:
        return None
    text = INVISIBLE.sub("", unicodedata.normalize("NFC", text)).strip()
    if len(text) < 200 or BAD.search(text):
        return None
    ratio = len(THAI.findall(text)) / len(text)
    if ratio < 0.62 or text.count("http") > 4 or text.count(" ") * 4 > len(text):
        return None
    lines = text.splitlines()
    if len(lines) > 5 and len(set(lines)) < 0.72 * len(lines):
        return None
    if len(text) > 1500 and len({text[i : i + 24] for i in range(0, len(text), 24)}) * 40 < len(
        text
    ):
        return None
    if len(set(text)) < 38:
        return None
    return text, ratio


def files(root):
    result = []
    for name, col in SOURCE.items():
        for p in sorted((root / name).rglob("*.parquet")):
            if any(
                re.match(r"^(test|valid|validation|eval|dev)(?:[-_.]|$)", s, re.IGNORECASE)
                for s in p.relative_to(root).parts
            ):
                continue
            if col in pl.read_parquet_schema(p):
                result.append((name, col, p))
    if not result:
        raise ValueError("No eligible Thai training files found")
    return result


def digest_of(text):
    return hashlib.sha256(
        "".join(unicodedata.normalize("NFKC", text).split()).casefold().encode()
    ).digest()


def records(sources, state):
    # Weighted round-robin keeps the initial sample mixed even with multi-GB source files.
    groups = {}
    for name, col, path in sources:
        groups.setdefault(name, []).append((path, col))

    def batches(name, group):
        f, offset = state.get(name, [0, 0])
        for i, (path, col) in enumerate(group):
            if i < f:
                continue
            scan = pl.scan_parquet(path, glob=False)
            score = (
                pl.col("language_score")
                if "language_score" in scan.collect_schema()
                else pl.lit(1.0)
            )
            for batch in (
                scan.select(pl.col(col).alias("body"), score.alias("score"))
                .slice(offset)
                .collect_batches(chunk_size=512)
            ):
                offset += batch.height
                state[name] = [i, offset]
                yield list(batch.iter_rows())
            offset = 0

    streams = {k: batches(k, g) for k, g in groups.items()}
    order = [
        k
        for k in groups
        for _ in range(48 if k == "fineweb2_thai" else 2 if k == "wangchanlion_curated" else 1)
    ]
    while streams:
        slot = state.get("_slot", 0)
        name = order[slot]
        state["_slot"] = (slot + 1) % len(order)
        if name not in streams:
            continue
        rows = next(streams[name], None)
        if rows is None:
            del streams[name]
            continue
        yield name, rows


def training_records(sources, fallback, state):
    if "_fallback" not in state:
        yield from records(sources, state)
    # Exhaust the preferred corpora first. A JSON byte offset is portable across restarts.
    index, offset = state.get("_fallback", [0, 0])
    for i, path in enumerate(fallback):
        if i < index:
            continue
        with path.open("rb") as reader:
            reader.seek(offset)
            while True:
                rows = []
                for _ in range(512):
                    line = reader.readline()
                    if not line:
                        break
                    if line.strip():
                        rows.append((json.loads(line)["text"], 1.0))
                state["_fallback"] = [i, reader.tell()]
                if rows:
                    yield "culturax_thai_clean", rows
                if not line:
                    break
        offset = 0


def prepare(
    root: Path,
    out: Path,
    tokenizer: Path,
    *,
    smoke=False,
    shard_tokens=67_108_864,
    limits=None,
    control_path: Path | None = None,
    progress_cb=None,
):
    out.mkdir(exist_ok=True, parents=True)
    tok = Tokenizer.from_file(str(tokenizer))
    report = audit(tok)
    print({k: v for k, v in report.items() if k != "word_counts"}, flush=True)
    if not report["passed"]:
        raise ValueError("Tokenizer did not pass Thai audit")
    sources = files(root)
    if limits is None:
        limits = (
            {"train": 50_331_648, "val": 131072, "cooldown": 262144}
            if smoke
            else {"train": BULK, "val": 4_194_304, "cooldown": COOLDOWN}
        )
    if smoke:
        shard_tokens = min(shard_tokens, 16_777_216)
    spec = {
        "version": 2,
        "tokenizer_sha256": sha256(tokenizer),
        "limits": limits,
        "shard_tokens": shard_tokens,
        "files": [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for _, _, p in sources],
    }
    signature = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    with closing(sqlite3.connect(out / "local-only.sqlite")) as db:
        db.execute("PRAGMA cache_size=-65536")
        db.execute("CREATE TABLE IF NOT EXISTS seen(k BLOB PRIMARY KEY) WITHOUT ROWID")
        db.execute("CREATE TABLE IF NOT EXISTS progress(k TEXT PRIMARY KEY,v BLOB)")
        saved = dict(db.execute("SELECT k,v FROM progress"))
        info = (
            json.loads(saved["info"])
            if saved
            else {
                "signature": signature,
                "cursor": {},
                "stats": {},
                "shards": {k: [] for k in limits},
            }
        )
        fallback = (
            [] if smoke else sorted((root / "culturax_thai_clean" / "data").glob("thai.*.json"))
        )
        reserve = [[str(p), p.stat().st_size, p.stat().st_mtime_ns] for p in fallback]
        if info.setdefault("reserve", reserve) != reserve:
            raise ValueError("Fallback sources changed. Use a fresh output directory.")
        if signature != info["signature"]:
            raise ValueError("Sources, tokenizer or limits changed. Use a fresh output directory.")
        if not saved and (out / "manifest.json").exists():
            raise ValueError("Existing dataset missing its local progress index")
        local_tok = out / "tokenizer.json"
        if not local_tok.exists():
            local_tok.write_bytes(tokenizer.read_bytes())
        if sha256(local_tok) != spec["tokenizer_sha256"]:
            raise ValueError("Tokenizer mismatch")
        atomic(out / "audit.json", report)
        shards = info["shards"]
        stats = Counter(info["stats"])
        buffers = {k: bytearray(saved.get(k, b"")) for k in limits}
        written = {k: sum(s["tokens"] for s in shards[k]) for k in limits}
        for group in shards.values():
            for part in group:
                if sha256(out / part["file"]) != part["sha256"]:
                    raise ValueError("Existing shard failed checksum")

        def commit():
            info["stats"] = dict(stats)
            db.executemany(
                "INSERT OR REPLACE INTO progress VALUES(?,?)",
                [("info", json.dumps(info)), *buffers.items()],
            )
            db.commit()
            atomic(out / "progress.json", {"tokens": written, "stats": dict(stats)})
            print(written, stats["accepted"], flush=True)

        def flush(split, final=False):
            remain = limits[split] - written[split]
            n = min(shard_tokens, remain) // GRAIN * GRAIN
            buf = buffers[split]
            if final:
                n = min(n, (len(buf) // 2 - 1) // GRAIN * GRAIN)
            if n <= 0 or len(buf) < 2 * (n + 1):
                return False
            name = f"{split}-{len(shards[split]):05d}.bin"
            path = out / name
            tmp = path.with_suffix(".partial")
            tmp.write_bytes(buf[: 2 * (n + 1)])
            tmp.replace(path)
            shards[split].append({"file": name, "tokens": n, "sha256": sha256(path)})
            written[split] += n
            del buf[: 2 * n]
            return True

        def full(k):
            return written[k] >= limits[k] // GRAIN * GRAIN

        from fit.hybrid.paths import poll_hybrid_cancel

        cancelled = False
        for name, rows in training_records(sources, fallback, info["cursor"]):
            if poll_hybrid_cancel(control_path, out):
                cancelled = True
                break
            if all(full(k) for k in limits):
                break
            texts = []
            splits = []
            for raw, confidence in rows:
                stats["scanned"] += 1
                result = clean(raw, confidence)
                if result is None:
                    continue
                text, ratio = result
                digest = digest_of(text)
                rank = int.from_bytes(digest[:4], "big") % 10000
                split = "train"
                if rank < 40:
                    split = "val"
                elif (
                    rank < 1500
                    and ratio > 0.77
                    and len(text) > 600
                    and confidence >= 0.99
                    and name != "fineweb2_thai"
                    or rank < 1450
                    and ratio > 0.78
                    and len(text) > 850
                    and confidence >= 0.99
                ):
                    split = "cooldown"
                if full(split):
                    continue
                if not db.execute("INSERT OR IGNORE INTO seen VALUES(?)", (digest,)).rowcount:
                    stats["duplicates"] += 1
                    continue
                texts.append(text)
                splits.append(split)
            for split, enc in zip(
                splits,
                tok.encode_batch(texts, add_special_tokens=False) if texts else [],
                strict=True,
            ):
                ids = enc.ids
                if not ids or min(ids) < 4 or max(ids) >= 32768 or len(ids) > 40000:
                    continue
                buffers[split].extend(np.asarray([0, *ids, 1], dtype="<u2").tobytes())
                stats["accepted"] += 1
                stats[split + "/" + name] += len(ids) + 2
            changed = False
            for k in limits:
                while flush(k):
                    changed = True
            if changed or stats["scanned"] % 262144 == 0:
                commit()
                if progress_cb:
                    progress_cb({"phase": "hybrid_pack", "phase_label": "Packing Hybrid Shards", "message": f"Accepted {stats['accepted']:,} docs", "indeterminate": False})
        if cancelled:
            commit()
            return {"complete": False, "cancelled": True, "tokens": written, "shards": shards}
        for k in limits:
            flush(k, True)
        commit()
        manifest = {
            "format": "fit.thai.v1",
            "dtype": "<u2",
            "seq_len": GRAIN,
            "tokenizer_sha256": spec["tokenizer_sha256"],
            "shards": shards,
            "tokens": written,
            "limits": limits,
            "complete": all(full(k) for k in limits),
        }
        atomic(out / "manifest.json", manifest)
        return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    from fit.hybrid.activity import track

    with track(args.out, "pilot" if args.smoke else "pack", "cpu"):
        if not prepare(**vars(args))["complete"]:
            raise SystemExit(
                "Insufficient quality-filtered tokens. Check manifest.json before training."
            )
