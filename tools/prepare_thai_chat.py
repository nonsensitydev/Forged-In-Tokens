"""Make a Thai-first 1K-context starter set from the verified public training sources."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer

from fit.core.lineage import sha256
from fit.data.conversations import build_splits, first_prompt, iter_rows, normalize, prompt_hash
from tools.fetch_thai_chat import SOURCES, verify

THAI = re.compile("[ก-๙]")
UNWANTED = re.compile(
    r"(?:\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|(?:\+66|0)[689][ -]?\d{3}[ -]?\d{4}\b|(.{12,80})\1\1\1|<\|.*?\|>)"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    root = args.root
    tok = Tokenizer.from_file(str(args.tokenizer))
    sources = json.loads((root / "sources.json").read_text("utf-8"))
    files = {}
    for key, (repo, revision) in SOURCES.items():
        record = sources[key]
        assert record["repo"] == repo and record["revision"] == revision
        for entry in record["files"]:
            filename = Path(entry["path"]).name
            file = root / "sources" / key / filename
            verify(file, entry["bytes"], entry["sha256"])
            if filename != "README.md":
                files["test" if filename.startswith("test-") else key] = file

    drops = Counter()
    held_out = set()
    test_ids = set()
    for row in iter_rows(files["test"]):
        test_ids.add(row["ID"])
        for t in [row["Instruction"], row["Input"], row["Output"], first_prompt(normalize(row))]:
            if t and (len(t) >= 80 or t == row["Instruction"]):
                held_out.add(prompt_hash(t))
    used_ids, passages = set(), set()
    shortened = 0

    def generate():
        nonlocal shortened
        for source in ("oasst", "multiturn", "wangchan", "han"):
            for row in iter_rows(files[source]):
                ident = row.get("ID")
                if source in ("wangchan", "multiturn") and row.get("License") != "cc-by-sa-4.0":
                    drops["license"] += 1
                    continue
                if ident and ident in used_ids:
                    drops["same underlying instruction"] += 1
                    continue
                if ident in test_ids or any(
                    prompt_hash(row[k]) in held_out
                    for k in ("Instruction", "Input", "Output")
                    if row.get(k)
                ):
                    drops["official test overlap"] += 1
                    continue
                passage = row.get("Input") or ""
                if len(passage) >= 80 and prompt_hash(passage) in passages:
                    drops["reused source context"] += 1
                    continue
                try:
                    if source == "multiturn":
                        ex = normalize({"messages": row.get("Multi-turn")})
                        if passage and passage not in first_prompt(ex):
                            next(m for m in ex["messages"] if m["role"] == "user")["content"] += (
                                "\n\n" + passage
                            )
                    else:
                        ex = normalize(row)
                except ValueError as exc:
                    drops[str(exc)] += 1
                    continue
                messages = ex["messages"]
                if any(prompt_hash(m["content"]) in held_out for m in messages):
                    drops["official test overlap"] += 1
                    continue
                budget = 940  # additional headroom for system instructions and custom headers
                end = 0
                for i, m in enumerate(messages):
                    text = m["content"]
                    if (
                        len(text) > 10000
                        or UNWANTED.search(text)
                        or (m["role"] != "system" and not THAI.search(text))
                    ):
                        break
                    budget -= len(tok.encode(text, add_special_tokens=False).ids) + 14
                    if budget < 0:
                        break
                    if m["role"] == "assistant":
                        end = i + 1
                if not end or (source == "multiturn" and end < 4):
                    drops["length, script or quality filter"] += 1
                    continue
                shortened += end < len(messages)
                if ident:
                    used_ids.add(ident)
                if len(passage) >= 80:
                    passages.add(prompt_hash(passage))
                yield source, {"messages": messages[:end]}

    target = root / "ready"
    if target.exists():
        raise FileExistsError("Use a fresh destination to preserve the existing ready dataset.")
    with TemporaryDirectory(dir=root) as tmp:
        out = Path(tmp) / "ready"
        out.mkdir()
        stats = build_splits(out, generate(), 5, rejected=drops)
        stats.update(
            shortened=shortened,
            tokenizer_sha256=sha256(args.tokenizer),
            outputs={p.name: sha256(p) for p in out.iterdir()},
            sources_manifest_sha256=sha256(root / "sources.json"),
            license_notes="See ../sources.json and upstream cards. Noncommercial Wangchan rows excluded.",
        )
        (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        out.rename(target)
        print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
