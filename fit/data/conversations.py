"""Local conversation preparation. The first user prompt is the split and dedup key."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import closing
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from fit.config.composer import load_config
from fit.core.lineage import Lineage, canonical, sha256
from fit.telemetry import storage

Row = dict[str, Any]
_ALLOWED = {".parquet", ".jsonl", ".ndjson"}
_RESERVED = re.compile(r"<\|(?:bos|eos|pad|unk|im_start|im_end|endoftext)\|>", re.IGNORECASE)


class ImportSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1)
    layout: Literal["auto", "pairs", "summary", "chat", "preference"] = "auto"
    prompt_column: str = ""
    response_column: str = ""
    messages_column: str = ""
    max_rows: int = Field(50000, ge=1, le=1_000_000)
    validation_percent: int = Field(5, ge=1, le=40)


def iter_rows(path: Path, limit: int | None = None) -> Iterator[Row]:
    if not path.is_file() or path.suffix.lower() not in _ALLOWED:
        raise ValueError("Select a Parquet or JSONL file on the active computer.")
    if path.suffix.lower() == ".parquet":
        import polars as pl

        query = pl.scan_parquet(path, glob=False)
        if limit is not None:
            query = query.head(limit)
        for batch in query.collect_batches(chunk_size=256):
            yield from batch.iter_rows(named=True)
        return
    with path.open("rb") as stream:
        for i in range(1, (limit or 2**63 - 1) + 1):
            line = stream.readline(8 * 1024**2 + 1)
            if not line:
                break
            if len(line) > 8 * 1024**2:
                raise ValueError(f"JSONL row {i} is larger than 8 MiB.")
            if not line.strip():
                continue
            try:
                row = json.loads(line.decode("utf-8-sig"))
            except (UnicodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid UTF-8 JSONL at line {i}.") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object at line {i}.")  # noqa: TRY004
            yield row


def clean_text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("missing text")
    text = unicodedata.normalize("NFC", value.strip().replace("\r\n", "\n"))
    if _RESERVED.search(text) or "\0" in text or "\ufffd" in text:
        raise ValueError("reserved marker or damaged text")
    return text


def prompt_hash(text: str) -> bytes:
    compact = re.sub(r"[\s\u200b-\u200d\ufeff]+", "", unicodedata.normalize("NFKC", text))
    return hashlib.sha256(compact.casefold().encode()).digest()


def pair(question: str, answer: str) -> Row:
    return {
        "messages": [
            {"role": "user", "content": clean_text(question)},
            {"role": "assistant", "content": clean_text(answer)},
        ]
    }


def normalize(row: Row, spec: ImportSpec | None = None) -> Row:
    """Adapt OpenAI, ShareGPT, Alpaca, QA, ThaiSum and preference rows to one schema."""
    layout = spec.layout if spec else "auto"
    by_name = {k.casefold(): v for k, v in row.items()}

    def get(key: str, *defaults: str) -> Any:
        if key:
            return row.get(key)
        return next((by_name[k] for k in defaults if by_name.get(k) is not None), None)

    raw = get(
        spec.messages_column if spec else "",
        "messages",
        "conversation",
        "conversations",
        "multi-turn",
    )
    chosen, rejected = get("", "chosen"), get("", "rejected")
    pref = layout == "preference" or (
        layout == "auto" and (chosen is not None or rejected is not None)
    )
    if pref and isinstance(chosen, list) and isinstance(rejected, list):
        if (
            not chosen
            or not rejected
            or chosen[:-1] != rejected[:-1]
            or any(
                not isinstance(m, dict) or m.get("role") != "assistant"
                for m in (chosen[-1], rejected[-1])
            )
        ):
            raise ValueError("different preference contexts")
        raw, chosen, rejected = chosen[:-1], chosen[-1].get("content"), rejected[-1].get("content")
    if layout in {"summary", "pairs"} or (raw is None and layout != "chat"):
        summary = layout == "summary" or (layout == "auto" and "summary" in by_name)
        q_col = spec.prompt_column if spec else ""
        a_col = spec.response_column if spec else ""
        if summary:
            prompt = "ช่วยสรุปบทความนี้เป็นภาษาไทยให้กระชับ\n\n" + clean_text(
                get(q_col, "body", "article", "text")
            )
            return pair(prompt, get(a_col, "summary"))
        prompt = clean_text(get(q_col, "prompt", "question", "instruction", "user", "input"))
        if not q_col and "instruction" in by_name and by_name.get("input"):
            prompt += "\n\n" + clean_text(by_name["input"])
        if not pref:
            return pair(prompt, get(a_col, "answer", "output", "assistant", "agent", "response"))
        raw = [{"role": "user", "content": prompt}]
    if not isinstance(raw, list) or not raw:
        raise ValueError("missing conversation")
    from fit.data.tool_calls import compile_tools

    raw = compile_tools(raw, row.get("tools"))
    messages: list[Row] = []
    expected = "user"
    for msg in raw:
        if not isinstance(msg, dict):
            raise ValueError("invalid message")  # noqa: TRY004
        role = str(msg.get("role", msg.get("from"))).lower()
        role = {"human": "user", "gpt": "assistant", "agent": "assistant", "bot": "assistant"}.get(
            role, role
        )
        if role == "system" and not messages:
            pass
        elif role == expected:
            expected = "assistant" if role == "user" else "user"
        else:
            raise ValueError("invalid role order")
        messages.append({"role": role, "content": clean_text(msg.get("content", msg.get("value")))})
    if messages[-1]["role"] != ("user" if pref else "assistant"):
        raise ValueError("incomplete conversation")
    if pref:
        chosen, rejected = clean_text(chosen), clean_text(rejected)
        if prompt_hash(chosen) == prompt_hash(rejected):
            raise ValueError("identical preference responses")
        return {"messages": messages, "chosen": chosen, "rejected": rejected}
    return {"messages": messages}


def first_prompt(example: Row) -> str:
    return next(m["content"] for m in example["messages"] if m["role"] == "user")


def build_splits(
    folder: Path,
    candidates: Iterable[tuple[str, Row]],
    percent: int,
    *,
    spec: ImportSpec | None = None,
    rejected: Counter | None = None,
) -> Row:
    """Deduplicate on disk. Reproducible shuffled order independent of source grouping."""
    if not 1 <= percent <= 40:
        raise ValueError("Validation share must be between 1 and 40 percent.")
    drops = rejected if rejected is not None else Counter()
    kinds: set[str] = set()
    sources: Counter = Counter()
    with (
        TemporaryDirectory(dir=folder) as tmp,
        closing(sqlite3.connect(Path(tmp) / "sort.db")) as db,
    ):
        db.execute("PRAGMA cache_size=-8192")
        db.execute(
            "CREATE TABLE examples(k BLOB PRIMARY KEY, data BLOB, source TEXT) WITHOUT ROWID"
        )
        db.execute("CREATE TABLE answers(k BLOB PRIMARY KEY) WITHOUT ROWID")
        total = multi = 0
        for source, row in candidates:
            try:
                ex = normalize(row, spec)
            except ValueError as exc:
                drops[str(exc)] += 1
                continue
            kinds.add("DPO" if "chosen" in ex else "SFT")
            if len(kinds) > 1:
                raise ValueError("Import preference pairs and supervised conversations separately.")
            key = prompt_hash(first_prompt(ex))
            if db.execute("SELECT 1 FROM examples WHERE k=?", (key,)).fetchone():
                drops["duplicate prompt"] += 1
                continue
            answers = {
                prompt_hash(a)
                for a in [
                    *(m["content"] for m in ex["messages"] if m["role"] == "assistant"),
                    ex.get("chosen", ""),
                    ex.get("rejected", ""),
                ]
                if len(a) >= 80
            }
            if any(db.execute("SELECT 1 FROM answers WHERE k=?", (a,)).fetchone() for a in answers):
                drops["duplicate long response"] += 1
                continue
            db.executemany("INSERT INTO answers VALUES (?)", ((a,) for a in answers))
            db.execute("INSERT INTO examples VALUES(?,?,?)", (key, canonical(ex), source))
            sources[source] += 1
            total += 1
            multi += sum(m["role"] == "user" for m in ex["messages"]) > 1
        if not total:
            raise ValueError(
                "No usable examples. Check the selected columns and roles. " + str(dict(drops))
            )
        val = max(1, round(total * percent / 100)) if total > 1 else 0
        records = iter(db.execute("SELECT data, source FROM examples ORDER BY k"))
        for name, size in (("validation", val), ("train", total - val)):
            if not size:
                continue
            with (
                (folder / f"{name}.jsonl").open("xb") as stream,
                (folder / f"{name}.sources.jsonl").open("xb") as origin,
            ):
                for data, source in islice(records, size):
                    stream.write(data)
                    origin.write(canonical({"source": source}))
    return {
        "kind": kinds.pop(),
        "train": total - val,
        "validation": val,
        "multi_turn": multi,
        "dropped": dict(drops),
        "sources": dict(sources),
    }


def describe(folder: Path, stats: Row) -> Row:
    return {
        "path": str(folder / "train.jsonl"),
        "validation_path": (str(folder / "validation.jsonl") if stats["validation"] else ""),
        "stats": stats,
    }


def publish(
    project: Path,
    spec: ImportSpec | None = None,
    *,
    reviews: list[Row] | None = None,
    teacher_model: str = "",
) -> Row:
    config = load_config(project / "fit.yaml").model_dump(mode="json")
    inputs: dict[str, str] = {}
    if spec:
        path = Path(spec.path).resolve()
        if re.match(r"^(?:test|valid|validation|dev|eval)(?:[_.-]|$)", path.name, re.IGNORECASE):
            raise ValueError("Choose a training file. This filename indicates a held-out split.")
        inputs[str(path)] = sha256(path)
        candidates = ((path.name, r) for r in iter_rows(path, spec.max_rows))
    else:
        candidates = (("reviewed", normalize(r)) for r in reviews or [])

    def build(folder: Path) -> Row:
        stats = build_splits(folder, candidates, spec.validation_percent if spec else 5, spec=spec)
        if spec:
            if inputs[str(path)] != sha256(path):
                raise ValueError("Source changed during import. Try again.")
            stats["import"] = spec.model_dump()
        elif teacher_model:
            stats["teacher_model"] = teacher_model
        return stats

    with closing(storage.connect(project / "fit.db")) as db:
        storage.init_schema(db)
        artifact = Lineage(project, config, db).publish("conversations", build, inputs=inputs)
    return describe(artifact.path, artifact.stats)
