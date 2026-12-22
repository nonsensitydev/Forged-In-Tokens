"""UTF-8 JSONL loaders for conversational SFT/DPO and strict train/validation content separation."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from fit.data.conversations import prompt_hash

PostTrainStage = Literal["sft", "dpo"]


class DataLeakageError(ValueError):
    """Raised when training and validation datasets overlap in file path or normalized content."""


@dataclass(slots=True)
class SFTExample:
    line_number: int
    messages: list[dict[str, str]]
    content_hash: str
    prompt_hash: str


@dataclass(slots=True)
class DPOExample:
    line_number: int
    messages: list[dict[str, str]]
    chosen: str
    rejected: str
    content_hash: str
    prompt_hash: str


def _normalize_text(text: str) -> str:
    norm = unicodedata.normalize("NFC", text)
    return " ".join(norm.strip().split())


def canonical_messages_hash(messages: list[dict[str, str]]) -> str:
    payload = [{"role": m["role"], "content": _normalize_text(m["content"])} for m in messages]
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def canonical_prompt_hash(messages: list[dict[str, str]]) -> str:
    """Group different answers, appended turns and system instructions by opening question."""
    first = next((m["content"] for m in messages if m["role"] == "user"), "")
    if not first.strip():
        raise ValueError("Conversation must include a non-empty user prompt.")
    return prompt_hash(first).hex()


def canonical_dpo_hash(messages: list[dict[str, str]], chosen: str, rejected: str) -> str:
    payload = {
        "messages": [
            {"role": m["role"], "content": _normalize_text(m["content"])} for m in messages
        ],
        "chosen": _normalize_text(chosen),
        "rejected": _normalize_text(rejected),
    }
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _parse_messages_field(raw_messages: Any, line_number: int) -> list[dict[str, str]]:
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError(f"Line {line_number}: 'messages' must be a non-empty list")
    cleaned: list[dict[str, str]] = []
    for idx, item in enumerate(raw_messages):
        if not isinstance(item, dict):
            raise TypeError(f"Line {line_number}: messages[{idx}] must be an object")
        role = item.get("role")
        content = item.get("content")
        if not isinstance(role, str) or role.strip().lower() not in ("system", "user", "assistant"):
            raise ValueError(
                f"Line {line_number}: messages[{idx}].role must be 'system', 'user', or 'assistant', got {role!r}"
            )
        if not isinstance(content, str):
            raise TypeError(f"Line {line_number}: messages[{idx}].content must be a string")
        role = role.strip().lower()
        expected = "assistant" if cleaned and cleaned[-1]["role"] == "user" else "user"
        if role != expected and not (role == "system" and not cleaned):
            raise ValueError(f"Line {line_number}: expected {expected}, got {role}")
        if not content.strip():
            raise ValueError(f"Line {line_number}: empty {role} content")
        cleaned.append({"role": role, "content": content})
    return cleaned


def _records(path: Path) -> Iterator[tuple[int, str]]:
    # JSONL is delimited by physical newlines. U+2028 and U+0085 are valid in JSON strings.
    try:
        with path.open("r", encoding="utf-8-sig") as stream:
            yield from enumerate(stream, start=1)
    except UnicodeDecodeError as exc:
        raise ValueError(f"Dataset {path} is not valid UTF-8: {exc}") from exc


def load_sft_jsonl(path: Path | str, *, template_preset: str | None = None) -> list[SFTExample]:
    """Load and strictly validate an SFT UTF-8 JSONL file (`{messages: [{role, content}, ...]}`)."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"SFT dataset file not found: {file_path}")

    examples: list[SFTExample] = []
    for line_no, raw_line in _records(file_path):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {line_no}: invalid JSON ({exc.msg})") from exc
        if not isinstance(obj, dict):
            raise TypeError(f"Line {line_no}: expected JSON object")
        from fit.data.tool_calls import compile_tools

        if template_preset in ("qwen35_chat", "qwen35_hybrid") and obj.get("tools"):
            from fit.posttrain.qwen_tools import render_tool_messages

            compiled = render_tool_messages(
                obj.get("messages"),
                obj["tools"],
                keep_thinking=(template_preset == "qwen35_hybrid"),
            )
        else:
            compiled = compile_tools(obj.get("messages"), obj.get("tools"))
        messages = _parse_messages_field(compiled, line_no)
        if messages[-1]["role"] != "assistant":
            raise ValueError(f"Line {line_no}: SFT data must end in an assistant response.")
        has_assistant = any(m["role"] == "assistant" and m["content"].strip() for m in messages)
        if not has_assistant:
            raise ValueError(
                f"Line {line_no}: SFT example must contain at least one non-empty 'assistant' turn"
            )
        examples.append(
            SFTExample(
                line_number=line_no,
                messages=messages,
                content_hash=canonical_messages_hash(messages),
                prompt_hash=canonical_prompt_hash(messages),
            )
        )

    if not examples:
        raise ValueError(f"SFT dataset {file_path} contains no examples")
    return examples


def load_dpo_jsonl(path: Path | str) -> list[DPOExample]:
    """Load and validate a DPO UTF-8 JSONL file (`{messages: [...ending user], chosen, rejected}`)."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"DPO dataset file not found: {file_path}")

    examples: list[DPOExample] = []
    for line_no, raw_line in _records(file_path):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {line_no}: invalid JSON ({exc.msg})") from exc
        if not isinstance(obj, dict):
            raise TypeError(f"Line {line_no}: expected JSON object")
        raw = obj.get("messages")
        if (
            isinstance(raw, list)
            and raw
            and isinstance(raw[-1], dict)
            and str(raw[-1].get("role")).strip().lower() != "user"
        ):
            raise ValueError(f"Line {line_no}: DPO 'messages' prompt must end with role='user'")
        messages = _parse_messages_field(raw, line_no)
        chosen = obj.get("chosen")
        rejected = obj.get("rejected")
        if not isinstance(chosen, str) or not chosen.strip():
            raise ValueError(f"Line {line_no}: DPO 'chosen' must be a non-empty string")
        if not isinstance(rejected, str) or not rejected.strip():
            raise ValueError(f"Line {line_no}: DPO 'rejected' must be a non-empty string")
        if _normalize_text(chosen) == _normalize_text(rejected):
            raise ValueError(f"Line {line_no}: DPO 'chosen' and 'rejected' cannot be identical")
        examples.append(
            DPOExample(
                line_number=line_no,
                messages=messages,
                chosen=chosen,
                rejected=rejected,
                content_hash=canonical_dpo_hash(messages, chosen, rejected),
                prompt_hash=canonical_messages_hash(messages),
            )
        )

    if not examples:
        raise ValueError(f"DPO dataset {file_path} contains no examples")
    return examples


def check_train_val_separation(
    train_examples: list[SFTExample] | list[DPOExample],
    val_examples: list[SFTExample] | list[DPOExample],
    *,
    train_path: Path | None = None,
    val_path: Path | None = None,
) -> dict[str, Any]:
    """Check strict path, exact-content, and prompt-level separation between train and val sets."""
    same_file = False
    if train_path is not None and val_path is not None:
        try:
            same_file = Path(train_path).resolve() == Path(val_path).resolve()
        except OSError:
            same_file = str(train_path) == str(val_path)

    train_content = {ex.content_hash for ex in train_examples}
    train_prompts = {ex.prompt_hash for ex in train_examples}

    exact_overlap_lines: list[int] = []
    prompt_overlap_lines: list[int] = []
    for ex in val_examples:
        if ex.content_hash in train_content:
            exact_overlap_lines.append(ex.line_number)
        if ex.prompt_hash in train_prompts:
            prompt_overlap_lines.append(ex.line_number)

    separated = (not same_file) and (not exact_overlap_lines) and (not prompt_overlap_lines)
    return {
        "checked": True,
        "separated": separated,
        "same_file": same_file,
        "exact_overlap_count": len(exact_overlap_lines),
        "prompt_overlap_count": len(prompt_overlap_lines),
        "exact_overlap_val_lines": exact_overlap_lines[:20],
        "prompt_overlap_val_lines": prompt_overlap_lines[:20],
    }


def assert_train_val_separation(
    train_examples: list[SFTExample] | list[DPOExample],
    val_examples: list[SFTExample] | list[DPOExample],
    *,
    train_path: Path | None = None,
    val_path: Path | None = None,
) -> dict[str, Any]:
    """Raise DataLeakageError if train and validation sets share file path, examples, or prompts."""
    report = check_train_val_separation(
        train_examples,
        val_examples,
        train_path=train_path,
        val_path=val_path,
    )
    if not report["separated"]:
        reasons: list[str] = []
        if report["same_file"]:
            reasons.append("train and validation point to the exact same file")
        if report["exact_overlap_count"] > 0:
            reasons.append(
                f"{report['exact_overlap_count']} exact duplicate example(s) in validation "
                f"(val lines {report['exact_overlap_val_lines'][:5]})"
            )
        if report["prompt_overlap_count"] > 0:
            reasons.append(
                f"{report['prompt_overlap_count']} prompt overlap(s) between train and validation "
                f"(val lines {report['prompt_overlap_val_lines'][:5]})"
            )
        raise DataLeakageError("Validation content separation failed: " + "; ".join(reasons))
    return report


def validate_dataset_files(
    stage: PostTrainStage,
    dataset_path: Path | str,
    validation_path: Path | str | None = None,
    *,
    sample_limit: int = 3,
    enforce_separation: bool = False,
) -> dict[str, Any]:
    """Validate train (and optional validation) JSONL datasets and report separation status."""
    train_p = Path(dataset_path)
    val_p = Path(validation_path) if validation_path and str(validation_path).strip() else None

    if stage == "sft":
        train_items: list[Any] = load_sft_jsonl(train_p)
        val_items: list[Any] = load_sft_jsonl(val_p) if val_p is not None else []
        train_turns = [len(ex.messages) for ex in train_items]
        train_asst = [sum(1 for m in ex.messages if m["role"] == "assistant") for ex in train_items]
        samples = [
            {"line": ex.line_number, "messages": ex.messages}
            for ex in train_items[: max(1, sample_limit)]
        ]
    elif stage == "dpo":
        train_items = load_dpo_jsonl(train_p)
        val_items = load_dpo_jsonl(val_p) if val_p is not None else []
        train_turns = [len(ex.messages) for ex in train_items]
        train_asst = [1 for _ in train_items]
        samples = [
            {
                "line": ex.line_number,
                "messages": ex.messages,
                "chosen": ex.chosen,
                "rejected": ex.rejected,
            }
            for ex in train_items[: max(1, sample_limit)]
        ]
    else:
        raise ValueError(f"Unsupported post-training stage {stage!r}; expected 'sft' or 'dpo'")

    if val_p is not None:
        if enforce_separation:
            sep = assert_train_val_separation(
                train_items, val_items, train_path=train_p, val_path=val_p
            )
        else:
            sep = check_train_val_separation(
                train_items, val_items, train_path=train_p, val_path=val_p
            )
    else:
        sep = {
            "checked": False,
            "separated": True,
            "same_file": False,
            "exact_overlap_count": 0,
            "prompt_overlap_count": 0,
            "exact_overlap_val_lines": [],
            "prompt_overlap_val_lines": [],
        }

    return {
        "stage": stage,
        "valid": bool(sep["separated"]),
        "dataset_path": str(train_p.resolve()),
        "validation_path": str(val_p.resolve()) if val_p is not None else None,
        "train_count": len(train_items),
        "validation_count": len(val_items),
        "unique_train_examples": len({ex.content_hash for ex in train_items}),
        "avg_turns": round(sum(train_turns) / max(1, len(train_turns)), 2),
        "avg_assistant_turns": round(sum(train_asst) / max(1, len(train_asst)), 2),
        "separation": sep,
        "samples": samples,
    }


__all__ = [
    "DPOExample",
    "DataLeakageError",
    "PostTrainStage",
    "SFTExample",
    "assert_train_val_separation",
    "canonical_dpo_hash",
    "canonical_messages_hash",
    "canonical_prompt_hash",
    "check_train_val_separation",
    "load_dpo_jsonl",
    "load_sft_jsonl",
    "validate_dataset_files",
]
