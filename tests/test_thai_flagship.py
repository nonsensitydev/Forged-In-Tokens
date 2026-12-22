import json
from types import SimpleNamespace

import pytest

from fit.posttrain.data import load_sft_jsonl
from fit.posttrain.sft import _split_by_tokens
from fit.posttrain.template import ChatTemplateConfig, get_template_preset


def test_qwen_short_preset_and_tool_jsonl(tmp_path):
    preset = ChatTemplateConfig(preset="qwen35_chat")
    assert preset == get_template_preset("qwen35_chat")
    tool = {
        "type": "function",
        "function": {
            "name": "status",
            "description": "สถานะ",
            "parameters": {"type": "object", "properties": {"code": {"type": "string"}}},
        },
    }
    call = {"type": "function", "id": "c", "function": {"name": "status", "arguments": {"code": "X"}}}
    row = {
        "tools": [tool],
        "messages": [
            {"role": "user", "content": "สถานะ X"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
        ],
    }
    source = tmp_path / "train.jsonl"
    source.write_text(json.dumps(row), encoding="utf8")
    messages = load_sft_jsonl(source, template_preset=preset.preset)[0].messages
    assert "<tools>" in messages[0]["content"]
    assert "<function=status>" in messages[-1]["content"]
    assert "<parameter=code>\nX\n</parameter>" in messages[-1]["content"]


def test_batch_token_limit_and_coverage():
    items = [SimpleNamespace(token_ids=list(range(length))) for length in [6, 3, 8, 5, 4]]
    batches = list(_split_by_tokens(items, 10))
    assert all(max(len(x.token_ids) - 1 for x in batch) * len(batch) <= 10 for batch in batches)
    assert sorted(id(x) for batch in batches for x in batch) == sorted(map(id, items))
    with pytest.raises(ValueError, match="max_batch_tokens"):
        list(_split_by_tokens(items, 6))

