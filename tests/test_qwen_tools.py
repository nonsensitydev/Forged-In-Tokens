"""Offline CPU tests for Qwen3.5 native XML tool rendering, HF parity, and reply parsing."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from fit.posttrain.qwen_tools import parse_tool_reply, render_tool_messages
from fit.posttrain.template import get_template_preset, render_conversation, render_prompt

_QWEN35_ENV = os.environ.get("FIT_LOCAL_QWEN35_DIR", "").strip()
QWEN35_DIR = Path(_QWEN35_ENV) if _QWEN35_ENV else None
HAS_LOCAL_QWEN35 = bool(
    QWEN35_DIR
    and (QWEN35_DIR / "tokenizer.json").is_file()
    and (QWEN35_DIR / "chat_template.jinja").is_file()
)


@pytest.fixture(scope="module")
def qwen35_tokenizers() -> tuple[Any, Tokenizer]:
    if not HAS_LOCAL_QWEN35:
        pytest.skip("Set FIT_LOCAL_QWEN35_DIR to local Qwen3.5 reference files")
    from transformers import AutoTokenizer

    hf_tok = AutoTokenizer.from_pretrained(str(QWEN35_DIR), local_files_only=True)
    fast_tok = Tokenizer.from_file(str(QWEN35_DIR / "tokenizer.json"))
    return hf_tok, fast_tok


@pytest.fixture(scope="module")
def synthetic_qwen_tokenizer() -> Tokenizer:
    """Tiny offline byte-complete BPE tokenizer with Qwen3.5 ChatML and thinking tokens."""
    tok = Tokenizer(BPE(unk_token="<|endoftext|>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=384,
        initial_alphabet=ByteLevel.alphabet(),
        special_tokens=[
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
        ],
    )
    tok.train_from_iterator(
        [
            "system user assistant\n",
            "สวัสดีครับ กรุงเทพมหานคร เชียงใหม่ ภูเก็ต ตรวจสอบสภาพอากาศ\n",
            "<function=get_weather><parameter=city></parameter></function>\n",
        ],
        trainer=trainer,
    )
    return tok


def _thai_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "ตรวจสอบสภาพอากาศตามชื่อจังหวัดและจำนวนวัน",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "ชื่อจังหวัดหรือเมือง"},
                        "days": {"type": "integer", "description": "จำนวนวันพยากรณ์"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                        "include_hourly": {"type": "boolean"},
                    },
                    "required": ["city"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "create_order",
                "description": "สร้างคำสั่งซื้อสินค้าภาษาไทย",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "customer": {"type": "string"},
                        "items": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "total_thb": {"type": "number"},
                        "express": {"type": "boolean"},
                        "coupon": {"type": ["string", "null"]},
                        "metadata": {
                            "type": "object",
                            "properties": {
                                "branch": {"type": "string"},
                                "priority": {"type": "integer"},
                            },
                            "required": ["branch"],
                            "additionalProperties": False,
                        },
                        "note": {"type": "string"},
                    },
                    "required": ["customer", "items", "total_thb"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_server_time",
                "description": "ดึงเวลาปัจจุบันของระบบ",
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
        },
    ]


def _extract_hf_ids(encoded: Any) -> list[int]:
    if hasattr(encoded, "input_ids"):
        return list(encoded["input_ids"])
    if isinstance(encoded, dict) and "input_ids" in encoded:
        return list(encoded["input_ids"])
    return list(encoded)


def _assert_parity(
    hf_tok: Any,
    fast_tok: Tokenizer,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    *,
    prompt: bool,
) -> None:
    preset = get_template_preset("qwen35_chat")
    fit_messages = render_tool_messages(messages, tools, prompt=prompt)

    # Every emitted message must strictly follow FIT's role/content str contract.
    for msg in fit_messages:
        assert set(msg.keys()) == {"role", "content"}
        assert msg["role"] in ("system", "user", "assistant")
        assert isinstance(msg["content"], str)

    native_text = hf_tok.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=prompt,
        enable_thinking=False,
    )
    native_ids = _extract_hf_ids(
        hf_tok.apply_chat_template(
            messages,
            tools=tools,
            tokenize=True,
            add_generation_prompt=prompt,
            enable_thinking=False,
        )
    )

    if prompt:
        prompt_ids, prompt_text, _ = render_prompt(fit_messages, fast_tok, preset)
        assert prompt_text == native_text
        assert prompt_ids == native_ids
    else:
        rendered = render_conversation(fit_messages, fast_tok, preset)
        assert native_text.endswith("\n")
        assert rendered.rendered_text == native_text.removesuffix("\n")
        lf_ids = fast_tok.encode("\n", add_special_tokens=False).ids
        assert rendered.token_ids + lf_ids == native_ids


@pytest.mark.skipif(not HAS_LOCAL_QWEN35, reason="Set FIT_LOCAL_QWEN35_DIR to local Qwen3.5 reference files")
class TestNativeQwen35Parity:
    """Exact text and token-ID parity against a local Qwen3.5 tokenizer/template."""

    def test_prompt_with_and_without_system_and_tools(self, qwen35_tokenizers: Any) -> None:
        hf_tok, fast_tok = qwen35_tokenizers
        tools = _thai_tools()

        # System + tools + Thai user query
        _assert_parity(
            hf_tok,
            fast_tok,
            [
                {"role": "system", "content": "คุณคือผู้ช่วยภาษาไทยที่สุภาพและแม่นยำ"},
                {"role": "user", "content": "ช่วยเช็กอากาศเชียงใหม่ 3 วันให้หน่อย"},
            ],
            tools,
            prompt=True,
        )

        # Tools without system message
        _assert_parity(
            hf_tok,
            fast_tok,
            [{"role": "user", "content": "ตอนนี้กี่โมงแล้ว"}],
            tools,
            prompt=True,
        )

        # Whitespace-only system message with tools (must not add blank separator after </IMPORTANT>)
        _assert_parity(
            hf_tok,
            fast_tok,
            [
                {"role": "system", "content": "   \n  "},
                {"role": "user", "content": "สวัสดี"},
            ],
            tools,
            prompt=True,
        )

        # No tools, with and without system message
        _assert_parity(
            hf_tok,
            fast_tok,
            [
                {"role": "system", "content": "ตอบสั้นๆ"},
                {"role": "user", "content": "1 + 1 เท่ากับเท่าไร"},
            ],
            None,
            prompt=True,
        )
        _assert_parity(
            hf_tok,
            fast_tok,
            [{"role": "user", "content": "สวัสดีครับ"}],
            [],
            prompt=True,
        )

    def test_single_tool_call_terminal_and_full_cycle(self, qwen35_tokenizers: Any) -> None:
        hf_tok, fast_tok = qwen35_tokenizers
        tools = _thai_tools()

        base = [
            {"role": "system", "content": "ตอบเป็นภาษาไทย"},
            {"role": "user", "content": "อากาศที่เชียงใหม่ 3 วันข้างหน้าเป็นอย่างไร"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "call_1",
                        "function": {
                            "name": "get_weather",
                            "arguments": {
                                "city": "เชียงใหม่",
                                "days": 3,
                                "unit": "celsius",
                                "include_hourly": True,
                            },
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": '{"city": "เชียงใหม่", "temp_c": 27, "condition": "แดดจัด"}',
            },
            {
                "role": "assistant",
                "content": "เชียงใหม่อากาศแดดจัด อุณหภูมิประมาณ 27 องศาเซลเซียสครับ",
            },
        ]

        # Terminal tool-call conversation for SFT
        _assert_parity(hf_tok, fast_tok, base[:3], tools, prompt=False)
        # Generation prompt right after tool result
        _assert_parity(hf_tok, fast_tok, base[:4], tools, prompt=True)
        # Complete conversation including final Thai answer
        _assert_parity(hf_tok, fast_tok, base, tools, prompt=False)

    def test_parallel_tool_calls_with_preamble_and_zero_arg_tool(
        self, qwen35_tokenizers: Any
    ) -> None:
        hf_tok, fast_tok = qwen35_tokenizers
        tools = _thai_tools()

        messages = [
            {"role": "user", "content": "เช็กเวลาปัจจุบันและอากาศภูเก็ตให้ที"},
            {
                "role": "assistant",
                "content": "เดี๋ยวตรวจสอบทั้งเวลาและสภาพอากาศให้ครับ",
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "c_time",
                        "function": {"name": "get_server_time", "arguments": {}},
                    },
                    {
                        "type": "function",
                        "id": "c_weather",
                        "function": {
                            "name": "get_weather",
                            "arguments": {"city": "ภูเก็ต", "days": 1},
                        },
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "c_time", "content": "2026-12-20 14:30 ICT"},
            {"role": "tool", "tool_call_id": "c_weather", "content": "31C มีเมฆบางส่วน"},
            {
                "role": "assistant",
                "content": "ตอนนี้เวลา 14:30 น. และที่ภูเก็ตอุณหภูมิ 31 องศา มีเมฆบางส่วนครับ",
            },
        ]

        _assert_parity(hf_tok, fast_tok, messages[:4], tools, prompt=True)
        _assert_parity(hf_tok, fast_tok, messages, tools, prompt=False)

    def test_multi_step_and_multi_turn_history_parity(self, qwen35_tokenizers: Any) -> None:
        hf_tok, fast_tok = qwen35_tokenizers
        tools = _thai_tools()

        # Turn 1 (history before last user query) has a tool cycle + thinking tag in old reply.
        # Turn 2 (current user query) has TWO sequential tool calls before the final answer.
        messages = [
            {"role": "system", "content": "คุณคือผู้ช่วยร้านค้าออนไลน์"},
            {"role": "user", "content": "เช็กอากาศกรุงเทพก่อน"},
            {
                "role": "assistant",
                "content": "<think>\nต้องเช็กกรุงเทพก่อน\n</think>\n\n",
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "h1",
                        "function": {"name": "get_weather", "arguments": {"city": "กรุงเทพ"}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "h1", "content": "33C ฝนเล็กน้อย"},
            {
                "role": "assistant",
                "content": "<think>\nตอบสั้นๆ\n</think>\n\nกรุงเทพ 33 องศา มีฝนเล็กน้อยครับ",
            },
            {"role": "user", "content": "งั้นช่วยดูเวลาและสั่งร่มกับเสื้อกันฝนให้คุณสมชายหน่อย"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "s1",
                        "function": {"name": "get_server_time", "arguments": {}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "s1", "content": "15:00 ICT"},
            {
                "role": "assistant",
                "content": "กำลังสร้างคำสั่งซื้อให้ครับ",
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "s2",
                        "function": {
                            "name": "create_order",
                            "arguments": {
                                "customer": "สมชาย ใจดี",
                                "items": ["ร่มพับ", "เสื้อกันฝน"],
                                "total_thb": 499.5,
                                "express": True,
                                "coupon": None,
                                "metadata": {"branch": "สีลม", "priority": 2},
                                "note": "ส่งก่อน 17:00\nโทรแจ้งล่วงหน้า",
                            },
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "s2", "content": '{"order_id": "ORD-889"}'},
            {
                "role": "assistant",
                "content": "สร้างคำสั่งซื้อ ORD-889 เรียบร้อยแล้วครับ",
            },
        ]

        # Prompt before turn 2 starts (only history + new user query)
        _assert_parity(hf_tok, fast_tok, messages[:6], tools, prompt=True)
        # Prompt after step 1 tool result in turn 2
        _assert_parity(hf_tok, fast_tok, messages[:8], tools, prompt=True)
        # Prompt after step 2 tool result in turn 2
        _assert_parity(hf_tok, fast_tok, messages[:10], tools, prompt=True)
        # Full multi-turn multi-step conversation
        _assert_parity(hf_tok, fast_tok, messages, tools, prompt=False)

    def test_preformatted_tool_response_and_text_parts_parity(self, qwen35_tokenizers: Any) -> None:
        hf_tok, fast_tok = qwen35_tokenizers
        tools = _thai_tools()

        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": "เช็กอากาศขอนแก่น"}],
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "c1",
                        "function": {"name": "get_weather", "arguments": {"city": "ขอนแก่น"}},
                    }
                ],
            },
            {
                "role": "user",
                "content": "<tool_response>\n30C ท้องฟ้าโปร่ง\n</tool_response>",
            },
            {"role": "assistant", "content": "ขอนแก่น 30 องศา ท้องฟ้าโปร่งครับ"},
        ]
        _assert_parity(hf_tok, fast_tok, messages[:3], tools, prompt=True)
        _assert_parity(hf_tok, fast_tok, messages, tools, prompt=False)


class TestRendererBehaviorAndMalformedInputs:
    """Offline tests for rendering semantics, JSON-string arguments, masking, and error handling."""

    def test_json_string_arguments_match_dict_arguments(
        self, synthetic_qwen_tokenizer: Tokenizer
    ) -> None:
        tools = _thai_tools()
        args = {"city": "เชียงใหม่", "days": 2, "include_hourly": False}
        msgs_dict = [
            {"role": "user", "content": "อากาศเชียงใหม่"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "call_1",
                        "function": {"name": "get_weather", "arguments": args},
                    }
                ],
            },
        ]
        msgs_str = [
            {"role": "user", "content": "อากาศเชียงใหม่"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "call_1",
                        "function": {
                            "name": "get_weather",
                            "arguments": json.dumps(args, ensure_ascii=False),
                        },
                    }
                ],
            },
        ]

        fit_dict = render_tool_messages(msgs_dict, tools, prompt=False)
        fit_str = render_tool_messages(msgs_str, tools, prompt=False)
        assert fit_dict == fit_str

        # Also verify FIT's qwen35_chat renders and supervises only the assistant call + EOS.
        rendered = render_conversation(
            fit_dict, synthetic_qwen_tokenizer, get_template_preset("qwen35_chat")
        )
        assert rendered.supervised_tokens > 0
        assert all(not span.supervised for span in rendered.spans if span.role != "assistant")
        supervised_text = synthetic_qwen_tokenizer.decode(
            [t for t, m in zip(rendered.token_ids, rendered.loss_mask) if m],
            skip_special_tokens=False,
        )
        assert "<tool_call>" in supervised_text
        assert "เชียงใหม่" in supervised_text
        assert supervised_text.endswith("<|im_end|>")

    def test_tools_passed_as_json_string_and_raw_xml_assistant_history(self) -> None:
        tools = _thai_tools()
        tools_json = json.dumps(tools, ensure_ascii=False)
        messages = [
            {"role": "user", "content": "กี่โมง"},
            {
                "role": "assistant",
                "content": "<tool_call>\n<function=get_server_time>\n</function>\n</tool_call>",
            },
            {"role": "tool", "content": "12:00 ICT"},
            {"role": "assistant", "content": "เที่ยงตรงครับ"},
        ]
        rendered = render_tool_messages(messages, tools_json, prompt=False)
        assert rendered[0]["role"] == "system"
        assert "get_server_time" in rendered[0]["content"]
        assert rendered[2]["content"].startswith("<think>\n\n</think>\n\n<tool_call>")
        assert rendered[3] == {
            "role": "user",
            "content": "<tool_response>\n12:00 ICT\n</tool_response>",
        }
        assert rendered[4] == {"role": "assistant", "content": "เที่ยงตรงครับ"}

    @pytest.mark.parametrize(
        "messages,tools,prompt",
        [
            # Empty / non-sequence messages
            ([], None, False),
            ("not a list", None, False),
            ({"role": "user", "content": "hi"}, None, False),
            (["not a dict"], None, False),
            # Bad roles / misplaced system
            ([{"role": "developer", "content": "hi"}], None, False),
            ([{"role": "", "content": "hi"}], None, False),
            (
                [{"role": "user", "content": "hi"}, {"role": "system", "content": "late"}],
                None,
                False,
            ),
            # No user query
            ([{"role": "system", "content": "sys"}], None, False),
            ([{"role": "user", "content": "<tool_response>\nok\n</tool_response>"}], None, False),
            # Bad content types & images in system
            ([{"role": "user", "content": 123}], None, False),
            ([{"role": "user", "content": {"bad": 1}}], None, False),
            ([{"role": "user", "content": [{"unknown": "x"}]}], None, False),
            (
                [
                    {"role": "system", "content": [{"type": "image"}]},
                    {"role": "user", "content": "hi"},
                ],
                None,
                False,
            ),
            # Bad tools definitions
            ([{"role": "user", "content": "hi"}], "not json", False),
            ([{"role": "user", "content": "hi"}], {"type": "function"}, False),
            ([{"role": "user", "content": "hi"}], [123], False),
            ([{"role": "user", "content": "hi"}], [{"type": "code_interpreter"}], False),
            (
                [{"role": "user", "content": "hi"}],
                [{"type": "function", "function": {"name": ""}}],
                False,
            ),
            (
                [{"role": "user", "content": "hi"}],
                [
                    {"type": "function", "function": {"name": "dup"}},
                    {"type": "function", "function": {"name": "dup"}},
                ],
                False,
            ),
            (
                [{"role": "user", "content": "hi"}],
                [{"type": "function", "function": {"name": "bad_p", "parameters": "oops"}}],
                False,
            ),
            # tool_calls on wrong role or malformed tool_calls
            (
                [{"role": "user", "content": "hi", "tool_calls": [{"function": {"name": "f"}}]}],
                None,
                False,
            ),
            (
                [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "", "tool_calls": "bad"},
                ],
                None,
                False,
            ),
            (
                [
                    {"role": "user", "content": "hi"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"type": "function", "function": {"name": "undeclared"}}],
                    },
                ],
                [{"type": "function", "function": {"name": "declared"}}],
                False,
            ),
            (
                [
                    {"role": "user", "content": "hi"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"type": "function", "function": {"name": "f", "arguments": "{bad"}}
                        ],
                    },
                ],
                None,
                False,
            ),
            (
                [
                    {"role": "user", "content": "hi"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"type": "function", "function": {"name": "f", "arguments": "[1,2]"}}
                        ],
                    },
                ],
                None,
                False,
            ),
            (
                [
                    {"role": "user", "content": "hi"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {"name": "f", "arguments": {"x": float("nan")}},
                            }
                        ],
                    },
                ],
                None,
                False,
            ),
            # Duplicate call IDs
            (
                [
                    {"role": "user", "content": "hi"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "dup", "function": {"name": "f", "arguments": {}}},
                            {"id": "dup", "function": {"name": "f", "arguments": {}}},
                        ],
                    },
                ],
                None,
                False,
            ),
            # Orphaned / unmatched / extra / missing tool results
            ([{"role": "tool", "content": "r"}, {"role": "user", "content": "hi"}], None, False),
            ([{"role": "user", "content": "hi"}, {"role": "tool", "content": "r"}], None, False),
            (
                [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "plain reply"},
                    {"role": "tool", "content": "r"},
                ],
                None,
                False,
            ),
            (
                [
                    {"role": "user", "content": "hi"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": {}}}],
                    },
                    {"role": "tool", "tool_call_id": "wrong", "content": "r"},
                ],
                None,
                False,
            ),
            (
                [
                    {"role": "user", "content": "hi"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": {}}}],
                    },
                    {"role": "tool", "tool_call_id": "c1", "content": "r1"},
                    {"role": "tool", "tool_call_id": "c2", "content": "r2"},
                ],
                None,
                False,
            ),
            # Missing tool result when prompt=True
            (
                [
                    {"role": "user", "content": "hi"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": {}}}],
                    },
                ],
                None,
                True,
            ),
            # Partial parallel tool results
            (
                [
                    {"role": "user", "content": "hi"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "c1", "function": {"name": "f", "arguments": {}}},
                            {"id": "c2", "function": {"name": "f", "arguments": {}}},
                        ],
                    },
                    {"role": "tool", "tool_call_id": "c1", "content": "r1"},
                ],
                None,
                False,
            ),
            # Pending tool call interrupted by normal user turn
            (
                [
                    {"role": "user", "content": "hi"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": {}}}],
                    },
                    {"role": "user", "content": "never mind"},
                ],
                None,
                False,
            ),
        ],
    )
    def test_malformed_inputs_raise_value_error(
        self, messages: Any, tools: Any, prompt: bool
    ) -> None:
        with pytest.raises(ValueError):
            render_tool_messages(messages, tools, prompt=prompt)


class TestParseToolReply:
    """Comprehensive tests for Qwen3.5 XML tool-call parsing, schema typing, and safety."""

    def test_parse_rich_thai_types_and_multiline_strings(self) -> None:
        tools = _thai_tools()
        reply = (
            "เดี๋ยวสร้างคำสั่งซื้อให้คุณสมชายครับ\n\n"
            "<tool_call>\n"
            "<function=create_order>\n"
            "<parameter=customer>\n"
            "สมชาย ใจดี\n"
            "</parameter>\n"
            "<parameter=items>\n"
            '["ข้าวซอยไก่", "ชาไทยเย็น"]\n'
            "</parameter>\n"
            "<parameter=total_thb>\n"
            "185.5\n"
            "</parameter>\n"
            "<parameter=express>\n"
            "True\n"
            "</parameter>\n"
            "<parameter=coupon>\n"
            "None\n"
            "</parameter>\n"
            "<parameter=metadata>\n"
            '{"branch": "นิมมาน", "priority": 1}\n'
            "</parameter>\n"
            "<parameter=note>\n"
            "  ไม่ใส่ผักชี\n"
            "ราคา < 200 บาท และข้อความ </think> ปกติ\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call><|im_end|>"
        )

        calls = parse_tool_reply(reply, tools)
        assert len(calls) == 1
        call = calls[0]
        assert call["id"] == "call_1"
        assert call["type"] == "function"
        assert call["function"]["name"] == "create_order"
        assert isinstance(call["function"]["arguments"], str)

        args = json.loads(call["function"]["arguments"])
        assert args == {
            "customer": "สมชาย ใจดี",
            "items": ["ข้าวซอยไก่", "ชาไทยเย็น"],
            "total_thb": 185.5,
            "express": True,
            "coupon": None,
            "metadata": {"branch": "นิมมาน", "priority": 1},
            "note": "  ไม่ใส่ผักชี\nราคา < 200 บาท และข้อความ </think> ปกติ",
        }
        assert type(args["total_thb"]) is float
        assert type(args["express"]) is bool
        assert args["coupon"] is None
        assert type(args["metadata"]["priority"]) is int

    def test_parse_parallel_calls_zero_arg_and_string_preservation(self) -> None:
        tools = _thai_tools()
        reply = (
            "<tool_call>\n"
            "<function=get_server_time>\n"
            "</function>\n"
            "</tool_call>\n"
            "<tool_call>\n"
            "<function=get_weather>\n"
            "<parameter=city>\n"
            "10110\n"
            "</parameter>\n"
            "<parameter=days>\n"
            "5\n"
            "</parameter>\n"
            "<parameter=unit>\n"
            "celsius\n"
            "</parameter>\n"
            "<parameter=include_hourly>\n"
            "false\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        calls = parse_tool_reply(reply, tools)
        assert len(calls) == 2
        assert calls[0] == {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_server_time", "arguments": "{}"},
        }
        assert calls[1]["id"] == "call_2"
        assert calls[1]["function"]["name"] == "get_weather"
        parsed = json.loads(calls[1]["function"]["arguments"])
        # String parameter containing digits must stay str, not int.
        assert parsed == {
            "city": "10110",
            "days": 5,
            "unit": "celsius",
            "include_hourly": False,
        }
        assert type(parsed["city"]) is str
        assert type(parsed["days"]) is int
        assert type(parsed["include_hourly"]) is bool

    def test_parse_handles_think_block_and_ignores_decoy_calls_in_think(self) -> None:
        tools = _thai_tools()
        # Decoy call inside <think>, real call after </think>
        reply = (
            "<think>\n"
            "ลองคิดดูว่าจะเรียก <tool_call>\n<function=get_server_time>\n</function>\n</tool_call> "
            "แต่ผู้ใช้ถามอากาศ\n"
            "</think>\n\n"
            "<tool_call>\n"
            "<function=get_weather>\n"
            "<parameter=city>\n"
            "หาดใหญ่\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        calls = parse_tool_reply(reply, tools)
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "get_weather"
        assert json.loads(calls[0]["function"]["arguments"]) == {"city": "หาดใหญ่"}

        # Tool call ONLY inside <think>, normal text reply after </think>
        decoy_only = (
            "<think>\n"
            "<tool_call>\n<function=get_server_time>\n</function>\n</tool_call>\n"
            "</think>\n\n"
            "ไม่จำเป็นต้องเรียกเครื่องมือครับ"
        )
        assert parse_tool_reply(decoy_only, tools) == []

    def test_parse_anyof_enum_and_empty_string_roundtrip(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "search_docs",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                            "score": {"type": "number"},
                            "mode": {"enum": ["fast", "deep", 1]},
                        },
                        "required": ["query"],
                    },
                },
            }
        ]
        # Empty string query + null limit + integer-syntax number + int enum
        reply = (
            "<tool_call>\n"
            "<function=search_docs>\n"
            "<parameter=query>\n\n"
            "</parameter>\n"
            "<parameter=limit>\n"
            "null\n"
            "</parameter>\n"
            "<parameter=score>\n"
            "10\n"
            "</parameter>\n"
            "<parameter=mode>\n"
            "1\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        calls = parse_tool_reply(reply, tools)
        assert len(calls) == 1
        args = json.loads(calls[0]["function"]["arguments"])
        assert args == {"query": "", "limit": None, "score": 10, "mode": 1}
        assert type(args["mode"]) is int

        # Boolean True must NOT satisfy integer enum `[1]`
        bad_enum = (
            "<tool_call>\n<function=search_docs>\n"
            "<parameter=query>\nq\n</parameter>\n"
            "<parameter=mode>\ntrue\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        assert parse_tool_reply(bad_enum, tools) == []

    def test_roundtrip_render_then_parse_then_render(self) -> None:
        tools = _thai_tools()
        original_msgs = [
            {"role": "system", "content": "ช่วยผู้ใช้ภาษาไทย"},
            {"role": "user", "content": "สั่งกาแฟให้หน่อย"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "call_1",
                        "function": {
                            "name": "create_order",
                            "arguments": {
                                "customer": "มานี",
                                "items": ["อเมริกาโน่เย็น", "ครัวซองต์"],
                                "total_thb": 165,
                                "express": False,
                                "coupon": "THAI2026",
                                "metadata": {"branch": "อารีย์", "priority": 3},
                                "note": "หวานน้อย\nแยกน้ำแข็ง",
                            },
                        },
                    }
                ],
            },
        ]
        rendered_1 = render_tool_messages(original_msgs, tools, prompt=False)
        assistant_xml = rendered_1[2]["content"]
        parsed_calls = parse_tool_reply(assistant_xml, tools)
        assert len(parsed_calls) == 1

        rebuilt_msgs = [
            original_msgs[0],
            original_msgs[1],
            {"role": "assistant", "content": None, "tool_calls": parsed_calls},
        ]
        rendered_2 = render_tool_messages(rebuilt_msgs, tools, prompt=False)
        assert rendered_2 == rendered_1

    def test_no_code_execution_in_arguments(self, tmp_path: Path) -> None:
        marker = tmp_path / "pwned.txt"
        payload = f"__import__('pathlib').Path({str(marker)!r}).write_text('pwned')"
        tools = _thai_tools()

        # Payload in object/array/integer parameter must fail safely without executing.
        for param_name in ("items", "metadata", "total_thb"):
            reply = (
                "<tool_call>\n<function=create_order>\n"
                "<parameter=customer>\nสมหญิง\n</parameter>\n"
                "<parameter=items>\n"
                + (payload if param_name == "items" else '["น้ำเปล่า"]')
                + "\n</parameter>\n"
                "<parameter=total_thb>\n"
                + (payload if param_name == "total_thb" else "20")
                + "\n</parameter>\n"
                + (
                    f"<parameter=metadata>\n{payload}\n</parameter>\n"
                    if param_name == "metadata"
                    else ""
                )
                + "</function>\n</tool_call>"
            )
            assert parse_tool_reply(reply, tools) == []
            assert not marker.exists()

        # Payload in string parameter stays inert plain text and does not execute.
        str_reply = (
            "<tool_call>\n<function=get_weather>\n"
            f"<parameter=city>\n{payload}\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        calls = parse_tool_reply(str_reply, tools)
        assert len(calls) == 1
        assert json.loads(calls[0]["function"]["arguments"]) == {"city": payload}
        assert not marker.exists()

    @pytest.mark.parametrize(
        "reply",
        [
            "",
            "   \n  ",
            None,
            123,
            "สวัสดีครับ ไม่มี tool call",
            # Legacy JSON tool formats are NOT Qwen3.5 XML
            '<tool_call>{"name": "get_weather", "arguments": {"city": "BKK"}}</tool_call>',
            '<tool_call>[{"id": "1", "name": "get_weather", "arguments": {"city": "BKK"}}]</tool_call>',
            # Malformed XML tags
            "<tool_call></tool_call>",
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nBKK\n</parameter>\n</function>",
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nBKK\n</parameter>\n</tool_call>",
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nBKK\n</function>\n</tool_call>",
            "<tool_call>\n<function=>\n</function>\n</tool_call>",
            "<tool_call>\n<function=get_weather>\n<parameter=>\nBKK\n</parameter>\n</function>\n</tool_call>",
            "</tool_call><tool_call><function=get_server_time></function></tool_call>",
            "<tool_call><tool_call><function=get_server_time></function></tool_call></tool_call>",
            "<tool_call><function=get_server_time></function><function=get_server_time></function></tool_call>",
            "<tool_call>junk<function=get_server_time></function></tool_call>",
            "<tool_call><function=get_weather>junk<parameter=city>BKK</parameter></function></tool_call>",
            # Missing closing </parameter> between two parameters
            (
                "<tool_call>\n<function=get_weather>\n"
                "<parameter=city>\nBKK\n"
                "<parameter=days>\n3\n</parameter>\n"
                "</function>\n</tool_call>"
            ),
            # Unclosed <think>
            "<think>\nกำลังคิด <tool_call><function=get_server_time></function></tool_call>",
            # Disallowed trailing text suffix after </tool_call>
            "<tool_call>\n<function=get_server_time>\n</function>\n</tool_call>\nเรียบร้อยครับ",
            # Duplicate parameter
            (
                "<tool_call>\n<function=get_weather>\n"
                "<parameter=city>\nเชียงใหม่\n</parameter>\n"
                "<parameter=city>\nภูเก็ต\n</parameter>\n"
                "</function>\n</tool_call>"
            ),
            # Undeclared tool
            "<tool_call>\n<function=delete_database>\n</function>\n</tool_call>",
            # Missing required parameter `city`
            "<tool_call>\n<function=get_weather>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
            # Additional property disallowed on get_weather
            (
                "<tool_call>\n<function=get_weather>\n"
                "<parameter=city>\nเชียงใหม่\n</parameter>\n"
                "<parameter=extra>\n1\n</parameter>\n"
                "</function>\n</tool_call>"
            ),
            # Invalid integer (word, float, Thai digits, bool)
            "<tool_call><function=get_weather><parameter=city>BKK</parameter><parameter=days>สาม</parameter></function></tool_call>",
            "<tool_call><function=get_weather><parameter=city>BKK</parameter><parameter=days>3.5</parameter></function></tool_call>",
            "<tool_call><function=get_weather><parameter=city>BKK</parameter><parameter=days>๓</parameter></function></tool_call>",
            "<tool_call><function=get_weather><parameter=city>BKK</parameter><parameter=days>true</parameter></function></tool_call>",
            # Invalid enum
            "<tool_call><function=get_weather><parameter=city>BKK</parameter><parameter=unit>kelvin</parameter></function></tool_call>",
            # Invalid boolean
            "<tool_call><function=get_weather><parameter=city>BKK</parameter><parameter=include_hourly>yes</parameter></function></tool_call>",
            # Invalid number (NaN, Infinity, underscore separator)
            (
                "<tool_call><function=create_order>"
                '<parameter=customer>A</parameter><parameter=items>["x"]</parameter>'
                "<parameter=total_thb>NaN</parameter></function></tool_call>"
            ),
            (
                "<tool_call><function=create_order>"
                '<parameter=customer>A</parameter><parameter=items>["x"]</parameter>'
                "<parameter=total_thb>Infinity</parameter></function></tool_call>"
            ),
            (
                "<tool_call><function=create_order>"
                '<parameter=customer>A</parameter><parameter=items>["x"]</parameter>'
                "<parameter=total_thb>1_000</parameter></function></tool_call>"
            ),
            # Invalid array / array item type / tuple instead of array
            (
                "<tool_call><function=create_order>"
                "<parameter=customer>A</parameter><parameter=items>[1, 2]</parameter>"
                "<parameter=total_thb>10</parameter></function></tool_call>"
            ),
            (
                "<tool_call><function=create_order>"
                "<parameter=customer>A</parameter><parameter=items>('a', 'b')</parameter>"
                "<parameter=total_thb>10</parameter></function></tool_call>"
            ),
            # Invalid nested object (missing required `branch` / wrong type)
            (
                "<tool_call><function=create_order>"
                '<parameter=customer>A</parameter><parameter=items>["x"]</parameter>'
                "<parameter=total_thb>10</parameter>"
                '<parameter=metadata>{"priority": 1}</parameter></function></tool_call>'
            ),
            # All-or-nothing atomicity: first valid, second invalid -> []
            (
                "<tool_call>\n<function=get_server_time>\n</function>\n</tool_call>\n"
                "<tool_call>\n<function=get_weather>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>"
            ),
        ],
    )
    def test_invalid_replies_return_empty_list(self, reply: Any) -> None:
        assert parse_tool_reply(reply, _thai_tools()) == []

    def test_empty_or_malformed_tools_argument(self) -> None:
        reply = "<tool_call>\n<function=get_server_time>\n</function>\n</tool_call>"
        # Explicit empty tools list rejects any tool call.
        assert parse_tool_reply(reply, []) == []
        # Malformed tools argument safely returns [].
        assert parse_tool_reply(reply, "not-valid-json") == []
        # None tools allows untyped parsing.
        calls = parse_tool_reply(reply, None)
        assert calls == [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_server_time", "arguments": "{}"},
            }
        ]
