"""Unit tests for qwen35_hybrid template masking, mmproj GGUF export, and Qwen3.5 Modelfile generation."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import render_jinja_template

from fit.export.gguf_export import (
    _build_modelfile_text,
    _has_vision_encoder,
    _is_qwen35_arch,
    export_gguf,
)
from fit.posttrain.data import load_sft_jsonl
from fit.posttrain.dpo import RenderedDPOPair, _precompute_reference_scores
from fit.posttrain.qwen_tools import render_tool_messages
from fit.posttrain.template import (
    get_template_preset,
    render_conversation,
    render_dpo_pair,
    render_prompt,
)

_QWEN35_ENV = os.environ.get("FIT_LOCAL_QWEN35_DIR", "").strip()
QWEN35_DIR = Path(_QWEN35_ENV) if _QWEN35_ENV else None
HAS_LOCAL_QWEN35 = bool(
    QWEN35_DIR
    and (QWEN35_DIR / "tokenizer.json").is_file()
    and (QWEN35_DIR / "chat_template.jinja").is_file()
)


def _qwen_assets() -> tuple[Tokenizer, str]:
    tok = Tokenizer.from_file(str(QWEN35_DIR / "tokenizer.json"))
    jinja = (QWEN35_DIR / "chat_template.jinja").read_text(encoding="utf-8")
    return tok, jinja


@pytest.mark.skipif(not HAS_LOCAL_QWEN35, reason="Local Qwen3.5-4B reference files missing")
def test_qwen35_hybrid_thinking_on_and_off_parity() -> None:
    tok, jinja = _qwen_assets()
    cfg = get_template_preset("qwen35_hybrid")

    # 1. Thinking OFF text conversation
    msgs_off = [
        {"role": "user", "content": "สวัสดี ตอบสั้น ๆ"},
        {"role": "assistant", "content": "<think>\n\n</think>\n\nสวัสดีครับ"},
    ]
    rendered_off = render_conversation(msgs_off, tok, cfg, include_spans=True)
    hf_off = render_jinja_template(
        [[{"role": "user", "content": "สวัสดี ตอบสั้น ๆ"}, {"role": "assistant", "content": "สวัสดีครับ"}]],
        chat_template=jinja,
        enable_thinking=False,
    )[0][0].rstrip("\n")
    assert rendered_off.token_ids == tok.encode(hf_off, add_special_tokens=False).ids
    sup_off = "".join(s.text for s in rendered_off.spans if s.supervised)
    assert sup_off == "สวัสดีครับ<|im_end|>"

    # 2. Thinking ON text conversation
    msgs_on = [
        {"role": "user", "content": "17 * 8 เท่าไร"},
        {"role": "assistant", "content": "<think>\n17 * 8 = 80 + 56 = 136.\n</think>\n\n136"},
    ]
    rendered_on = render_conversation(msgs_on, tok, cfg, include_spans=True)
    hf_on = render_jinja_template(
        [msgs_on],
        chat_template=jinja,
        enable_thinking=True,
    )[0][0].rstrip("\n")
    assert rendered_on.token_ids == tok.encode(hf_on, add_special_tokens=False).ids
    sup_on = "".join(s.text for s in rendered_on.spans if s.supervised)
    assert sup_on == "17 * 8 = 80 + 56 = 136.\n</think>\n\n136<|im_end|>"

    # 3. Multi-turn tool call with reasoning_content preserved
    tools = [
        {
            "type": "function",
            "function": {
                "name": "tool_call",
                "description": "Invoke deferred tools",
                "parameters": {
                    "type": "object",
                    "properties": {"calls": {"type": "array"}},
                    "required": ["calls"],
                },
            },
        }
    ]
    tool_msgs = [
        {"role": "system", "content": "Use tool_call for deferred tools."},
        {"role": "user", "content": "ตรวจพัสดุ PQ-1"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Need to call track via tool_call.",
            "tool_calls": [
                {
                    "type": "function",
                    "id": "c1",
                    "function": {
                        "name": "tool_call",
                        "arguments": {"calls": [{"name": "track", "arguments": {"id": "PQ-1"}}]},
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": '{"status": "in_transit"}'},
        {
            "role": "assistant",
            "content": "พัสดุ PQ-1 อยู่ระหว่างจัดส่งครับ",
            "reasoning_content": "Tool returned in_transit; reply in Thai.",
        },
    ]
    compiled = render_tool_messages(tool_msgs, tools, keep_thinking=True)
    rendered_tool = render_conversation(compiled, tok, cfg, include_spans=True)
    hf_tool = render_jinja_template([tool_msgs], tools=tools, chat_template=jinja, enable_thinking=True)[0][0].rstrip("\n")
    assert rendered_tool.token_ids == tok.encode(hf_tool, add_special_tokens=False).ids
    sup_tool = "".join(s.text for s in rendered_tool.spans if s.supervised)
    assert sup_tool == "Tool returned in_transit; reply in Thai.\n</think>\n\nพัสดุ PQ-1 อยู่ระหว่างจัดส่งครับ<|im_end|>"

    # 4. render_prompt defaults to empty thinking header for non-thinking eval parity
    _pids, ptxt, _sids = render_prompt([{"role": "user", "content": "สวัสดี"}], tok, cfg)
    assert ptxt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")

    # 5. render_dpo_pair supports both thinking-ON and thinking-OFF pairs in qwen35_hybrid
    dpo_on = render_dpo_pair(
        [{"role": "user", "content": "17 * 8 เท่าไร"}],
        "<think>\n17 * 8 = 136\n</think>\n\nคำตอบคือ 136 ครับ",
        "<think>\n17 * 8 = 126\n</think>\n\nคำตอบคือ 126",
        tok,
        cfg,
    )
    assert dpo_on["prompt_text"].endswith("<|im_start|>assistant\n<think>\n")
    assert tok.decode(dpo_on["chosen_ids"], skip_special_tokens=False).endswith(
        "<|im_start|>assistant\n<think>\n17 * 8 = 136\n</think>\n\nคำตอบคือ 136 ครับ<|im_end|>"
    )
    dpo_off = render_dpo_pair(
        [{"role": "user", "content": "สวัสดี"}],
        "สวัสดีครับ",
        "สวัสดี你好",
        tok,
        cfg,
    )
    assert dpo_off["prompt_text"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert tok.decode(dpo_off["chosen_ids"], skip_special_tokens=False).endswith(
        "<|im_start|>assistant\n<think>\n\n</think>\n\nสวัสดีครับ<|im_end|>"
    )


@pytest.mark.skipif(not HAS_LOCAL_QWEN35, reason="Local Qwen3.5-4B reference files missing")
def test_load_sft_jsonl_qwen35_hybrid_keeps_thinking(tmp_path: Path) -> None:
    ds = tmp_path / "hybrid.jsonl"
    row = {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "ping",
                    "description": "Ping host",
                    "parameters": {"type": "object", "properties": {"host": {"type": "string"}}, "required": ["host"]},
                },
            }
        ],
        "messages": [
            {"role": "user", "content": "ping example.com"},
            {
                "role": "assistant",
                "reasoning_content": "Call ping tool.",
                "content": "",
                "tool_calls": [{"type": "function", "id": "c1", "function": {"name": "ping", "arguments": {"host": "example.com"}}}],
            },
        ],
    }
    ds.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    loaded = load_sft_jsonl(ds, template_preset="qwen35_hybrid")
    assert loaded[0].messages[-1]["content"].startswith("<think>\nCall ping tool.\n</think>\n\n<tool_call>\n")


def test_gguf_export_mmproj_and_qwen35_modelfile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hf_dir = tmp_path / "hf_model"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5",
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "vision_config": {"depth": 24, "hidden_size": 1024},
            }
        ),
        encoding="utf-8",
    )
    (hf_dir / "model.safetensors").write_bytes(b"fake")

    assert _has_vision_encoder(hf_dir) is True
    assert _is_qwen35_arch(hf_dir) is True

    modelfile_txt = _build_modelfile_text("model-Q4_K_M.gguf", is_qwen35=True, mmproj_name="mmproj-BF16.gguf")
    assert "FROM ./model-Q4_K_M.gguf\nFROM ./mmproj-BF16.gguf\n" in modelfile_txt
    assert "TEMPLATE {{ .Prompt }}\n" in modelfile_txt
    assert "RENDERER qwen3.5\n" in modelfile_txt
    assert "PARSER qwen3.5\n" in modelfile_txt
    assert "PARAMETER presence_penalty 1.5\n" in modelfile_txt
    assert "num_ctx" not in modelfile_txt

    # Fake llama.cpp converter & quantizer
    calls: list[list[str]] = []

    def fake_detect(_dir: Path | None = None) -> dict[str, Any]:
        return {
            "available": True,
            "converter_script": str(tmp_path / "convert_hf_to_gguf.py"),
            "quantize_binary": str(tmp_path / "llama-quantize.exe"),
            "missing": [],
        }

    def fake_run(cmd: list[str], **_kwargs: Any) -> SimpleNamespace:
        calls.append(cmd)
        if "--outfile" in cmd:
            out_file = Path(cmd[cmd.index("--outfile") + 1])
            out_file.write_bytes(b"gguf-bytes")
        elif cmd[0].endswith("llama-quantize.exe"):
            Path(cmd[2]).write_bytes(b"quant-bytes")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("fit.export.gguf_export.detect_llama_cpp", fake_detect)
    monkeypatch.setattr("fit.export.gguf_export.subprocess.run", fake_run)

    out_dir = tmp_path / "out"
    res = export_gguf(hf_dir, None, out_dir, quantizations=("BF16", "Q8_0", "Q4_K_M"))
    assert res["available"] is True
    assert "mmproj" in res["outputs"]
    assert any("--mmproj" in c for c in calls)
    mf = (out_dir / "Modelfile").read_text(encoding="utf-8")
    mf_q8 = (out_dir / "Modelfile.q8_0").read_text(encoding="utf-8")
    assert "FROM ./model-Q4_K_M.gguf\nFROM ./mmproj-BF16.gguf\n" in mf
    assert "FROM ./model-Q8_0.gguf\nFROM ./mmproj-BF16.gguf\n" in mf_q8
    assert "RENDERER qwen3.5" in mf and "PARSER qwen3.5" in mf
    assert "RENDERER qwen3.5" in mf_q8 and "PARSER qwen3.5" in mf_q8


def test_precompute_reference_scores_restores_training_mode() -> None:
    class _DummyLM(torch.nn.Module):
        def forward(
            self,
            input_ids: torch.Tensor,
            *,
            doc_ids: torch.Tensor | None = None,
            compute_loss: bool = False,
            return_logits: bool = True,
        ) -> SimpleNamespace:
            _ = (doc_ids, compute_loss, return_logits)
            logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], 8, device=input_ids.device)
            return SimpleNamespace(logits=logits)

    pair = RenderedDPOPair(
        chosen_input_ids=[1, 2, 3],
        chosen_targets=[-100, 2, 3],
        rejected_input_ids=[1, 2, 4],
        rejected_targets=[-100, 2, 4],
        pad_id=0,
    )
    m_train = _DummyLM().train()
    _precompute_reference_scores(
        m_train,  # type: ignore[arg-type]
        [pair],
        batch_size=1,
        pad_id=0,
        device=torch.device("cpu"),
        average_log_prob=False,
        sequential=True,
    )
    assert m_train.training is True
    assert pair.ref_chosen_logp is not None and pair.ref_rejected_logp is not None

    m_eval = _DummyLM().eval()
    _precompute_reference_scores(
        m_eval,  # type: ignore[arg-type]
        [pair],
        batch_size=1,
        pad_id=0,
        device=torch.device("cpu"),
        average_log_prob=False,
        sequential=True,
    )
    assert m_eval.training is False
