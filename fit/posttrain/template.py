"""Configurable chat template rendering and exact assistant-only loss masking (no vocab resize)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, model_validator
from tokenizers import Tokenizer


class ChatTemplateConfig(BaseModel):
    """Plain-text role-header chat template using existing tokenizer BOS/EOS (zero vocab resize)."""

    preset: str = "auto_chat"
    system_header: str = "System:\n"
    user_header: str = "User:\n"
    assistant_header: str = "Assistant:\n"
    turn_separator: str = "\n"
    default_system_prompt: str | None = None
    add_bos: bool = True
    append_eos_to_assistant: bool = True
    stop_strings: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _fill_qwen_chat_headers(cls, values):
        if isinstance(values, Mapping) and values.get("preset") in ("qwen35_chat", "qwen35_hybrid"):
            defaults = TEMPLATE_PRESETS[values["preset"]]
            return {**{k: v for k, v in defaults.items() if k != "label"}, **values}
        return values

    def effective_stop_strings(self) -> list[str]:
        """Return explicit stop strings plus safe turn-boundary guards."""
        stops: list[str] = []
        for s in self.stop_strings:
            if s and s not in stops:
                stops.append(s)
        for hdr in (self.user_header, self.system_header):
            if hdr:
                candidate = f"{self.turn_separator}{hdr}" if self.turn_separator else hdr
                if candidate not in stops:
                    stops.append(candidate)
                stripped = hdr.strip()
                if stripped and f"\n{stripped}" not in stops:
                    stops.append(f"\n{stripped}")
        return stops


TEMPLATE_PRESETS: dict[str, dict[str, Any]] = {
    "qwen35_chat": {
        "preset": "qwen35_chat",
        "label": "Qwen3.5 chat (non-thinking)",
        "system_header": "<|im_start|>system\n",
        "user_header": "<|im_start|>user\n",
        "assistant_header": "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "turn_separator": "\n",
        "add_bos": False,
        "append_eos_to_assistant": True,
        "stop_strings": ["<|im_end|>", "<|im_start|>", "<|endoftext|>"],
    },
    "qwen35_hybrid": {
        "preset": "qwen35_hybrid",
        "label": "Qwen3.5 hybrid (thinking ON/OFF)",
        "system_header": "<|im_start|>system\n",
        "user_header": "<|im_start|>user\n",
        "assistant_header": "<|im_start|>assistant\n",
        "turn_separator": "\n",
        "add_bos": False,
        "append_eos_to_assistant": True,
        "stop_strings": ["<|im_end|>", "<|im_start|>", "<|endoftext|>"],
    },
    "auto_chat": {
        "preset": "auto_chat",
        "label": "Automatic · ChatML or FIT headers",
        "system_header": "System:\n",
        "user_header": "User:\n",
        "assistant_header": "Assistant:\n",
        "turn_separator": "\n",
        "add_bos": True,
        "append_eos_to_assistant": True,
    },
    "default_chat": {
        "preset": "default_chat",
        "label": "Default Chat (English Headers)",
        "system_header": "System:\n",
        "user_header": "User:\n",
        "assistant_header": "Assistant:\n",
        "turn_separator": "\n",
        "add_bos": True,
        "append_eos_to_assistant": True,
    },
    "thai_chat": {
        "preset": "thai_chat",
        "label": "Thai Chat (หัวข้อภาษาไทย)",
        "system_header": "ระบบ:\n",
        "user_header": "ผู้ใช้:\n",
        "assistant_header": "ผู้ช่วย:\n",
        "turn_separator": "\n",
        "add_bos": True,
        "append_eos_to_assistant": True,
    },
    "role_tags": {
        "preset": "role_tags",
        "label": "Bracket Role Tags",
        "system_header": "[system]\n",
        "user_header": "[user]\n",
        "assistant_header": "[assistant]\n",
        "turn_separator": "\n",
        "add_bos": True,
        "append_eos_to_assistant": True,
    },
}


@dataclass(slots=True)
class SpecialTokenIds:
    """Resolved special token IDs from an existing FIT tokenizer without mutating vocabulary."""

    bos_id: int
    eos_id: int
    pad_id: int
    bos_token: str
    eos_token: str
    pad_token: str
    vocab_size: int


@dataclass(slots=True)
class TokenSpan:
    """Per-token rendering and supervision metadata."""

    index: int
    token_id: int
    text: str
    role: str
    segment: str
    supervised: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "token_id": self.token_id,
            "text": self.text,
            "role": self.role,
            "segment": self.segment,
            "supervised": self.supervised,
        }


@dataclass(slots=True)
class RenderedConversation:
    """Tokenized conversation with exact assistant-only loss mask."""

    token_ids: list[int]
    loss_mask: list[int]
    spans: list[TokenSpan]
    rendered_text: str
    truncated: bool
    original_token_count: int
    special_ids: SpecialTokenIds

    @property
    def input_ids(self) -> list[int]:
        return self.token_ids[:-1]

    @property
    def targets(self) -> list[int]:
        return [
            self.token_ids[i] if self.loss_mask[i] == 1 else -100
            for i in range(1, len(self.token_ids))
        ]

    @property
    def supervised_tokens(self) -> int:
        return sum(self.loss_mask[1:]) if len(self.loss_mask) > 1 else 0


def resolve_special_token_ids(
    tokenizer: Tokenizer,
    special_tokens: Sequence[str] | None = None,
) -> SpecialTokenIds:
    """Resolve BOS, EOS, and PAD token IDs from an existing tokenizer without resizing vocab."""
    spec = list(special_tokens) if special_tokens else []

    def _find(candidates: list[str], default_id: int, default_tok: str) -> tuple[int, str]:
        for tok in candidates:
            if not tok:
                continue
            tid = tokenizer.token_to_id(tok)
            if tid is not None:
                return int(tid), tok
        decoded = tokenizer.id_to_token(default_id) or default_tok
        return int(default_id), str(decoded)

    bos_candidates = ([spec[0]] if len(spec) > 0 else []) + ["<|bos|>", "<s>", "<bos>"]
    eos_candidates = ([spec[1]] if len(spec) > 1 else []) + [
        "<|im_end|>",
        "<|eot_id|>",
        "<|eos|>",
        "</s>",
        "<eos>",
        "<|endoftext|>",
    ]
    pad_candidates = ([spec[2]] if len(spec) > 2 else []) + ["<|pad|>", "<pad>", "<|endoftext|>"]

    bos_id, bos_tok = _find(bos_candidates, 0, "<|bos|>")
    eos_id, eos_tok = _find(eos_candidates, 1, "<|eos|>")
    pad_id, pad_tok = _find(pad_candidates, 2, "<|pad|>")

    return SpecialTokenIds(
        bos_id=bos_id,
        eos_id=eos_id,
        pad_id=pad_id,
        bos_token=bos_tok,
        eos_token=eos_tok,
        pad_token=pad_tok,
        vocab_size=int(tokenizer.get_vocab_size()),
    )


def get_template_preset(name: str) -> ChatTemplateConfig:
    """Return a validated ChatTemplateConfig for a named preset."""
    if name not in TEMPLATE_PRESETS:
        raise ValueError(
            f"Unknown chat template preset {name!r}; expected one of {sorted(TEMPLATE_PRESETS)}"
        )
    data = {k: v for k, v in TEMPLATE_PRESETS[name].items() if k != "label"}
    return ChatTemplateConfig.model_validate(data)


def normalize_template(
    template: ChatTemplateConfig | Mapping[str, Any] | None,
) -> ChatTemplateConfig:
    """Convert mapping or None into a validated ChatTemplateConfig."""
    if template is None:
        return ChatTemplateConfig()
    if isinstance(template, ChatTemplateConfig):
        return template
    return ChatTemplateConfig.model_validate(dict(template))


def _decode_token_piece(tokenizer: Tokenizer, token_id: int, special_ids: SpecialTokenIds) -> str:
    if token_id == special_ids.bos_id:
        return special_ids.bos_token
    if token_id == special_ids.eos_id:
        return special_ids.eos_token
    if token_id == special_ids.pad_id:
        return special_ids.pad_token
    piece = tokenizer.decode([token_id], skip_special_tokens=False)
    if piece:
        return piece
    raw = tokenizer.id_to_token(token_id)
    return str(raw) if raw is not None else f"<id:{token_id}>"


def resolve_template(tokenizer, template):
    cfg = normalize_template(template)
    if cfg.preset != "auto_chat":
        return cfg
    if all(tokenizer.token_to_id(t) is not None for t in ("<|im_start|>", "<|im_end|>")):
        # Non-reasoning ChatML. The empty thinking prefix is part of the
        # masked header in both training and generation.
        prefix = (
            "<think>\n\n</think>\n\n"
            if all(tokenizer.token_to_id(t) is not None for t in ("<think>", "</think>"))
            else ""
        )
        return cfg.model_copy(
            update={
                "preset": "chatml",
                "add_bos": False,
                "system_header": "<|im_start|>system\n",
                "user_header": "<|im_start|>user\n",
                "assistant_header": "<|im_start|>assistant\n" + prefix,
                "turn_separator": "\n",
                "append_eos_to_assistant": True,
            }
        )
    return cfg.model_copy(update={"preset": "default_chat"})


def _encode_plain(tokenizer: Tokenizer, text: str) -> list[int]:
    if not text:
        return []
    return list(tokenizer.encode(text, add_special_tokens=False).ids)


def _prepare_messages(
    messages: Sequence[Mapping[str, Any]],
    template: ChatTemplateConfig,
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for msg in messages:
        role = str(msg.get("role", "")).strip().lower()
        content = str(msg.get("content", ""))
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"Unsupported chat role {role!r}; expected system, user, or assistant")
        out.append({"role": role, "content": content})
    if template.default_system_prompt and (not out or out[0]["role"] != "system"):
        out.insert(0, {"role": "system", "content": str(template.default_system_prompt)})
    return out


def render_conversation(
    messages: Sequence[Mapping[str, Any]],
    tokenizer: Tokenizer,
    template: ChatTemplateConfig | Mapping[str, Any] | None = None,
    *,
    special_tokens: Sequence[str] | None = None,
    max_seq_len: int | None = None,
    include_spans: bool = True,
) -> RenderedConversation:
    """Render a full conversation with exact assistant-only loss masking.

    - Prepends real BOS token ID when `add_bos=True` (never supervised).
    - Renders configurable headers (`system_header`, `user_header`, `assistant_header`) and
      `turn_separator` using existing tokenizer vocabulary (never resizes vocab).
    - Supervises ONLY assistant turn content tokens and the real terminating EOS token ID.
    - Ensures position 0 is never marked supervised so `sum(loss_mask)` equals the exact count
      of non-ignored (`!= -100`) targets in causal next-token prediction.
    """
    cfg = resolve_template(tokenizer, template)
    special_ids = resolve_special_token_ids(tokenizer, special_tokens=special_tokens)
    prepared = _prepare_messages(messages, cfg)

    token_ids: list[int] = []
    loss_mask: list[int] = []
    spans: list[TokenSpan] = []
    text_parts: list[str] = []

    def _emit_ids(ids: list[int], *, role: str, segment: str, supervised: bool, text: str) -> None:
        if text:
            text_parts.append(text)
        for tid in ids:
            idx = len(token_ids)
            eff_sup = bool(supervised and idx > 0)
            token_ids.append(int(tid))
            loss_mask.append(1 if eff_sup else 0)
            if include_spans:
                spans.append(
                    TokenSpan(
                        index=idx,
                        token_id=int(tid),
                        text=_decode_token_piece(tokenizer, int(tid), special_ids),
                        role=role,
                        segment=segment,
                        supervised=eff_sup,
                    )
                )

    if cfg.add_bos:
        _emit_ids(
            [special_ids.bos_id],
            role="special",
            segment="bos",
            supervised=False,
            text=special_ids.bos_token,
        )

    last_user = max((i for i, m in enumerate(prepared) if m["role"] == "user"), default=-1)
    for turn_idx, msg in enumerate(prepared):
        if turn_idx > 0 and cfg.turn_separator:
            sep_ids = _encode_plain(tokenizer, cfg.turn_separator)
            _emit_ids(
                sep_ids,
                role="separator",
                segment="separator",
                supervised=False,
                text=cfg.turn_separator,
            )

        role = msg["role"]
        content = msg["content"]

        if role == "system":
            header = cfg.system_header
            hdr_ids = _encode_plain(tokenizer, header)
            _emit_ids(hdr_ids, role="system", segment="header", supervised=False, text=header)
            cnt_ids = _encode_plain(tokenizer, content)
            _emit_ids(cnt_ids, role="system", segment="content", supervised=False, text=content)
        elif role == "user":
            header = cfg.user_header
            hdr_ids = _encode_plain(tokenizer, header)
            _emit_ids(hdr_ids, role="user", segment="header", supervised=False, text=header)
            cnt_ids = _encode_plain(tokenizer, content)
            _emit_ids(cnt_ids, role="user", segment="content", supervised=False, text=content)
        else:
            # Qwen3.5 removes reasoning delimiters from prior assistant turns.
            # Previous replies supply context only, matching inference prompts.
            history = cfg.preset in ("qwen35_chat", "qwen35_hybrid") and turn_idx < last_user
            if cfg.preset == "qwen35_hybrid" and not history:
                header = "<|im_start|>assistant\n"
                if content.startswith("<think>\n\n</think>\n\n"):
                    prefix = "<think>\n\n</think>\n\n"
                    sup_content = content[len(prefix) :]
                elif content.startswith("<think>\n"):
                    prefix = "<think>\n"
                    sup_content = content[len(prefix) :]
                else:
                    prefix = "<think>\n\n</think>\n\n"
                    sup_content = content
                full_hdr = header + prefix
                hdr_ids = _encode_plain(tokenizer, full_hdr)
                _emit_ids(hdr_ids, role="assistant", segment="header", supervised=False, text=full_hdr)
                cnt_ids = _encode_plain(tokenizer, sup_content)
                if (
                    "<tool_call>" in sup_content
                    and tokenizer.decode(cnt_ids, skip_special_tokens=False) != sup_content
                ):
                    raise ValueError(
                        "This tokenizer cannot preserve tool-call JSON. Use a byte-complete tokenizer."
                    )
                _emit_ids(
                    cnt_ids, role="assistant", segment="content", supervised=True, text=sup_content
                )
            else:
                header = "<|im_start|>assistant\n" if history else cfg.assistant_header
                hdr_ids = _encode_plain(tokenizer, header)
                _emit_ids(hdr_ids, role="assistant", segment="header", supervised=False, text=header)
                cnt_ids = _encode_plain(tokenizer, content)
                if (
                    "<tool_call>" in content
                    and tokenizer.decode(cnt_ids, skip_special_tokens=False) != content
                ):
                    raise ValueError(
                        "This tokenizer cannot preserve tool-call JSON. Use a byte-complete tokenizer."
                    )
                _emit_ids(
                    cnt_ids,
                    role="assistant",
                    segment="content",
                    supervised=not history,
                    text=content,
                )
            if cfg.append_eos_to_assistant:
                _emit_ids(
                    [special_ids.eos_id],
                    role="assistant",
                    segment="eos",
                    supervised=not history,
                    text=special_ids.eos_token,
                )

        if cfg.preset in ("chatml", "qwen35_chat", "qwen35_hybrid") and role != "assistant":
            _emit_ids(
                [special_ids.eos_id],
                role=role,
                segment="eos",
                supervised=False,
                text=special_ids.eos_token,
            )

    original_count = len(token_ids)
    truncated = False
    if max_seq_len is not None and len(token_ids) > int(max_seq_len):
        limit = max(2, int(max_seq_len))
        token_ids = token_ids[:limit]
        loss_mask = loss_mask[:limit]
        if include_spans:
            spans = spans[:limit]
        truncated = True

    return RenderedConversation(
        token_ids=token_ids,
        loss_mask=loss_mask,
        spans=spans,
        rendered_text="".join(text_parts),
        truncated=truncated,
        original_token_count=original_count,
        special_ids=special_ids,
    )


def render_prompt(
    messages: Sequence[Mapping[str, Any]],
    tokenizer: Tokenizer,
    template: ChatTemplateConfig | Mapping[str, Any] | None = None,
    *,
    special_tokens: Sequence[str] | None = None,
    max_prompt_tokens: int | None = None,
    enable_thinking: bool = False,
) -> tuple[list[int], str, SpecialTokenIds]:
    """Render prompt messages and append `assistant_header` ready for generation or DPO."""
    cfg = resolve_template(tokenizer, template)
    special_ids = resolve_special_token_ids(tokenizer, special_tokens=special_tokens)
    prepared = _prepare_messages(messages, cfg)

    base = render_conversation(
        prepared,
        tokenizer,
        cfg,
        special_tokens=special_tokens,
        max_seq_len=None,
        include_spans=False,
    )
    prompt_ids = list(base.token_ids)
    prompt_text = base.rendered_text

    if prepared and cfg.turn_separator:
        sep_ids = _encode_plain(tokenizer, cfg.turn_separator)
        prompt_ids.extend(sep_ids)
        prompt_text += cfg.turn_separator

    if cfg.assistant_header:
        if cfg.preset == "qwen35_hybrid" and cfg.assistant_header == "<|im_start|>assistant\n":
            prompt_header = (
                "<|im_start|>assistant\n<think>\n"
                if enable_thinking
                else "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        else:
            prompt_header = cfg.assistant_header
        ah_ids = _encode_plain(tokenizer, prompt_header)
        prompt_ids.extend(ah_ids)
        prompt_text += prompt_header

    if max_prompt_tokens is not None and len(prompt_ids) > int(max_prompt_tokens):
        limit = max(2, int(max_prompt_tokens))
        if cfg.add_bos and prompt_ids and prompt_ids[0] == special_ids.bos_id and limit > 1:
            prompt_ids = [special_ids.bos_id, *prompt_ids[-(limit - 1) :]]
        else:
            prompt_ids = prompt_ids[-limit:]

    return prompt_ids, prompt_text, special_ids


def render_dpo_pair(
    messages: Sequence[Mapping[str, Any]],
    chosen: str,
    rejected: str,
    tokenizer: Tokenizer,
    template: ChatTemplateConfig | Mapping[str, Any] | None = None,
    *,
    special_tokens: Sequence[str] | None = None,
    max_seq_len: int | None = None,
) -> dict[str, Any]:
    """Render a DPO preference pair sharing an identical prompt prefix and real assistant EOS."""
    cfg = resolve_template(tokenizer, template)
    empty_think = "<think>\n\n</think>\n\n"
    think_open = "<think>\n"
    use_think = False
    chosen_text = chosen
    rejected_text = rejected
    if cfg.preset == "qwen35_hybrid":
        c_think = chosen.startswith(think_open) and not chosen.startswith(empty_think)
        r_think = rejected.startswith(think_open) and not rejected.startswith(empty_think)
        if c_think and r_think:
            use_think = True
            chosen_text = chosen[len(think_open) :]
            rejected_text = rejected[len(think_open) :]
        else:
            chosen_text = chosen_text.removeprefix(empty_think)
            rejected_text = rejected_text.removeprefix(empty_think)

    prompt_ids, prompt_text, special_ids = render_prompt(
        messages,
        tokenizer,
        cfg,
        special_tokens=special_tokens,
        max_prompt_tokens=None,
        enable_thinking=use_think,
    )

    chosen_resp = _encode_plain(tokenizer, chosen_text)
    rejected_resp = _encode_plain(tokenizer, rejected_text)
    if cfg.append_eos_to_assistant:
        chosen_resp = [*chosen_resp, special_ids.eos_id]
        rejected_resp = [*rejected_resp, special_ids.eos_id]

    if max_seq_len is not None:
        limit = max(4, int(max_seq_len))
        # Ensure at least 1/3 of budget (or response length) is preserved for completions
        max_resp = max(len(chosen_resp), len(rejected_resp))
        if len(prompt_ids) + max_resp > limit:
            resp_reserve = min(max_resp, max(4, limit // 2))
            prompt_budget = max(2, limit - resp_reserve)
            if len(prompt_ids) > prompt_budget:
                if (
                    cfg.add_bos
                    and prompt_ids
                    and prompt_ids[0] == special_ids.bos_id
                    and prompt_budget > 1
                ):
                    prompt_ids = [special_ids.bos_id, *prompt_ids[-(prompt_budget - 1) :]]
                else:
                    prompt_ids = prompt_ids[-prompt_budget:]
            rem = max(1, limit - len(prompt_ids))
            chosen_resp = chosen_resp[:rem]
            rejected_resp = rejected_resp[:rem]

    chosen_ids = [*prompt_ids, *chosen_resp]
    chosen_mask = [0] * len(prompt_ids) + [1] * len(chosen_resp)
    rejected_ids = [*prompt_ids, *rejected_resp]
    rejected_mask = [0] * len(prompt_ids) + [1] * len(rejected_resp)

    return {
        "prompt_ids": prompt_ids,
        "prompt_text": prompt_text,
        "chosen_ids": chosen_ids,
        "chosen_mask": chosen_mask,
        "rejected_ids": rejected_ids,
        "rejected_mask": rejected_mask,
        "special_ids": special_ids,
    }


def build_mask_preview(
    messages: Sequence[Mapping[str, Any]],
    tokenizer: Tokenizer,
    template: ChatTemplateConfig | Mapping[str, Any] | None = None,
    *,
    special_tokens: Sequence[str] | None = None,
    max_seq_len: int | None = None,
) -> dict[str, Any]:
    """Return exact token-level mask preview matching SFT training target supervision."""
    cfg = resolve_template(tokenizer, template)
    rendered = render_conversation(
        messages,
        tokenizer,
        cfg,
        special_tokens=special_tokens,
        max_seq_len=max_seq_len,
        include_spans=True,
    )
    total = len(rendered.token_ids)
    sup = rendered.supervised_tokens
    masked = total - sup
    return {
        "template": cfg.model_dump(mode="json"),
        "rendered_text": rendered.rendered_text,
        "tokens": [span.to_dict() for span in rendered.spans],
        "summary": {
            "total_tokens": total,
            "original_token_count": rendered.original_token_count,
            "supervised_tokens": sup,
            "masked_tokens": masked,
            "supervised_ratio": round(sup / total, 4) if total > 0 else 0.0,
            "truncated": rendered.truncated,
            "bos_token_id": rendered.special_ids.bos_id,
            "bos_token": rendered.special_ids.bos_token,
            "eos_token_id": rendered.special_ids.eos_id,
            "eos_token": rendered.special_ids.eos_token,
            "pad_token_id": rendered.special_ids.pad_id,
            "pad_token": rendered.special_ids.pad_token,
            "vocab_size": rendered.special_ids.vocab_size,
            "vocab_resized": False,
        },
    }


__all__ = [
    "TEMPLATE_PRESETS",
    "ChatTemplateConfig",
    "RenderedConversation",
    "SpecialTokenIds",
    "TokenSpan",
    "build_mask_preview",
    "get_template_preset",
    "normalize_template",
    "render_conversation",
    "render_dpo_pair",
    "render_prompt",
    "resolve_special_token_ids",
]
