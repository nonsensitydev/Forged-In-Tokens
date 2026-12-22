"""Real multi-turn conversational generation and persisted checkpoint-to-checkpoint comparison."""

from __future__ import annotations

import json
import math
import os
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import BaseModel, Field

from fit.core.progress import ProgressCallback, ProgressTracker
from fit.posttrain.checkpoints import (
    LoadedCheckpoint,
    inspect_checkpoint_capabilities,
    load_model_for_posttrain,
    resolve_checkpoint,
)
from fit.posttrain.qlora import NF4Linear
from fit.posttrain.sft import _poll_cancel_requested
from fit.posttrain.template import (
    ChatTemplateConfig,
    render_conversation,
    render_prompt,
    resolve_special_token_ids,
    resolve_template,
)

_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: OrderedDict[tuple[str, float, str, str, str, bool], LoadedCheckpoint] = OrderedDict()
_MAX_CACHED_MODELS = 2


def clear_model_cache() -> None:
    """Release cached inference models (useful in tests or when freeing VRAM)."""
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()


def _get_cached_checkpoint(
    project_dir: Path,
    *,
    checkpoint_id: str | None = None,
    checkpoint_path: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
    device: str = "auto",
    dtype: str = "auto",
    use_mtp: bool = False,
) -> LoadedCheckpoint:
    info = resolve_checkpoint(
        project_dir, checkpoint_id=checkpoint_id, checkpoint_path=checkpoint_path
    )
    caps = info.capabilities or inspect_checkpoint_capabilities(info.path, info.posttrain_meta)
    load_native_mtp = bool(use_mtp and caps.get("native_mtp_available"))
    for marker in ("model.pt", "adapter_weights.pt", "pretrained_manifest.json"):
        cand = info.path / marker
        if cand.is_file():
            mtime = cand.stat().st_mtime
            break
    else:
        mtime = 0.0
    key = (
        str(info.path),
        mtime,
        str(device or "auto"),
        str(dtype or "auto"),
        str(tokenizer_path or ""),
        load_native_mtp,
    )
    with _CACHE_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            _MODEL_CACHE.move_to_end(key)
            return cached
        # Make room before loading a replacement. Retaining two large GPU
        # models defeats the memory savings of a quantized adapter.
        if (device or "auto") != "cpu":
            for old_key in list(_MODEL_CACHE):
                if _MODEL_CACHE[old_key].device.type == "cuda":
                    del _MODEL_CACHE[old_key]

    quantize = False
    manifest = info.path / "pretrained_manifest.json"
    if (
        manifest.is_file()
        and (device or "auto") == "auto"
        and (dtype or "auto") == "auto"
        and torch.cuda.is_available()
    ):
        # Only automatic previews may trade precision for memory. Keep
        # explicitly selected precision/device and saved adapter modes intact.
        size = json.loads(manifest.read_text("utf8")).get("total_bytes", 0)
        free, _ = torch.cuda.mem_get_info(0)
        quantize = size + (2 << 30) > free

    arch_overrides: dict[str, Any] | None = None
    if load_native_mtp:
        arch_overrides = {"mtp_num_predict": max(2, int(caps.get("mtp_num_predict") or 2))}

    try:
        loaded = load_model_for_posttrain(
            project_dir,
            checkpoint_id=info.id,
            checkpoint_path=info.path,
            quantize_4bit=quantize,
            tokenizer_path=tokenizer_path,
            device=device,
            dtype=dtype,
            arch_overrides=arch_overrides,
        )
    except Exception:
        if arch_overrides is None:
            raise
        loaded = load_model_for_posttrain(
            project_dir,
            checkpoint_id=info.id,
            checkpoint_path=info.path,
            quantize_4bit=quantize,
            tokenizer_path=tokenizer_path,
            device=device,
            dtype=dtype,
        )
    loaded.model.eval()
    with _CACHE_LOCK:
        _MODEL_CACHE[key] = loaded
        _MODEL_CACHE.move_to_end(key)
        while len(_MODEL_CACHE) > _MAX_CACHED_MODELS:
            _MODEL_CACHE.popitem(last=False)
    return loaded


class GenerationConfig(BaseModel):
    """Sampling and stopping settings for conversational generation."""

    max_new_tokens: int = Field(default=128, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0.0, le=5.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    top_k: int = Field(default=40, ge=0, le=10000)
    min_p: float = Field(default=0.0, ge=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, ge=0.5, le=5.0)
    seed: int | None = 1337
    device: str = "auto"
    dtype: str = "auto"
    use_cache: bool = True
    use_mtp: bool = False
    mtp_steps: int = Field(default=1, ge=1, le=8)
    thinking_level: Literal["off", "low", "medium", "high"] = "off"


_THINKING_GUIDANCE: dict[str, str] = {
    "low": "Think briefly and concisely inside <think>...</think> (2-4 short steps), then give a clear final answer.",
    "medium": "Reason step by step inside <think>...</think>, verify key steps, then provide a clear final answer.",
    "high": "Think thoroughly and carefully inside <think>...</think>, double-check all calculations and edge cases, then give a clear final answer.",
}


def _split_thinking(reply: str, thinking_active: bool) -> tuple[str, str]:
    """Extract optional <think>...</think> reasoning from generated reply."""
    text = reply
    if "</think>" in text:
        before, after = text.split("</think>", 1)
        reasoning = before.split("<think>")[-1].strip()
        return reasoning, after.strip()
    if thinking_active and text.strip():
        return text.lstrip("<think>").strip(), ""
    return "", text.strip()


def _resolve_effective_template(
    loaded: LoadedCheckpoint,
    template: ChatTemplateConfig | Mapping[str, Any] | None,
) -> ChatTemplateConfig:
    if template is not None:
        return resolve_template(loaded.tokenizer, template)
    if loaded.posttrain_meta and isinstance(loaded.posttrain_meta.get("chat_template"), dict):
        return resolve_template(loaded.tokenizer, loaded.posttrain_meta["chat_template"])
    model_type = str(
        (loaded.pretrained_manifest or {}).get("model_type")
        or (loaded.posttrain_meta or {}).get("model_type")
        or ""
    ).lower()
    if model_type in ("qwen3_5", "qwen3_5_text"):
        return resolve_template(loaded.tokenizer, ChatTemplateConfig(preset="qwen35_chat"))
    return resolve_template(loaded.tokenizer, ChatTemplateConfig(preset="auto_chat"))


def _trim_stop_strings(text: str, stop_strings: Sequence[str]) -> tuple[str, str | None]:
    earliest_idx: int | None = None
    matched: str | None = None
    for stop in stop_strings:
        if not stop:
            continue
        idx = text.find(stop)
        if idx >= 0 and (earliest_idx is None or idx < earliest_idx):
            earliest_idx = idx
            matched = stop
    if earliest_idx is not None:
        return text[:earliest_idx], matched
    return text, None


def _generate_with_loaded(
    loaded: LoadedCheckpoint,
    messages: Sequence[Mapping[str, Any]],
    *,
    template: ChatTemplateConfig,
    gen_cfg: GenerationConfig,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    msg_list = [{"role": str(m["role"]), "content": str(m["content"])} for m in messages]
    thinking_level = str(getattr(gen_cfg, "thinking_level", "off") or "off").lower()
    thinking_active = thinking_level in ("low", "medium", "high")
    eff_system = str(system_prompt).strip() if system_prompt else ""
    if thinking_active and thinking_level in _THINKING_GUIDANCE:
        guide = _THINKING_GUIDANCE[thinking_level]
        eff_system = f"{eff_system}\n\n{guide}" if eff_system else guide
    if eff_system:
        if msg_list and msg_list[0]["role"] == "system":
            if thinking_active and _THINKING_GUIDANCE[thinking_level] not in msg_list[0]["content"]:
                msg_list[0] = {
                    "role": "system",
                    "content": msg_list[0]["content"].rstrip() + "\n\n" + _THINKING_GUIDANCE[thinking_level],
                }
        else:
            msg_list.insert(0, {"role": "system", "content": eff_system})
    if not msg_list:
        raise ValueError("Chat generation requires at least one message.")

    eff_template = template
    if thinking_active and "<think>\n\n</think>" in eff_template.assistant_header:
        eff_template = eff_template.model_copy(
            update={"assistant_header": eff_template.assistant_header.replace("<think>\n\n</think>\n\n", "<think>\n")}
        )

    max_ctx = int(loaded.config.data.packing.seq_len)
    max_new = max(1, min(int(gen_cfg.max_new_tokens), max(1, max_ctx - 2)))
    max_prompt_len = max(2, max_ctx - max_new)
    special_tokens = list(loaded.config.data.tokenizer.special_tokens)

    prompt_ids, prompt_text, special_ids = render_prompt(
        msg_list,
        loaded.tokenizer,
        eff_template,
        special_tokens=special_tokens,
        max_prompt_tokens=max_prompt_len,
    )

    inp = torch.tensor([prompt_ids], dtype=torch.long, device=loaded.device)
    seq, _, telemetry = loaded.model.generate_with_telemetry(
        inp,
        max_new_tokens=max_new,
        temperature=float(gen_cfg.temperature),
        top_p=float(gen_cfg.top_p),
        top_k=int(gen_cfg.top_k),
        min_p=float(gen_cfg.min_p),
        repetition_penalty=float(gen_cfg.repetition_penalty),
        eos_token_id=special_ids.eos_id,
        seed=gen_cfg.seed,
        return_token_probs=False,
        use_cache=bool(gen_cfg.use_cache),
        use_mtp=bool(gen_cfg.use_mtp),
        mtp_steps=int(gen_cfg.mtp_steps),
    )

    raw_gen_ids = [int(x) for x in seq[0, len(prompt_ids) :].tolist()]
    stopped_by = "max_new_tokens"
    reply_ids = list(raw_gen_ids)
    if special_ids.eos_id in reply_ids:
        eos_pos = reply_ids.index(special_ids.eos_id)
        reply_ids = reply_ids[:eos_pos]
        stopped_by = "eos"

    # Qwen uses special tokens to delimit native structured function calls.
    reply_text = loaded.tokenizer.decode(reply_ids, skip_special_tokens=eff_template.preset != "qwen35_chat")
    trimmed_text, stop_hit = _trim_stop_strings(reply_text, eff_template.effective_stop_strings())
    if stop_hit is not None:
        reply_text = trimmed_text
        if stopped_by != "eos":
            stopped_by = "stop_string"

    reasoning_content, clean_reply = _split_thinking(reply_text, thinking_active)
    final_reply = clean_reply if (reasoning_content and clean_reply) else (clean_reply or reply_text)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    total_latency_s = round(max(1e-6, latency_ms / 1000.0), 3)
    updated_messages = [*msg_list, {"role": "assistant", "content": final_reply}]

    return {
        "checkpoint_id": loaded.checkpoint_id,
        "checkpoint_path": str(loaded.checkpoint_dir),
        "stage": (loaded.posttrain_meta or {}).get("stage", "pretrained"),
        "reply": final_reply,
        "reasoning_content": reasoning_content or None,
        "thinking_level": thinking_level,
        "messages": updated_messages,
        "prompt_text": prompt_text,
        "prompt_tokens": len(prompt_ids),
        "generated_token_ids": raw_gen_ids,
        "quantized": any(isinstance(mod, NF4Linear) for mod in loaded.model.modules()),
        "num_generated_tokens": len(raw_gen_ids),
        "completion_tokens": len(raw_gen_ids),
        "stopped_by": stopped_by,
        "eos_token_id": special_ids.eos_id,
        "latency_ms": round(latency_ms, 2),
        "total_latency_s": total_latency_s,
        "ttft_ms": telemetry["ttft_ms"],
        "tokens_per_sec": telemetry["tokens_per_sec"],
        "peak_vram_gb": telemetry["peak_vram_gb"],
        "vram_allocated_gb": telemetry["vram_allocated_gb"],
        "mtp_requested": telemetry["mtp_requested"],
        "mtp_active": telemetry["mtp_active"],
        "mtp_steps": telemetry["mtp_steps"],
        "mtp_accepted_tokens": telemetry["mtp_accepted_tokens"],
        "mtp_total_drafts": telemetry["mtp_total_drafts"],
        "mtp_acceptance_rate": telemetry["mtp_acceptance_rate"],
        "mtp_note": telemetry["mtp_note"],
        "template": template.model_dump(mode="json"),
    }


def generate_chat_reply(
    project_dir: Path | str,
    messages: Sequence[Mapping[str, Any]],
    *,
    checkpoint_id: str | None = None,
    checkpoint_path: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
    template: ChatTemplateConfig | Mapping[str, Any] | None = None,
    system_prompt: str | None = None,
    generation: GenerationConfig | Mapping[str, Any] | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Run real multi-turn conversational generation against a FIT checkpoint."""
    proj = Path(project_dir).resolve()
    gen_cfg = (
        generation
        if isinstance(generation, GenerationConfig)
        else GenerationConfig.model_validate(dict(generation or {}))
    )
    if use_cache:
        loaded = _get_cached_checkpoint(
            proj,
            checkpoint_id=checkpoint_id,
            checkpoint_path=checkpoint_path,
            tokenizer_path=tokenizer_path,
            device=gen_cfg.device,
            dtype=gen_cfg.dtype,
            use_mtp=bool(gen_cfg.use_mtp),
        )
    else:
        loaded = load_model_for_posttrain(
            proj,
            checkpoint_id=checkpoint_id,
            checkpoint_path=checkpoint_path,
            tokenizer_path=tokenizer_path,
            device=gen_cfg.device,
            dtype=gen_cfg.dtype,
        )
        loaded.model.eval()

    eff_template = _resolve_effective_template(loaded, template)
    return _generate_with_loaded(
        loaded,
        messages,
        template=eff_template,
        gen_cfg=gen_cfg,
        system_prompt=system_prompt,
    )


def generate_raw_completion(
    project_dir: Path | str,
    prompt: str,
    *,
    checkpoint_id: str | None = None,
    checkpoint_path: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
    generation: GenerationConfig | Mapping[str, Any] | None = None,
    top_logprobs: int = 5,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Run raw prompt completion with token probabilities and MTP/VRAM telemetry on any FIT checkpoint."""
    proj = Path(project_dir).resolve()
    gen_cfg = (
        generation
        if isinstance(generation, GenerationConfig)
        else GenerationConfig.model_validate(dict(generation or {}))
    )
    if use_cache:
        loaded = _get_cached_checkpoint(
            proj,
            checkpoint_id=checkpoint_id,
            checkpoint_path=checkpoint_path,
            tokenizer_path=tokenizer_path,
            device=gen_cfg.device,
            dtype=gen_cfg.dtype,
            use_mtp=bool(gen_cfg.use_mtp),
        )
    else:
        loaded = load_model_for_posttrain(
            proj,
            checkpoint_id=checkpoint_id,
            checkpoint_path=checkpoint_path,
            tokenizer_path=tokenizer_path,
            device=gen_cfg.device,
            dtype=gen_cfg.dtype,
        )
        loaded.model.eval()

    special_ids = resolve_special_token_ids(
        loaded.tokenizer, special_tokens=list(loaded.config.data.tokenizer.special_tokens)
    )
    enc = loaded.tokenizer.encode(prompt, add_special_tokens=False)
    prompt_ids = list(enc.ids)
    is_hf_pretrained = loaded.pretrained_manifest is not None
    if not prompt_ids:
        prompt_ids = [special_ids.bos_id]
    elif not is_hf_pretrained and prompt_ids[0] != special_ids.bos_id:
        prompt_ids = [special_ids.bos_id, *prompt_ids]

    max_ctx = int(loaded.config.data.packing.seq_len)
    max_new = max(1, min(int(gen_cfg.max_new_tokens), max(1, max_ctx - 2)))
    if len(prompt_ids) > max(1, max_ctx - max_new):
        prompt_ids = prompt_ids[-(max(1, max_ctx - max_new)) :]

    inp = torch.tensor([prompt_ids], dtype=torch.long, device=loaded.device)
    seq, stats, telemetry = loaded.model.generate_with_telemetry(
        inp,
        max_new_tokens=max_new,
        temperature=float(gen_cfg.temperature),
        top_p=float(gen_cfg.top_p),
        top_k=int(gen_cfg.top_k),
        min_p=float(gen_cfg.min_p),
        repetition_penalty=float(gen_cfg.repetition_penalty),
        eos_token_id=special_ids.eos_id,
        seed=gen_cfg.seed,
        return_token_probs=True,
        top_logprobs=max(1, min(10, int(top_logprobs))),
        use_cache=bool(gen_cfg.use_cache),
        use_mtp=bool(gen_cfg.use_mtp),
        mtp_steps=int(gen_cfg.mtp_steps),
    )

    gen_ids = [int(x) for x in seq[0, len(prompt_ids) :].tolist()]
    stopped_by = "eos" if special_ids.eos_id in gen_ids else "max_new_tokens"
    gen_text = loaded.tokenizer.decode(gen_ids, skip_special_tokens=True)

    for entry in stats:
        entry["text"] = loaded.tokenizer.decode([entry["token_id"]], skip_special_tokens=False)
        for top_item in entry["top_k"]:
            top_item["text"] = loaded.tokenizer.decode(
                [top_item["token_id"]], skip_special_tokens=False
            )

    return {
        "checkpoint": str(loaded.checkpoint_dir),
        "checkpoint_id": loaded.checkpoint_id,
        "stage": (loaded.posttrain_meta or {}).get("stage", "pretrained"),
        "prompt": prompt,
        "generated_text": gen_text,
        "full_text": prompt + gen_text,
        "tokens": stats,
        "quantized": any(isinstance(mod, NF4Linear) for mod in loaded.model.modules()),
        "stopped_by": stopped_by,
        "prompt_tokens": telemetry["prompt_tokens"],
        "completion_tokens": telemetry["completion_tokens"],
        "num_generated_tokens": telemetry["completion_tokens"],
        "ttft_ms": telemetry["ttft_ms"],
        "total_latency_s": telemetry["total_latency_s"],
        "latency_ms": telemetry["latency_ms"],
        "tokens_per_sec": telemetry["tokens_per_sec"],
        "peak_vram_gb": telemetry["peak_vram_gb"],
        "vram_allocated_gb": telemetry["vram_allocated_gb"],
        "mtp_requested": telemetry["mtp_requested"],
        "mtp_active": telemetry["mtp_active"],
        "mtp_steps": telemetry["mtp_steps"],
        "mtp_accepted_tokens": telemetry["mtp_accepted_tokens"],
        "mtp_total_drafts": telemetry["mtp_total_drafts"],
        "mtp_acceptance_rate": telemetry["mtp_acceptance_rate"],
        "mtp_note": telemetry["mtp_note"],
    }


def _normalize_eval_prompts(prompts: Sequence[Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(prompts):
        if isinstance(item, str):
            text = item.strip()
            if not text:
                continue
            normalized.append(
                {
                    "id": f"prompt_{idx + 1}",
                    "messages": [{"role": "user", "content": text}],
                    "reference": None,
                }
            )
        elif isinstance(item, Mapping):
            pid = str(item.get("id") or f"prompt_{idx + 1}")
            ref = item.get("reference")
            if "messages" in item and isinstance(item["messages"], list):
                msgs = [
                    {"role": str(m["role"]).strip().lower(), "content": str(m["content"])}
                    for m in item["messages"]
                ]
                # If caller passed full conversation ending in assistant, split out reference
                if msgs and msgs[-1]["role"] == "assistant":
                    if ref is None:
                        ref = msgs[-1]["content"]
                    msgs = msgs[:-1]
            elif "prompt" in item:
                msgs = [{"role": "user", "content": str(item["prompt"])}]
            else:
                raise ValueError(f"Eval prompt[{idx}] must have 'messages' or 'prompt'")
            if not msgs:
                raise ValueError(f"Eval prompt[{idx}] has empty prompt messages")
            normalized.append(
                {
                    "id": pid,
                    "messages": msgs,
                    "reference": str(ref) if isinstance(ref, str) and ref.strip() else None,
                }
            )
        else:
            raise TypeError(f"Unsupported prompt entry at index {idx}: {type(item).__name__}")
    if not normalized:
        raise ValueError("Provide at least one non-empty prompt for checkpoint comparison.")
    return normalized


@torch.no_grad()
def _score_reference_nll(
    loaded: LoadedCheckpoint,
    messages: list[dict[str, str]],
    reference: str,
    template: ChatTemplateConfig,
) -> float | None:
    full_msgs = [*messages, {"role": "assistant", "content": reference}]
    rendered = render_conversation(
        full_msgs,
        loaded.tokenizer,
        template,
        special_tokens=list(loaded.config.data.tokenizer.special_tokens),
        max_seq_len=int(loaded.config.data.packing.seq_len),
        include_spans=False,
    )
    if len(rendered.token_ids) < 2 or rendered.supervised_tokens == 0:
        return None
    in_ids = torch.tensor([rendered.input_ids], dtype=torch.long, device=loaded.device)
    tgts = torch.tensor([rendered.targets], dtype=torch.long, device=loaded.device)
    d_ids = torch.zeros_like(in_ids)
    out = loaded.model(in_ids, targets=tgts, doc_ids=d_ids, ignore_index=-100)
    if out.ce_loss is None:
        return None
    val = float(out.ce_loss.item())
    return round(val, 5) if math.isfinite(val) else None


def _comparisons_dir(project_dir: Path) -> Path:
    return Path(project_dir).resolve() / "posttrain" / "comparisons"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def compare_checkpoints(
    project_dir: Path | str,
    *,
    checkpoints: Sequence[str],
    prompts: Sequence[Any],
    template: ChatTemplateConfig | Mapping[str, Any] | None = None,
    use_checkpoint_template: bool = True,
    system_prompt: str | None = None,
    generation: GenerationConfig | Mapping[str, Any] | None = None,
    persist: bool = True,
    progress_cb: ProgressCallback | None = None,
    control_file: Path | None = None,
) -> dict[str, Any]:
    """Generate responses for the exact same prompts across multiple checkpoints with shared seeds."""
    proj = Path(project_dir).resolve()
    if not checkpoints:
        raise ValueError("Provide at least one checkpoint ID or path to compare.")
    norm_prompts = _normalize_eval_prompts(prompts)
    gen_cfg = (
        generation
        if isinstance(generation, GenerationConfig)
        else GenerationConfig.model_validate(dict(generation or {}))
    )

    total_units = len(checkpoints) * len(norm_prompts)
    tracker = ProgressTracker(step_total=1, eta_scope="job")
    if progress_cb is not None:
        progress_cb(
            tracker.start_phase(
                "compare",
                "Comparing Checkpoints",
                total=float(total_units),
                unit="generations",
                message=f"Comparing {len(checkpoints)} checkpoint(s) across {len(norm_prompts)} prompt(s)…",
            )
        )

    comparison_id = f"cmp_{uuid.uuid4().hex[:10]}"
    ckpt_summaries: list[dict[str, Any]] = []
    rows_by_prompt: list[dict[str, Any]] = [
        {
            "prompt_id": p["id"],
            "messages": p["messages"],
            "reference": p["reference"],
            "outputs": {},
        }
        for p in norm_prompts
    ]

    completed_units = 0
    cancelled = False

    for ckpt_spec in checkpoints:
        if _poll_cancel_requested(control_file):
            cancelled = True
            break
        # Accept either checkpoint ID or path
        cand_path = Path(ckpt_spec)
        is_path = cand_path.is_dir() or (proj / cand_path).is_dir()
        loaded = _get_cached_checkpoint(
            proj,
            checkpoint_id=None if is_path else ckpt_spec,
            checkpoint_path=ckpt_spec if is_path else None,
            device=gen_cfg.device,
            dtype=gen_cfg.dtype,
        )
        eff_template = (
            _resolve_effective_template(loaded, None)
            if (use_checkpoint_template and template is None)
            else _resolve_effective_template(loaded, template)
        )

        gen_lens: list[int] = []
        eos_hits = 0
        latencies: list[float] = []
        ref_nlls: list[float] = []

        for p_idx, prompt_entry in enumerate(norm_prompts):
            if _poll_cancel_requested(control_file):
                cancelled = True
                break
            per_prompt_seed = int(gen_cfg.seed) + p_idx if gen_cfg.seed is not None else None
            p_gen_cfg = gen_cfg.model_copy(update={"seed": per_prompt_seed})
            res = _generate_with_loaded(
                loaded,
                prompt_entry["messages"],
                template=eff_template,
                gen_cfg=p_gen_cfg,
                system_prompt=system_prompt,
            )
            ref_loss = (
                _score_reference_nll(
                    loaded,
                    prompt_entry["messages"],
                    prompt_entry["reference"],
                    eff_template,
                )
                if prompt_entry["reference"]
                else None
            )
            if ref_loss is not None:
                ref_nlls.append(ref_loss)

            gen_lens.append(int(res["num_generated_tokens"]))
            if res["stopped_by"] == "eos":
                eos_hits += 1
            latencies.append(float(res["latency_ms"]))

            rows_by_prompt[p_idx]["outputs"][loaded.checkpoint_id] = {
                "reply": res["reply"],
                "quantized": res["quantized"],
                "num_generated_tokens": res["num_generated_tokens"],
                "stopped_by": res["stopped_by"],
                "latency_ms": res["latency_ms"],
                "reference_loss": ref_loss,
            }

            completed_units += 1
            if progress_cb is not None:
                progress_cb(
                    tracker.update(
                        float(completed_units),
                        total=float(total_units),
                        message=(f"{loaded.checkpoint_id}: prompt {p_idx + 1}/{len(norm_prompts)}"),
                        force=(completed_units == total_units),
                    )
                )

        if cancelled:
            break

        ckpt_summaries.append(
            {
                "checkpoint_id": loaded.checkpoint_id,
                "checkpoint_path": str(loaded.checkpoint_dir),
                "stage": (loaded.posttrain_meta or {}).get("stage", "pretrained"),
                "template": eff_template.model_dump(mode="json"),
                "prompts_evaluated": len(gen_lens),
                "avg_generated_tokens": round(sum(gen_lens) / max(1, len(gen_lens)), 2),
                "eos_stop_rate": round(eos_hits / max(1, len(gen_lens)), 4),
                "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
                "avg_reference_loss": (
                    round(sum(ref_nlls) / len(ref_nlls), 5) if ref_nlls else None
                ),
            }
        )

        del loaded

    report: dict[str, Any] = {
        "comparison_id": comparison_id,
        "status": "cancelled" if cancelled else "completed",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "generation": gen_cfg.model_dump(mode="json"),
        "checkpoints": ckpt_summaries,
        "rows": rows_by_prompt,
    }

    if persist and not cancelled:
        out_path = _comparisons_dir(proj) / f"{comparison_id}.json"
        _atomic_write_json(out_path, report)
        report["path"] = str(out_path)

    if progress_cb is not None and not cancelled:
        progress_cb(
            tracker.complete(
                f"Compared {len(ckpt_summaries)} checkpoint(s) over {len(norm_prompts)} prompt(s)"
            )
        )

    return report


def list_comparisons(project_dir: Path | str, *, limit: int = 30) -> list[dict[str, Any]]:
    """Return persisted checkpoint comparison reports sorted newest first."""
    comp_dir = _comparisons_dir(Path(project_dir))
    if not comp_dir.is_dir():
        return []
    files = sorted(comp_dir.glob("cmp_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    items: list[dict[str, Any]] = []
    for fp in files[: max(1, limit)]:
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            data["path"] = str(fp)
            items.append(data)
        except (OSError, json.JSONDecodeError):
            continue
    return items


__all__ = [
    "GenerationConfig",
    "clear_model_cache",
    "compare_checkpoints",
    "generate_chat_reply",
    "generate_raw_completion",
    "list_comparisons",
]
