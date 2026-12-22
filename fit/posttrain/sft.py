"""Assistant-only Supervised Fine-Tuning (SFT) trainer with checkpoint branching and persistence."""

from __future__ import annotations

import json
import math
import random
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from pydantic import BaseModel, Field

from fit.config.schema import FitConfig
from fit.core.progress import ProgressCallback, ProgressTracker, _finite_float
from fit.modeling.transformer import DecoderOnlyLM
from fit.posttrain.checkpoints import (
    CheckpointInfo,
    load_model_for_posttrain,
    register_posttrain_run,
    save_branched_checkpoint,
)
from fit.posttrain.data import (
    SFTExample,
    assert_train_val_separation,
    load_sft_jsonl,
)
from fit.posttrain.qlora import DEFAULT_LORA_TARGETS
from fit.posttrain.template import (
    ChatTemplateConfig,
    RenderedConversation,
    normalize_template,
    render_conversation,
)

LogFn = Callable[[str, str, dict[str, Any] | None], None]


class SFTConfig(BaseModel):
    """Hyperparameters and paths for assistant-only SFT."""

    parent_checkpoint_id: str | None = None
    parent_checkpoint_path: str | None = None
    dataset_path: str
    validation_path: str | None = None
    tokenizer_path: str | None = None
    template: ChatTemplateConfig = Field(default_factory=ChatTemplateConfig)
    run_id: str | None = None
    run_name: str | None = None
    device: str = "auto"
    dtype: str = "auto"
    max_seq_len: int | None = None
    batch_size: int = Field(default=2, ge=1, le=256)
    grad_accum_steps: int = Field(default=1, ge=1, le=256)
    # Optional physical microbatch limit. Keep the optimizer's effective
    # example count constant even with highly variable conversation lengths.
    max_batch_tokens: int | None = Field(default=None, ge=1, exclude_if=lambda v: v is None)
    gradient_checkpointing: Literal["full", "selective", "none"] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    epochs: int = Field(default=1, ge=1, le=100)
    max_steps: int | None = Field(default=None, ge=1)
    learning_rate: float = Field(default=2e-5, gt=0.0, lt=1.0)
    min_lr_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    warmup_ratio: float = Field(default=0.1, ge=0.0, le=0.5)
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0)
    grad_clip_norm: float = Field(default=1.0, ge=0.0, le=100.0)
    eval_every_steps: int = Field(default=10, ge=1)
    save_every_steps: int = Field(default=50, ge=1)
    seed: int = 1337
    discouraged_scripts: list[str] = Field(default_factory=list)
    tuning_method: Literal["full", "lora", "qlora"] = "full"
    lora_rank: int = Field(default=16, ge=1, le=256)
    lora_alpha: float = Field(default=32.0, gt=0.0)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    lora_targets: list[str] = Field(default_factory=lambda: list(DEFAULT_LORA_TARGETS))
    nf4_blocksize: int = Field(default=64, ge=16, le=256)
    merge_on_save: bool = False


def _poll_cancel_requested(control_file: Path | None) -> bool:
    if control_file is None or not control_file.is_file():
        return False
    try:
        cmd = json.loads(control_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    action = str(cmd.get("action", "")).strip().lower()
    return action in ("cancel", "pause", "stop")


def _build_adamw(model: DecoderOnlyLM, *, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if param.ndim >= 2 and "embed_tokens" not in name and "lm_head" not in name:
            decay_params.append(param)
        else:
            no_decay_params.append(param)
    groups: list[dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": float(weight_decay)})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=float(lr), betas=(0.9, 0.95), eps=1e-8)


def _cosine_lr_multiplier(
    step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float
) -> float:
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return max(1e-3, float(step + 1) / float(warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cosine


def _collate_sft_batch(
    batch: list[RenderedConversation],
    *,
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    max_len = max(len(item.input_ids) for item in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long)
    targets = torch.full((bsz, max_len), -100, dtype=torch.long)
    doc_ids = torch.full((bsz, max_len), -1, dtype=torch.long)

    sup_count = 0
    for row_idx, item in enumerate(batch):
        in_seq = item.input_ids
        tgt_seq = item.targets
        seq_len = len(in_seq)
        input_ids[row_idx, :seq_len] = torch.tensor(in_seq, dtype=torch.long)
        targets[row_idx, :seq_len] = torch.tensor(tgt_seq, dtype=torch.long)
        doc_ids[row_idx, :seq_len] = 0
        sup_count += sum(1 for t in tgt_seq if t != -100)

    return (
        input_ids.to(device=device),
        targets.to(device=device),
        doc_ids.to(device=device),
        sup_count,
    )


def _tokenize_sft_examples(
    examples: list[SFTExample],
    *,
    tokenizer: Any,
    template: ChatTemplateConfig,
    special_tokens: list[str],
    max_seq_len: int,
) -> tuple[list[RenderedConversation], int]:
    rendered: list[RenderedConversation] = []
    skipped = 0
    for ex in examples:
        conv = render_conversation(
            ex.messages,
            tokenizer,
            template,
            special_tokens=special_tokens,
            max_seq_len=max_seq_len,
            include_spans=False,
        )
        if conv.truncated and any("<tool_call>" in m["content"] for m in ex.messages):
            raise ValueError(
                f"Line {ex.line_number} needs {conv.original_token_count} tokens. Shorten the tool example or increase the training length."
            )
        if len(conv.token_ids) < 2 or conv.supervised_tokens == 0:
            skipped += 1
            continue
        rendered.append(conv)
    return rendered, skipped


def _split_by_tokens(items, max_tokens: int):
    """Batch complete conversations, bounding padded causal input tokens."""
    batch = []
    for item in sorted(items, key=lambda x: len(x.token_ids), reverse=True):
        size = len(item.token_ids) - 1
        if size > max_tokens:
            raise ValueError("A conversation exceeds max_batch_tokens. Increase the limit or lower max_seq_len.")
        if batch and (len(batch) + 1) * (len(batch[0].token_ids) - 1) > max_tokens:
            yield batch
            batch = []
        batch.append(item)
    if batch:
        yield batch


def _sft_forward(model, inputs, targets, doc_ids):
    # Keep small AdamW updates in FP32 while retaining native BF16 tensor-core math.
    with torch.autocast(
        device_type=inputs.device.type,
        dtype=torch.bfloat16,
        enabled=inputs.is_cuda and model.compute_dtype == torch.bfloat16,
        cache_enabled=False,
    ):
        # _collate_sft_batch places exactly one conversation per row, with
        # right padding ignored by the loss. A causal query cannot see it.
        # Omitting the dense per-document mask allows fused causal SDPA.
        return model(inputs, targets=targets, doc_ids=None, ignore_index=-100)


@torch.no_grad()
def evaluate_sft_validation(
    model: DecoderOnlyLM,
    val_rendered: list[RenderedConversation],
    *,
    batch_size: int,
    pad_id: int,
    device: torch.device,
    control_file: Path | None = None,
) -> dict[str, float]:
    """Evaluate exact token-weighted assistant-only CE loss on validation conversations."""
    if not val_rendered:
        return {}
    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    try:
        for start in range(0, len(val_rendered), max(1, batch_size)):
            if _poll_cancel_requested(control_file):
                break
            chunk = val_rendered[start : start + batch_size]
            in_ids, tgts, d_ids, sup_toks = _collate_sft_batch(chunk, pad_id=pad_id, device=device)
            if sup_toks == 0:
                continue
            out = _sft_forward(model, in_ids, tgts, d_ids)
            assert out.ce_loss is not None
            ce_val = float(out.ce_loss.item())
            if math.isfinite(ce_val):
                total_nll += ce_val * sup_toks
                total_tokens += sup_toks
    finally:
        if was_training:
            model.train()

    if total_tokens == 0:
        return {}
    val_loss = total_nll / float(total_tokens)
    val_ppl = math.exp(min(val_loss, 20.0))
    return {
        "val_loss": round(val_loss, 6),
        "val_ppl": round(val_ppl, 4),
        "val_supervised_tokens": float(total_tokens),
    }


def run_sft(
    project_dir: Path | str,
    config: SFTConfig | dict[str, Any],
    *,
    progress_cb: ProgressCallback | None = None,
    control_file: Path | None = None,
    log_fn: LogFn | None = None,
    project_config: FitConfig | None = None,
) -> dict[str, Any]:
    """Execute assistant-only SFT from a parent FIT checkpoint into a new branched checkpoint."""
    proj = Path(project_dir).resolve()
    sft_cfg = config if isinstance(config, SFTConfig) else SFTConfig.model_validate(dict(config))
    template = normalize_template(sft_cfg.template)

    def _log(level: str, msg: str, extra: dict[str, Any] | None = None) -> None:
        if log_fn is not None:
            log_fn(level, msg, extra)

    tracker = ProgressTracker(step_total=3, eta_scope="job")

    def _emit(payload: dict[str, Any]) -> None:
        if progress_cb is not None:
            progress_cb(payload)

    _emit(
        tracker.start_phase(
            "prepare",
            "Loading Dataset & Parent Checkpoint",
            step_index=1,
            indeterminate=True,
            message="Validating SFT JSONL and enforcing validation separation…",
        )
    )

    train_path = Path(sft_cfg.dataset_path)
    if not train_path.is_absolute():
        train_path = (proj / train_path).resolve()
    val_path = None
    if sft_cfg.validation_path and str(sft_cfg.validation_path).strip():
        vp = Path(sft_cfg.validation_path)
        val_path = vp.resolve() if vp.is_absolute() else (proj / vp).resolve()

    train_examples = load_sft_jsonl(train_path, template_preset=sft_cfg.template.preset)
    val_examples = (
        load_sft_jsonl(val_path, template_preset=sft_cfg.template.preset) if val_path is not None else []
    )
    separation_report = (
        assert_train_val_separation(
            train_examples, val_examples, train_path=train_path, val_path=val_path
        )
        if val_path is not None
        else {"checked": False, "separated": True}
    )

    # Deterministic seeding
    random.seed(int(sft_cfg.seed))
    np.random.seed(int(sft_cfg.seed))
    torch.manual_seed(int(sft_cfg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(sft_cfg.seed))

    loaded = load_model_for_posttrain(
        proj, project_config=project_config,
        checkpoint_id=sft_cfg.parent_checkpoint_id,
        checkpoint_path=sft_cfg.parent_checkpoint_path,
        tokenizer_path=sft_cfg.tokenizer_path,
        device=sft_cfg.device,
        dtype=sft_cfg.dtype,
        master_weights=(sft_cfg.tuning_method == "full"),
        quantize_4bit=(sft_cfg.tuning_method == "qlora"),
        nf4_blocksize=int(sft_cfg.nf4_blocksize),
    )
    model = loaded.model
    adapter_stats: dict[str, Any] | None = None
    lora_cfg_dict: dict[str, Any] | None = None
    use_adapter = sft_cfg.tuning_method in ("lora", "qlora")
    stage_name = (
        "qlora"
        if sft_cfg.tuning_method == "qlora"
        else ("lora" if sft_cfg.tuning_method == "lora" else "sft")
    )
    if use_adapter:
        from fit.posttrain.qlora import LoRAConfig, apply_lora, unfreeze_arch_adapt_params

        lora_cfg = LoRAConfig(
            method=sft_cfg.tuning_method,
            rank=int(sft_cfg.lora_rank),
            alpha=float(sft_cfg.lora_alpha),
            dropout=float(sft_cfg.lora_dropout),
            target_modules=list(sft_cfg.lora_targets),
            nf4_blocksize=int(sft_cfg.nf4_blocksize),
            merge_on_save=bool(sft_cfg.merge_on_save),
        )
        adapter_stats = apply_lora(model, lora_cfg)
        unfreeze_arch_adapt_params(model)
        lora_cfg_dict = lora_cfg.model_dump(mode="json")
        if sft_cfg.tuning_method == "qlora" and loaded.device.type == "cuda":
            model.grad_checkpointing = "full"
    if sft_cfg.gradient_checkpointing is not None:
        model.grad_checkpointing = sft_cfg.gradient_checkpointing
    elif project_config is not None and sft_cfg.tuning_method != "qlora":
        checkpointing = project_config.precision_and_kernels.grad_checkpointing
        if checkpointing != "auto":
            model.grad_checkpointing = checkpointing
    if sft_cfg.discouraged_scripts:
        from fit.posttrain.language import ScriptGate

        gate = ScriptGate(model.d_model, model.vocab_size, sft_cfg.discouraged_scripts)
        gate.select(loaded.tokenizer)
        model.script_gate = gate.to(loaded.device)
    model_seq_len = int(loaded.config.data.packing.seq_len)
    eff_max_seq_len = (
        min(int(sft_cfg.max_seq_len), model_seq_len)
        if sft_cfg.max_seq_len is not None
        else model_seq_len
    )
    special_tokens = list(loaded.config.data.tokenizer.special_tokens)

    train_rendered, skipped_train = _tokenize_sft_examples(
        train_examples,
        tokenizer=loaded.tokenizer,
        template=template,
        special_tokens=special_tokens,
        max_seq_len=eff_max_seq_len,
    )
    if not train_rendered:
        raise ValueError(
            "Zero SFT training examples have supervised assistant tokens after template/max_seq_len truncation."
        )
    val_rendered, skipped_val = _tokenize_sft_examples(
        val_examples,
        tokenizer=loaded.tokenizer,
        template=template,
        special_tokens=special_tokens,
        max_seq_len=eff_max_seq_len,
    )

    pad_id = train_rendered[0].special_ids.pad_id
    run_id = sft_cfg.run_id or f"sft_{uuid.uuid4().hex[:10]}"
    run_name = sft_cfg.run_name or run_id

    eff_batch = int(sft_cfg.batch_size) * int(sft_cfg.grad_accum_steps)
    steps_per_epoch = max(1, math.ceil(len(train_rendered) / eff_batch))
    total_steps = (
        int(sft_cfg.max_steps)
        if sft_cfg.max_steps is not None
        else max(1, int(sft_cfg.epochs) * steps_per_epoch)
    )
    warmup_steps = round(total_steps * float(sft_cfg.warmup_ratio))
    if float(sft_cfg.warmup_ratio) > 0.0 and total_steps > 1:
        warmup_steps = max(1, min(warmup_steps, total_steps - 1))

    tele_ctx = register_posttrain_run(
        proj,
        run_id=run_id,
        run_name=run_name,
        stage=stage_name,
        cfg=loaded.config,
        parent_checkpoint_id=loaded.checkpoint_id,
        device=str(loaded.device),
        env_meta={
            "posttrain_stage": stage_name,
            "tuning_method": sft_cfg.tuning_method,
            "adapter_stats": adapter_stats,
            "parent_checkpoint_id": loaded.checkpoint_id,
            "parent_checkpoint_path": str(loaded.checkpoint_dir),
            "dataset_path": str(train_path),
            "validation_path": str(val_path) if val_path else None,
            "train_examples": len(train_rendered),
            "val_examples": len(val_rendered),
            "vocab_resized": False,
        },
    )

    optimizer = _build_adamw(
        model, lr=float(sft_cfg.learning_rate), weight_decay=float(sft_cfg.weight_decay)
    )

    _log(
        "INFO",
        f"Starting assistant-only SFT run {run_id} from {loaded.checkpoint_id} "
        f"({len(train_rendered)} train, {len(val_rendered)} val, {total_steps} steps on {loaded.device})",
        {"run_id": run_id, "parent_checkpoint_id": loaded.checkpoint_id},
    )

    _emit(
        tracker.start_phase(
            "train",
            "Assistant-Only SFT",
            step_index=2,
            total=float(total_steps),
            unit="steps",
            message=f"Step 0 / {total_steps} (lr={sft_cfg.learning_rate:.2e})",
            details={"run_id": run_id, "stage": "sft"},
        )
    )

    start_mono = time.perf_counter()
    step = 0
    tokens_seen = 0
    history: list[dict[str, Any]] = []
    last_val_metrics: dict[str, float] = {}
    last_checkpoint: CheckpointInfo | None = None
    final_status = "completed"

    try:
        model.train()
        epoch = 0
        order = list(range(len(train_rendered)))
        cursor = 0
        rng = random.Random(int(sft_cfg.seed))
        rng.shuffle(order)

        def _next_micro_batch() -> list[RenderedConversation]:
            nonlocal epoch, cursor
            chosen_items: list[RenderedConversation] = []
            for _ in range(int(sft_cfg.batch_size)):
                if cursor >= len(order):
                    epoch += 1
                    cursor = 0
                    rng.shuffle(order)
                chosen_items.append(train_rendered[order[cursor]])
                cursor += 1
            return chosen_items

        while step < total_steps:
            if _poll_cancel_requested(control_file):
                final_status = "cancelled"
                _log("WARN", f"Cancellation requested before step {step + 1}", {"step": step})
                break

            lr_mult = _cosine_lr_multiplier(
                step, total_steps, warmup_steps, float(sft_cfg.min_lr_ratio)
            )
            cur_lr = float(sft_cfg.learning_rate) * lr_mult
            for group in optimizer.param_groups:
                group["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            step_nll_sum = 0.0
            step_sup_tokens = 0
            step_total_tokens = 0

            batches = [_next_micro_batch() for _ in range(int(sft_cfg.grad_accum_steps))]
            if sft_cfg.max_batch_tokens is not None:
                batches = _split_by_tokens(
                    [item for batch in batches for item in batch], sft_cfg.max_batch_tokens
                )
            for mb in batches:
                in_ids, tgts, d_ids, sup_toks = _collate_sft_batch(
                    mb, pad_id=pad_id, device=loaded.device
                )
                out = _sft_forward(model, in_ids, tgts, d_ids)
                assert out.loss is not None and out.ce_loss is not None
                (out.loss * sup_toks).backward()
                step_nll_sum += float(out.ce_loss.item()) * sup_toks
                step_sup_tokens += sup_toks
                step_total_tokens += int((d_ids >= 0).sum().item())
                del out

            # Weight microbatches by assistant token count, including uneven final batches.
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.div_(max(1, step_sup_tokens))

            if float(sft_cfg.grad_clip_norm) > 0.0:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        float(sft_cfg.grad_clip_norm),
                        error_if_nonfinite=True,
                    ).item()
                )
            else:
                grad_norm = 0.0

            optimizer.step()
            step += 1
            tokens_seen += step_sup_tokens
            wall_s = time.perf_counter() - start_mono
            step_loss = step_nll_sum / float(max(1, step_sup_tokens))

            scalars: dict[str, float] = {
                "train_loss": step_loss,
                "sft_loss": step_loss,
                "lr": cur_lr,
                "grad_norm": grad_norm,
                "assistant_tokens": float(step_sup_tokens),
                "total_tokens": float(step_total_tokens),
            }

            if val_rendered and (step % int(sft_cfg.eval_every_steps) == 0 or step == total_steps):
                last_val_metrics = evaluate_sft_validation(
                    model,
                    val_rendered,
                    batch_size=int(sft_cfg.batch_size),
                    pad_id=pad_id,
                    device=loaded.device,
                    control_file=control_file,
                )
                for k, v in last_val_metrics.items():
                    scalars[k] = float(v)

            tele_ctx.storage.log_scalars_batch(
                run_id=run_id,
                step=step,
                tokens_seen=tokens_seen,
                wall_time_s=wall_s,
                metrics=scalars,
            )

            entry = {
                "step": step,
                "train_loss": round(step_loss, 6),
                "val_loss": last_val_metrics.get("val_loss"),
                "lr": cur_lr,
                "grad_norm": round(grad_norm, 5),
                "assistant_tokens": step_sup_tokens,
                "tokens_seen": tokens_seen,
                "wall_time_s": round(wall_s, 3),
            }
            history.append(entry)

            val_str = (
                f" | val_loss {last_val_metrics['val_loss']:.4f}"
                if "val_loss" in last_val_metrics
                else ""
            )
            _emit(
                tracker.update(
                    float(step),
                    total=float(total_steps),
                    message=(
                        f"SFT step {step}/{total_steps} | loss {step_loss:.4f}{val_str} | "
                        f"lr {cur_lr:.2e}"
                    ),
                    details={
                        "run_id": run_id,
                        "stage": "sft",
                        "step": step,
                        "total_steps": total_steps,
                        "train_loss": _finite_float(step_loss, digits=5),
                        "val_loss": _finite_float(last_val_metrics.get("val_loss"), digits=5),
                        "lr": _finite_float(cur_lr, digits=8),
                        "assistant_tokens_seen": tokens_seen,
                        "tok_per_s": tokens_seen / max(wall_s, 1e-6),
                    },
                    force=(step == 1 or step == total_steps),
                )
            )

            if step < total_steps and step % int(sft_cfg.save_every_steps) == 0:
                last_checkpoint = save_branched_checkpoint(
                    project_dir=proj, project_config=project_config,
                    model=model,
                    cfg=loaded.config,
                    run_id=run_id,
                    stage=stage_name,
                    step=step,
                    tokens_seen=tokens_seen,
                    parent_checkpoint_id=loaded.checkpoint_id,
                    parent_checkpoint_dir=loaded.checkpoint_dir,
                    tokenizer_path=loaded.tokenizer_path,
                    template=template,
                    hyperparams=sft_cfg.model_dump(mode="json"),
                    metrics={
                        "train_loss": step_loss,
                        **last_val_metrics,
                    },
                    dataset_path=str(train_path),
                    validation_path=str(val_path) if val_path else None,
                    store=tele_ctx.storage,
                    is_milestone=False,
                    wall_time_s=wall_s,
                    adapter_only=use_adapter,
                    adapter_config=lora_cfg_dict,
                    hf_arch=model.hf_overrides or None,
                    extra_meta={"adapter_stats": adapter_stats} if adapter_stats else None,
                )

                _log("INFO", "Saved SFT checkpoint", {"checkpoint_path": str(last_checkpoint.path), "step": step})

        if step > 0:
            _emit(
                tracker.start_phase(
                    "checkpoint",
                    "Saving Branched SFT Checkpoint",
                    step_index=3,
                    indeterminate=True,
                    message=f"Writing branched checkpoint at step {step}…",
                )
            )
            save_adapter_only = use_adapter and not bool(sft_cfg.merge_on_save)
            if use_adapter and bool(sft_cfg.merge_on_save):
                from fit.posttrain.qlora import merge_lora_weights

                merge_lora_weights(model)
            wall_s = time.perf_counter() - start_mono
            final_metrics = {
                "train_loss": history[-1]["train_loss"] if history else 0.0,
                **last_val_metrics,
            }
            last_checkpoint = save_branched_checkpoint(
                project_dir=proj, project_config=project_config,
                model=model,
                cfg=loaded.config,
                run_id=run_id,
                stage=stage_name,
                step=step,
                tokens_seen=tokens_seen,
                parent_checkpoint_id=loaded.checkpoint_id,
                parent_checkpoint_dir=loaded.checkpoint_dir,
                tokenizer_path=loaded.tokenizer_path,
                template=template,
                hyperparams=sft_cfg.model_dump(mode="json"),
                metrics=final_metrics,
                dataset_path=str(train_path),
                validation_path=str(val_path) if val_path else None,
                store=tele_ctx.storage,
                is_milestone=(final_status == "completed"),
                wall_time_s=wall_s,
                adapter_only=save_adapter_only,
                adapter_config=lora_cfg_dict if save_adapter_only else None,
                hf_arch=model.hf_overrides or None,
                extra_meta={"adapter_stats": adapter_stats} if adapter_stats else None,
            )

        finished_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        tele_ctx.storage.update_run_status(run_id, final_status, pid=None, finished_at=finished_iso)

        if final_status == "completed":
            _emit(
                tracker.complete(
                    f"Completed SFT ({step} steps, final loss {history[-1]['train_loss']:.4f})",
                    details={
                        "run_id": run_id,
                        "checkpoint_id": last_checkpoint.id if last_checkpoint else None,
                    },
                )
            )

        return {
            "status": final_status,
            "stage": stage_name,
            "tuning_method": sft_cfg.tuning_method,
            "adapter_stats": adapter_stats,
            "run_id": run_id,
            "run_name": run_name,
            "device": str(loaded.device),
            "dtype": str(loaded.compute_dtype),
            "parent_checkpoint_id": loaded.checkpoint_id,
            "parent_checkpoint_path": str(loaded.checkpoint_dir),
            "checkpoint": last_checkpoint.to_dict() if last_checkpoint else None,
            "steps_completed": step,
            "total_steps": total_steps,
            "assistant_tokens_seen": tokens_seen,
            "train_examples": len(train_rendered),
            "skipped_train_examples": skipped_train,
            "val_examples": len(val_rendered),
            "skipped_val_examples": skipped_val,
            "separation": separation_report,
            "initial_loss": history[0]["train_loss"] if history else None,
            "final_loss": history[-1]["train_loss"] if history else None,
            "val_metrics": last_val_metrics,
            "history": history,
            "vocab_resized": False,
        }
    except Exception:
        tele_ctx.storage.update_run_status(
            run_id,
            "failed",
            finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        raise
    finally:
        tele_ctx.storage.close()


__all__ = [
    "SFTConfig",
    "evaluate_sft_validation",
    "run_sft",
]
