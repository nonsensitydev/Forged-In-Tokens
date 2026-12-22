"""Retrofit existing checkpoints (Qwen, OpenThaiGPT, Typhoon, Llama, FIT) with Looped Transformers & MTP."""

from __future__ import annotations

import json
import math
import random
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import BaseModel, Field

from fit.core.progress import ProgressCallback, ProgressTracker
from fit.data.holdout import canonical_text_digest
from fit.posttrain.checkpoints import (
    load_model_for_posttrain,
    register_posttrain_run,
    save_branched_checkpoint,
)
from fit.posttrain.data import DataLeakageError, load_sft_jsonl
from fit.posttrain.qlora import (
    DEFAULT_LORA_TARGETS,
    LoRAConfig,
    apply_lora,
    merge_lora_weights,
    unfreeze_arch_adapt_params,
)
from fit.posttrain.sft import _sft_forward, _tokenize_sft_examples
from fit.posttrain.template import ChatTemplateConfig, normalize_template, resolve_special_token_ids


class ArchAdaptConfig(BaseModel):
    """Configuration for upgrading an existing checkpoint with Looped Transformers and/or MTP."""

    parent_checkpoint_id: str | None = None
    parent_checkpoint_path: str | None = None

    # Looped Transformer settings
    enable_loop: bool = True
    loop_count: int = Field(default=2, ge=1, le=16)
    loop_start_layer: int | None = Field(default=None, ge=0)
    loop_end_layer: int | None = Field(default=None, ge=1)
    loop_gate: bool = True
    loop_step_embedding: bool = True

    # Multi-Token Prediction (DeepSeek-V3 style) settings
    enable_mtp: bool = True
    mtp_num_predict: int = Field(default=2, ge=1, le=8)
    mtp_loss_weight: float = Field(default=0.3, ge=0.0, le=5.0)
    mtp_init_from_last_layer: bool = True

    # Tuning strategy
    tuning_mode: Literal["heads_only", "qlora", "lora", "full"] = "heads_only"
    quantize_base_4bit: bool = False
    lora_rank: int = Field(default=16, ge=1, le=256)
    lora_alpha: float = Field(default=32.0, gt=0.0)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    lora_targets: list[str] = Field(default_factory=lambda: list(DEFAULT_LORA_TARGETS))
    nf4_blocksize: int = Field(default=64, ge=16, le=256)
    merge_on_save: bool = False

    # Optional warmup training dataset (omit or set max_steps=0 for structural convert only)
    dataset_path: str | None = None
    validation_path: str | None = None
    tokenizer_path: str | None = None
    template: ChatTemplateConfig = Field(default_factory=ChatTemplateConfig)
    max_seq_len: int | None = Field(default=None, ge=16, le=32768)
    batch_size: int = Field(default=2, ge=1, le=128)
    grad_accum_steps: int = Field(default=1, ge=1, le=256)
    max_steps: int = Field(default=20, ge=0, le=100000)
    learning_rate: float = Field(default=2e-4, gt=0.0, lt=1.0)
    min_lr_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    warmup_ratio: float = Field(default=0.1, ge=0.0, le=0.5)
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0)
    grad_clip_norm: float = Field(default=1.0, ge=0.0, le=100.0)

    device: str = "auto"
    dtype: str = "auto"
    seed: int = 1337
    run_id: str | None = None
    run_name: str | None = None


def _cosine_lr(
    step: int, total_steps: int, base_lr: float, warmup_steps: int, min_ratio: float
) -> float:
    if total_steps <= 1:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    cos = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cos)


def _poll_control(control_file: Path | None) -> str | None:
    if control_file is None or not control_file.is_file():
        return None
    try:
        data = json.loads(control_file.read_text(encoding="utf-8"))
        action = str(data.get("action") or "").strip().lower()
        control_file.unlink(missing_ok=True)
        return action
    except (OSError, json.JSONDecodeError):
        return None


def _collate_adapt_batch(
    batch: list[dict[str, Any]],
    *,
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    max_len = max(len(item["input_ids"]) for item in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), int(pad_token_id), dtype=torch.long)
    targets = torch.full((bsz, max_len), -100, dtype=torch.long)
    doc_ids = torch.full((bsz, max_len), -1, dtype=torch.long)
    sup_total = 0
    for row_idx, item in enumerate(batch):
        inp = item["input_ids"]
        tgt = item["targets"]
        seq_len = len(inp)
        input_ids[row_idx, :seq_len] = torch.tensor(inp, dtype=torch.long)
        targets[row_idx, :seq_len] = torch.tensor(tgt, dtype=torch.long)
        doc_ids[row_idx, :seq_len] = 0
        sup_total += int(item.get("supervised_tokens") or sum(1 for t in tgt if t != -100))
    return (
        input_ids.to(device=device),
        targets.to(device=device),
        doc_ids.to(device=device),
        sup_total,
    )


def _load_adapt_samples(
    dataset_path: Path,
    tokenizer: Any,
    template: ChatTemplateConfig,
    *,
    special_tokens: list[str],
    max_seq_len: int,
    identities: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Load either conversation JSONL (assistant-masked SFT) or plain `{\"text\": ...}` JSONL."""
    with dataset_path.open(encoding="utf-8") as stream:
        first = next((json.loads(line) for line in stream if line.strip()), {})
    if (
        not isinstance(first, dict)
        or not any(k in first for k in ("text", "content", "document"))
        or "messages" in first
    ):
        examples = load_sft_jsonl(dataset_path)
        if identities is not None:
            identities.update("chat:" + item.prompt_hash for item in examples)
        rendered, _skipped = _tokenize_sft_examples(
            examples,
            tokenizer=tokenizer,
            template=template,
            special_tokens=special_tokens,
            max_seq_len=max_seq_len,
        )
        if rendered:
            return [
                {
                    "input_ids": list(c.input_ids),
                    "targets": list(c.targets),
                    "supervised_tokens": int(c.supervised_tokens),
                }
                for c in rendered
            ]
        raise ValueError(
            "No assistant targets fit. Increase sequence length or shorten the conversations."
        )

    # Fallback: plain text JSONL (`{"text": "..."}` / `{"content": "..."}`)
    spec = resolve_special_token_ids(tokenizer, special_tokens=special_tokens)
    samples: list[dict[str, Any]] = []
    for raw_line in dataset_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        row = json.loads(line)
        if (
            not isinstance(row, dict)
            or "messages" in row
            or not any(k in row for k in ("text", "content", "document"))
        ):
            raise ValueError("Use a single dataset format. Separate plain text and chat rows.")
        text = row.get("text") or row.get("content") or row.get("document") or ""
        if not isinstance(text, str) or not text.strip():
            continue
        if identities is not None:
            identities.add("text:" + canonical_text_digest(text).hex())
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if spec.bos_id in tokenizer.get_added_tokens_decoder() and (
            not ids or ids[0] != spec.bos_id
        ):
            ids = [spec.bos_id, *ids]
        if spec.eos_id is not None and (not ids or ids[-1] != spec.eos_id):
            ids = [*ids, spec.eos_id]
        ids = ids[: max_seq_len + 1]
        if len(ids) < 4:
            continue
        inp = ids[:-1]
        tgt = ids[1:]
        samples.append(
            {
                "input_ids": inp,
                "targets": tgt,
                "supervised_tokens": len(tgt),
            }
        )
    if not samples:
        raise ValueError(
            f"No usable conversation or plain-text rows found in {dataset_path}. "
            "Provide a FIT conversation JSONL or JSONL with a 'text' column."
        )
    return samples


def run_arch_adapt(
    project_dir: Path | str,
    config: ArchAdaptConfig | dict[str, Any],
    *,
    progress_cb: ProgressCallback | None = None,
    control_file: Path | None = None,
    log_fn: Callable[[str, str, dict[str, Any] | None], None] | None = None,
) -> dict[str, Any]:
    """Retrofit an existing checkpoint with Looped Transformers and/or MTP and optionally warm it up."""
    proj = Path(project_dir).resolve()
    cfg = config if isinstance(config, ArchAdaptConfig) else ArchAdaptConfig.model_validate(config)
    tmpl = normalize_template(cfg.template)

    eff_loop_count = int(cfg.loop_count) if cfg.enable_loop else 1
    eff_mtp = int(cfg.mtp_num_predict) if cfg.enable_mtp else 1
    if cfg.max_steps > 0 and not cfg.dataset_path:
        raise ValueError("Choose training data or set steps to zero to convert only.")
    if eff_loop_count <= 1 and eff_mtp <= 1:
        raise ValueError(
            "Enable at least one architecture upgrade: Looped Transformer (loop_count >= 2) "
            "or Multi-Token Prediction (mtp_num_predict >= 2)."
        )

    def _emit(payload: dict[str, Any]) -> None:
        if progress_cb is not None:
            progress_cb(payload)

    def _log(level: str, msg: str, extra: dict[str, Any] | None = None) -> None:
        if log_fn is not None:
            log_fn(level, msg, extra)

    do_train = bool(cfg.dataset_path and str(cfg.dataset_path).strip() and cfg.max_steps > 0)
    tracker = ProgressTracker(step_total=4 if do_train else 3, eta_scope="job")
    _emit(
        tracker.start_phase(
            "load",
            "Loading & Upgrading Architecture",
            step_index=1,
            indeterminate=True,
            message="Loading base checkpoint and attaching Loop/MTP modules…",
        )
    )

    arch_overrides: dict[str, Any] = {
        "loop_count": eff_loop_count,
        "loop_start_layer": cfg.loop_start_layer if eff_loop_count > 1 else None,
        "loop_end_layer": cfg.loop_end_layer if eff_loop_count > 1 else None,
        "loop_gate": bool(cfg.loop_gate) if eff_loop_count > 1 else False,
        "loop_step_embedding": bool(cfg.loop_step_embedding) if eff_loop_count > 1 else False,
        "mtp_num_predict": eff_mtp,
        "mtp_loss_weight": float(cfg.mtp_loss_weight),
    }

    want_4bit = cfg.tuning_mode == "qlora" or (
        cfg.tuning_mode == "heads_only" and bool(cfg.quantize_base_4bit)
    )
    loaded = load_model_for_posttrain(
        proj,
        checkpoint_id=cfg.parent_checkpoint_id,
        checkpoint_path=cfg.parent_checkpoint_path,
        tokenizer_path=cfg.tokenizer_path,
        device=cfg.device,
        dtype=cfg.dtype,
        master_weights=(cfg.tuning_mode == "full"),
        quantize_4bit=want_4bit,
        nf4_blocksize=int(cfg.nf4_blocksize),
        arch_overrides=arch_overrides,
    )
    model = loaded.model
    device = loaded.device
    if device.type == "cuda" and do_train:
        model.grad_checkpointing = "full"
    spec = resolve_special_token_ids(
        loaded.tokenizer, special_tokens=list(loaded.config.data.tokenizer.special_tokens)
    )
    eff_max_seq = min(
        int(cfg.max_seq_len or loaded.config.data.packing.seq_len),
        loaded.config.data.packing.seq_len,
    )

    # Warm-start MTP heads from the backbone's final Transformer block
    mtp_warm_started = 0
    if eff_mtp > 1 and cfg.mtp_init_from_last_layer:
        mtp_warm_started = model.init_mtp_from_backbone()

    # Verify step-0 zero-disruption identity parity when gated looping is enabled
    step0_identity_max_diff: float | None = None
    if eff_loop_count > 1 and model.loop_gates is not None:
        model.eval()
        with torch.no_grad():
            probe_ids = torch.tensor([[spec.bos_id or 1, 2, 3, 4]], dtype=torch.long, device=device)
            probe_ids = probe_ids.clamp(0, max(0, model.vocab_size - 1))
            base_logits = model(
                probe_ids, compute_loss=False, return_logits=True, override_loop_count=1
            ).logits
            loop_logits = model(probe_ids, compute_loss=False, return_logits=True).logits
            if base_logits is not None and loop_logits is not None:
                step0_identity_max_diff = float((base_logits - loop_logits).abs().max().item())

    # Configure trainable parameters according to tuning_mode
    resolved_arch = model.arch_summary()
    lora_cfg = LoRAConfig(
        method=cfg.tuning_mode,
        rank=int(cfg.lora_rank),
        alpha=float(cfg.lora_alpha),
        dropout=float(cfg.lora_dropout),
        target_modules=list(cfg.lora_targets),
        nf4_blocksize=int(cfg.nf4_blocksize),
        merge_on_save=bool(cfg.merge_on_save),
        arch_adapt=resolved_arch,
        quantize_base_4bit=want_4bit,
    )
    adapter_stats = apply_lora(model, lora_cfg, exclude_prefixes=("mtp_heads.",))
    if cfg.tuning_mode in ("lora", "qlora"):
        unfreeze_arch_adapt_params(model)
    elif cfg.tuning_mode == "full":
        for p in model.parameters():
            p.requires_grad_(True)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable_params)
    if do_train and trainable_count == 0:
        raise ValueError(
            "No trainable parameters found for architecture adaptation. "
            "Enable loop_gate / loop_step_embedding / MTP or choose lora/qlora/full."
        )

    run_id = cfg.run_id or f"arch_{uuid.uuid4().hex[:10]}"
    run_name = cfg.run_name or run_id
    tele = register_posttrain_run(
        proj,
        run_id=run_id,
        run_name=run_name,
        stage="arch_adapt",
        cfg=loaded.config,
        parent_checkpoint_id=loaded.checkpoint_id,
        device=str(device),
        env_meta={
            "stage": "arch_adapt",
            "tuning_mode": cfg.tuning_mode,
            "arch_adapt": resolved_arch,
            "mtp_warm_started": mtp_warm_started,
            "step0_identity_max_diff": step0_identity_max_diff,
            "trainable_params": trainable_count,
        },
    )

    step = 0
    tokens_seen = 0
    final_status = "completed"
    last_train_loss: float | None = None
    last_ce_loss: float | None = None
    last_mtp_loss: float | None = None
    last_gate_abs: float | None = None
    t0 = time.perf_counter()

    try:
        if do_train:
            assert cfg.dataset_path is not None
            _emit(
                tracker.start_phase(
                    "data",
                    "Preparing Warmup Dataset",
                    step_index=2,
                    indeterminate=True,
                    message="Tokenizing warmup samples for Loop/MTP adaptation…",
                )
            )
            train_keys: set[str] = set()
            val_keys: set[str] = set()
            samples = _load_adapt_samples(
                Path(cfg.dataset_path),
                loaded.tokenizer,
                tmpl,
                special_tokens=list(loaded.config.data.tokenizer.special_tokens),
                max_seq_len=eff_max_seq,
                identities=train_keys if cfg.validation_path else None,
            )
            validation = []
            if cfg.validation_path:
                validation = _load_adapt_samples(
                    Path(cfg.validation_path),
                    loaded.tokenizer,
                    tmpl,
                    special_tokens=list(loaded.config.data.tokenizer.special_tokens),
                    max_seq_len=eff_max_seq,
                    identities=val_keys,
                )
                if train_keys & val_keys:
                    raise DataLeakageError(
                        "Validation contains training prompts or documents. Use separate examples."
                    )
                if next(iter(train_keys)).split(":")[0] != next(iter(val_keys)).split(":")[0]:
                    raise ValueError("Use the same format for training and validation.")
            rng = random.Random(int(cfg.seed))
            torch.manual_seed(int(cfg.seed))
            optimizer = torch.optim.AdamW(
                trainable_params,
                lr=float(cfg.learning_rate),
                betas=(0.9, 0.95),
                weight_decay=float(cfg.weight_decay),
            )
            total_steps = int(cfg.max_steps)
            warmup_steps = round(total_steps * float(cfg.warmup_ratio))

            _emit(
                tracker.start_phase(
                    "train",
                    "Adapting Looped / MTP Architecture",
                    step_index=3,
                    total=float(total_steps),
                    unit="steps",
                    message=f"Running {total_steps} adaptation step(s) ({cfg.tuning_mode})…",
                )
            )

            indices = list(range(len(samples)))
            cursor = 0
            model.train()
            while step < total_steps:
                ctrl = _poll_control(control_file)
                if ctrl in ("pause", "cancel", "stop"):
                    final_status = "paused" if ctrl == "pause" else "cancelled"
                    _log(
                        "WARN",
                        f"Architecture adaptation received control={ctrl} at step {step}",
                        None,
                    )
                    break

                lr_now = _cosine_lr(
                    step,
                    total_steps,
                    float(cfg.learning_rate),
                    warmup_steps,
                    float(cfg.min_lr_ratio),
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr_now

                optimizer.zero_grad(set_to_none=True)
                loss_acc = 0.0
                ce_acc = 0.0
                mtp_acc = 0.0
                mtp_seen = False
                step_tokens = 0

                for _micro in range(int(cfg.grad_accum_steps)):
                    batch_samples = []
                    for _b in range(int(cfg.batch_size)):
                        if cursor >= len(indices):
                            rng.shuffle(indices)
                            cursor = 0
                        batch_samples.append(samples[indices[cursor]])
                        cursor += 1
                    inp_t, tgt_t, doc_t, sup_cnt = _collate_adapt_batch(
                        batch_samples, pad_token_id=spec.pad_id, device=device
                    )
                    out = _sft_forward(model, inp_t, tgt_t, doc_t)
                    assert out.loss is not None
                    if not torch.isfinite(out.loss):
                        raise FloatingPointError("Non-finite architecture training loss")
                    (out.loss / float(cfg.grad_accum_steps)).backward()
                    loss_acc += float(out.loss.item())
                    ce_acc += (
                        float(out.ce_loss.item())
                        if out.ce_loss is not None
                        else float(out.loss.item())
                    )
                    if out.mtp_loss is not None:
                        mtp_acc += float(out.mtp_loss.item())
                        mtp_seen = True
                    step_tokens += int(sup_cnt)

                if float(cfg.grad_clip_norm) > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        trainable_params, float(cfg.grad_clip_norm), error_if_nonfinite=True
                    )
                optimizer.step()

                step += 1
                tokens_seen += step_tokens
                last_train_loss = loss_acc / float(cfg.grad_accum_steps)
                last_ce_loss = ce_acc / float(cfg.grad_accum_steps)
                last_mtp_loss = (mtp_acc / float(cfg.grad_accum_steps)) if mtp_seen else None
                if model.loop_gates is not None:
                    last_gate_abs = float(torch.tanh(model.loop_gates).abs().mean().item())

                wall_s = time.perf_counter() - t0
                scalars: dict[str, float] = {
                    "arch_adapt/train_loss": last_train_loss,
                    "arch_adapt/ce_loss": last_ce_loss,
                    "arch_adapt/lr": lr_now,
                }
                if last_mtp_loss is not None:
                    scalars["arch_adapt/mtp_loss"] = last_mtp_loss
                if last_gate_abs is not None:
                    scalars["arch_adapt/loop_gate_abs"] = last_gate_abs
                tele.storage.log_scalars_batch(
                    run_id=run_id,
                    step=step,
                    tokens_seen=tokens_seen,
                    wall_time_s=wall_s,
                    metrics=scalars,
                )
                msg = f"Step {step}/{total_steps} · loss {last_train_loss:.4f}"
                if last_mtp_loss is not None:
                    msg += f" · mtp {last_mtp_loss:.4f}"
                if last_gate_abs is not None:
                    msg += f" · |gate| {last_gate_abs:.4f}"
                _emit(
                    tracker.update(
                        float(step),
                        total=float(total_steps),
                        unit="steps",
                        message=msg,
                        details={
                            "step": step,
                            "train_loss": round(last_train_loss, 5),
                            "mtp_loss": round(last_mtp_loss, 5)
                            if last_mtp_loss is not None
                            else None,
                            "loop_gate_abs": round(last_gate_abs, 5)
                            if last_gate_abs is not None
                            else None,
                        },
                    )
                )

        val_metrics = {}
        if do_train and validation and step == total_steps:
            model.eval()
            total = 0
            nll = 0.0
            with torch.no_grad():
                for start in range(0, len(validation), cfg.batch_size):
                    if _poll_control(control_file) in ("pause", "cancel", "stop"):
                        break
                    inputs, targets, docs, count = _collate_adapt_batch(
                        validation[start : start + cfg.batch_size],
                        pad_token_id=spec.pad_id,
                        device=device,
                    )
                    result = _sft_forward(model, inputs, targets, docs)
                    nll += float(result.ce_loss.item()) * count
                    total += count
                else:
                    val_metrics["val_loss"] = nll / total
                    tele.storage.log_scalars_batch(
                        run_id=run_id,
                        step=step,
                        tokens_seen=tokens_seen,
                        wall_time_s=time.perf_counter() - t0,
                        metrics=val_metrics,
                    )
        # Save upgraded branched checkpoint
        _emit(
            tracker.start_phase(
                "save",
                "Saving Upgraded Checkpoint",
                step_index=4 if do_train else 3,
                indeterminate=True,
                message="Writing Looped / MTP branched checkpoint…",
            )
        )
        save_adapter_only = cfg.tuning_mode != "full" and not cfg.merge_on_save
        if cfg.tuning_mode != "full" and cfg.merge_on_save:
            merge_lora_weights(model)

        metrics_out: dict[str, Any] = {
            "trainable_params": trainable_count,
            "mtp_warm_started": mtp_warm_started,
            **val_metrics,
            **(
                {"step0_loop_identity_max_diff": step0_identity_max_diff}
                if step0_identity_max_diff is not None
                else {}
            ),
            **({"train_loss": last_train_loss} if last_train_loss is not None else {}),
            **({"ce_loss": last_ce_loss} if last_ce_loss is not None else {}),
            **({"mtp_loss": last_mtp_loss} if last_mtp_loss is not None else {}),
            **({"loop_gate_abs": last_gate_abs} if last_gate_abs is not None else {}),
        }

        ckpt_info = save_branched_checkpoint(
            project_dir=proj,
            model=model,
            cfg=loaded.config,
            run_id=run_id,
            stage="arch_adapt",
            step=step,
            tokens_seen=tokens_seen,
            parent_checkpoint_id=loaded.checkpoint_id,
            parent_checkpoint_dir=loaded.checkpoint_dir,
            tokenizer_path=loaded.tokenizer_path,
            template=tmpl,
            hyperparams={
                "tuning_mode": cfg.tuning_mode,
                "arch_adapt": resolved_arch,
                "learning_rate": float(cfg.learning_rate),
                "max_steps": int(cfg.max_steps),
                "quantize_base_4bit": bool(want_4bit),
                "adapter_stats": adapter_stats,
            },
            metrics=metrics_out,
            dataset_path=str(cfg.dataset_path or ""),
            validation_path=cfg.validation_path,
            store=tele.storage,
            is_milestone=True,
            wall_time_s=time.perf_counter() - t0,
            adapter_only=save_adapter_only,
            adapter_config=lora_cfg.model_dump(mode="json") if save_adapter_only else None,
            hf_arch=model.hf_overrides or None,
            extra_meta={"arch_adapt": resolved_arch},
        )
        tele.storage.update_run_status(
            run_id, final_status, finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        )
        _emit(
            tracker.complete(
                f"Saved upgraded checkpoint {ckpt_info.id} "
                f"(loops={resolved_arch['loop_count']}x, mtp={resolved_arch['mtp_num_predict']} tok)"
            )
        )
        return {
            "status": final_status,
            "run_id": run_id,
            "checkpoint": ckpt_info.to_dict(),
            "arch_adapt": resolved_arch,
            "adapter_only": save_adapter_only,
            "metrics": metrics_out,
            "step": step,
            "tokens_seen": tokens_seen,
        }
    except Exception:
        tele.storage.update_run_status(
            run_id, "failed", finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        )
        raise
    finally:
        tele.storage.close()


__all__ = ["ArchAdaptConfig", "run_arch_adapt"]
