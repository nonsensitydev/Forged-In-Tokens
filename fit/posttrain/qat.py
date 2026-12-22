"""Quantization-Aware Training (QAT) with Straight-Through Estimator (W4A16, W8A16, W8A8)."""

from __future__ import annotations

import json
import math
import random
import time
import uuid
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field
from torch import nn

from fit.core.progress import ProgressCallback, ProgressTracker, _finite_float
from fit.posttrain.checkpoints import (
    CheckpointInfo,
    load_model_for_posttrain,
    register_posttrain_run,
    save_branched_checkpoint,
)
from fit.posttrain.data import assert_train_val_separation, load_sft_jsonl
from fit.posttrain.qlora import DEFAULT_LORA_TARGETS, _set_submodule
from fit.posttrain.sft import (
    LogFn,
    _build_adamw,
    _collate_sft_batch,
    _cosine_lr_multiplier,
    _poll_cancel_requested,
    _sft_forward,
    _tokenize_sft_examples,
    evaluate_sft_validation,
)
from fit.posttrain.template import ChatTemplateConfig, normalize_template


class QATConfig(BaseModel):
    """Configuration for Straight-Through Estimator Quantization-Aware Training."""

    parent_checkpoint_id: str | None = None
    parent_checkpoint_path: str | None = None
    dataset_path: str
    validation_path: str | None = None
    tokenizer_path: str | None = None
    template: ChatTemplateConfig = Field(default_factory=ChatTemplateConfig)
    scheme: Literal["w4a16", "w8a16", "w8a8"] = "w4a16"
    group_size: int = Field(default=64, ge=16, le=256)
    qat_warmup_steps: int = Field(default=0, ge=0)
    use_lora: bool = False
    lora_rank: int = Field(default=16, ge=1, le=256)
    batch_size: int = Field(default=2, ge=1, le=128)
    grad_accum_steps: int = Field(default=1, ge=1, le=256)
    epochs: int = Field(default=1, ge=1, le=20)
    max_steps: int | None = Field(default=50, ge=1)
    learning_rate: float = Field(default=1e-5, gt=0.0, lt=1.0)
    min_lr_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    warmup_ratio: float = Field(default=0.1, ge=0.0, le=0.5)
    weight_decay: float = Field(default=0.0, ge=0.0, le=1.0)
    grad_clip_norm: float = Field(default=1.0, ge=0.0, le=100.0)
    eval_every_steps: int = Field(default=10, ge=1)
    max_seq_len: int | None = None
    device: str = "auto"
    dtype: str = "auto"
    seed: int = 1337
    run_id: str | None = None
    run_name: str | None = None


def fake_quantize_weight_ste(
    w: torch.Tensor,
    *,
    bits: int = 4,
    group_size: int = 64,
) -> torch.Tensor:
    """Symmetric groupwise (4-bit) or per-channel (8-bit) fake weight quant with STE."""
    w_f = w.float()
    qmax = float((1 << (bits - 1)) - 1)  # 7 for int4, 127 for int8
    if bits == 4:
        out_f, in_f = w_f.shape
        g = max(16, int(group_size))
        pad = (g - (in_f % g)) % g
        w_pad = F.pad(w_f, (0, pad)) if pad > 0 else w_f
        groups = w_pad.view(out_f, -1, g)
        scale = (groups.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-8)
        q = torch.clamp(torch.round(groups / scale), -qmax, qmax) * scale
        q_flat = q.view(out_f, -1)
        if pad > 0:
            q_flat = q_flat[:, :in_f]
        q_out = q_flat.to(dtype=w.dtype)
    else:
        # Per-channel symmetric int8
        scale = (w_f.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-8)
        q = torch.clamp(torch.round(w_f / scale), -qmax, qmax) * scale
        q_out = q.to(dtype=w.dtype)
    return w + (q_out - w).detach()


def fake_quantize_act_ste(x: torch.Tensor, *, bits: int = 8) -> torch.Tensor:
    """Per-token symmetric activation fake quantization with Straight-Through Estimator."""
    x_f = x.float()
    qmax = float((1 << (bits - 1)) - 1)
    scale = (x_f.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-8)
    q = torch.clamp(torch.round(x_f / scale), -qmax, qmax) * scale
    q_out = q.to(dtype=x.dtype)
    return x + (q_out - x).detach()


class FakeQuantLinear(nn.Module):
    """Wraps an ``nn.Linear`` to simulate quantized forward passes via STE."""

    def __init__(
        self,
        inner: nn.Linear,
        *,
        scheme: Literal["w4a16", "w8a16", "w8a8"] = "w4a16",
        group_size: int = 64,
        qat_enabled: bool = True,
    ) -> None:
        super().__init__()
        self.inner = inner
        self.scheme = scheme
        self.group_size = int(group_size)
        self.qat_enabled = bool(qat_enabled)
        self.weight_bits = 4 if scheme == "w4a16" else 8
        self.act_quant = scheme == "w8a8"

    def quantization_mse(self) -> float:
        with torch.no_grad():
            w = self.inner.weight.float()
            wq = fake_quantize_weight_ste(w, bits=self.weight_bits, group_size=self.group_size)
            return float((w - wq).pow(2).mean().item())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.qat_enabled:
            return self.inner(x)
        x_q = fake_quantize_act_ste(x, bits=8) if self.act_quant else x
        w_q = fake_quantize_weight_ste(
            self.inner.weight, bits=self.weight_bits, group_size=self.group_size
        )
        b = self.inner.bias
        if b is not None and b.dtype != x_q.dtype:
            b = b.to(dtype=x_q.dtype)
        return F.linear(x_q, w_q.to(dtype=x_q.dtype), b)


class FakeQuantLoRALinear(nn.Module):
    """QAT + LoRA: freezes base weight and applies STE quantization to merged W + dW."""

    def __init__(
        self,
        inner: nn.Linear,
        *,
        rank: int = 16,
        alpha: float = 32.0,
        scheme: Literal["w4a16", "w8a16", "w8a8"] = "w4a16",
        group_size: int = 64,
        qat_enabled: bool = True,
    ) -> None:
        super().__init__()
        self.inner = inner
        for p in self.inner.parameters():
            p.requires_grad_(False)
        self.scheme = scheme
        self.group_size = int(group_size)
        self.qat_enabled = bool(qat_enabled)
        self.weight_bits = 4 if scheme == "w4a16" else 8
        self.act_quant = scheme == "w8a8"
        self.scaling = float(alpha) / float(rank)
        self.lora_A = nn.Parameter(
            torch.empty(
                (rank, inner.in_features), dtype=torch.float32, device=inner.weight.device
            )
        )
        self.lora_B = nn.Parameter(
            torch.zeros(
                (inner.out_features, rank), dtype=torch.float32, device=inner.weight.device
            )
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def merged_weight(self) -> torch.Tensor:
        delta = (self.lora_B @ self.lora_A) * self.scaling
        return self.inner.weight.float() + delta

    def quantization_mse(self) -> float:
        with torch.no_grad():
            w = self.merged_weight()
            wq = fake_quantize_weight_ste(w, bits=self.weight_bits, group_size=self.group_size)
            return float((w - wq).pow(2).mean().item())

    def merge_into_linear(self) -> nn.Linear:
        w = self.merged_weight().to(dtype=self.inner.weight.dtype)
        lin = nn.Linear(
            self.inner.in_features,
            self.inner.out_features,
            bias=(self.inner.bias is not None),
            device=w.device,
            dtype=w.dtype,
        )
        with torch.no_grad():
            lin.weight.copy_(w)
            if self.inner.bias is not None and lin.bias is not None:
                lin.bias.copy_(self.inner.bias)
        return lin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = fake_quantize_act_ste(x, bits=8) if (self.qat_enabled and self.act_quant) else x
        w_m = self.merged_weight().to(dtype=x_q.dtype)
        w_q = (
            fake_quantize_weight_ste(w_m, bits=self.weight_bits, group_size=self.group_size)
            if self.qat_enabled
            else w_m
        )
        b = self.inner.bias.to(dtype=x_q.dtype) if self.inner.bias is not None else None
        return F.linear(x_q, w_q, b)


def _wrap_fake_quant(
    model: nn.Module,
    *,
    scheme: Literal["w4a16", "w8a16", "w8a8"],
    group_size: int,
    enabled: bool,
    use_lora: bool = False,
    lora_rank: int = 16,
) -> list[FakeQuantLinear | FakeQuantLoRALinear]:
    if use_lora:
        for p in model.parameters():
            p.requires_grad_(False)
    wrappers: list[FakeQuantLinear | FakeQuantLoRALinear] = []
    targets = set(DEFAULT_LORA_TARGETS)
    for name, mod in list(model.named_modules()):
        if name.rsplit(".", 1)[-1] in targets and isinstance(mod, nn.Linear):
            fq: FakeQuantLinear | FakeQuantLoRALinear
            if use_lora:
                fq = FakeQuantLoRALinear(
                    mod,
                    rank=int(lora_rank),
                    alpha=float(lora_rank * 2),
                    scheme=scheme,
                    group_size=group_size,
                    qat_enabled=enabled,
                )
            else:
                fq = FakeQuantLinear(mod, scheme=scheme, group_size=group_size, qat_enabled=enabled)
            _set_submodule(model, name, fq)
            wrappers.append(fq)
    if not wrappers:
        raise ValueError("No Linear layers found to wrap for QAT.")
    return wrappers


def _unwrap_fake_quant(model: nn.Module) -> int:
    targets = [
        (name, mod)
        for name, mod in list(model.named_modules())
        if isinstance(mod, (FakeQuantLinear, FakeQuantLoRALinear))
    ]
    for name, mod in targets:
        if isinstance(mod, FakeQuantLoRALinear):
            _set_submodule(model, name, mod.merge_into_linear())
        else:
            _set_submodule(model, name, mod.inner)
    return len(targets)


def run_qat(
    project_dir: Path | str,
    config: QATConfig | dict[str, Any],
    *,
    progress_cb: ProgressCallback | None = None,
    control_file: Path | None = None,
    log_fn: LogFn | None = None,
) -> dict[str, Any]:
    """Run STE Quantization-Aware Training and save a branched ``qat`` checkpoint."""
    proj = Path(project_dir).resolve()
    cfg = config if isinstance(config, QATConfig) else QATConfig.model_validate(dict(config))
    template = normalize_template(cfg.template)
    tracker = ProgressTracker(step_total=3, eta_scope="job")

    def _emit(payload: dict[str, Any]) -> None:
        if progress_cb is not None:
            progress_cb(payload)

    def _log(level: str, msg: str, extra: dict[str, Any] | None = None) -> None:
        if log_fn is not None:
            log_fn(level, msg, extra)

    _emit(
        tracker.start_phase(
            "prepare",
            "Loading Checkpoint & Calibration SFT Data",
            step_index=1,
            indeterminate=True,
            message=f"Preparing {cfg.scheme.upper()} QAT…",
        )
    )

    train_path = Path(cfg.dataset_path)
    if not train_path.is_absolute():
        train_path = (proj / train_path).resolve()
    val_path = None
    if cfg.validation_path and str(cfg.validation_path).strip():
        vp = Path(cfg.validation_path)
        val_path = vp.resolve() if vp.is_absolute() else (proj / vp).resolve()

    train_examples = load_sft_jsonl(train_path)
    val_examples = load_sft_jsonl(val_path) if val_path is not None else []
    if val_path is not None:
        assert_train_val_separation(
            train_examples, val_examples, train_path=train_path, val_path=val_path
        )

    random.seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    torch.manual_seed(int(cfg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg.seed))

    loaded = load_model_for_posttrain(
        proj,
        checkpoint_id=cfg.parent_checkpoint_id,
        checkpoint_path=cfg.parent_checkpoint_path,
        tokenizer_path=cfg.tokenizer_path,
        device=cfg.device,
        dtype=cfg.dtype,
        master_weights=not cfg.use_lora,
    )
    model = loaded.model

    special_tokens = list(loaded.config.data.tokenizer.special_tokens)
    model_seq_len = int(loaded.config.data.packing.seq_len)
    eff_max_seq_len = (
        min(int(cfg.max_seq_len), model_seq_len) if cfg.max_seq_len is not None else model_seq_len
    )
    train_rendered, _ = _tokenize_sft_examples(
        train_examples,
        tokenizer=loaded.tokenizer,
        template=template,
        special_tokens=special_tokens,
        max_seq_len=eff_max_seq_len,
    )
    if not train_rendered:
        raise ValueError("Zero supervised training examples available for QAT.")
    val_rendered, _ = _tokenize_sft_examples(
        val_examples,
        tokenizer=loaded.tokenizer,
        template=template,
        special_tokens=special_tokens,
        max_seq_len=eff_max_seq_len,
    )
    pad_id = train_rendered[0].special_ids.pad_id

    # Measure pre-QAT FP loss vs fake-quantized loss on a small probe slice
    eval_slice = val_rendered[:8] if val_rendered else train_rendered[:8]
    fp_probe = evaluate_sft_validation(
        model, eval_slice, batch_size=int(cfg.batch_size), pad_id=pad_id, device=loaded.device
    )

    wrappers = _wrap_fake_quant(
        model,
        scheme=cfg.scheme,
        group_size=int(cfg.group_size),
        enabled=True,
        use_lora=bool(cfg.use_lora),
        lora_rank=int(cfg.lora_rank),
    )
    fq_before_probe = evaluate_sft_validation(
        model, eval_slice, batch_size=int(cfg.batch_size), pad_id=pad_id, device=loaded.device
    )
    quant_mse_before = float(np.mean([w.quantization_mse() for w in wrappers]))

    # Respect warmup steps before activating fake quantization
    if cfg.qat_warmup_steps > 0:
        for w in wrappers:
            w.qat_enabled = False

    run_id = cfg.run_id or f"qat_{uuid.uuid4().hex[:10]}"
    run_name = cfg.run_name or f"{run_id}_{cfg.scheme}"
    eff_batch = int(cfg.batch_size) * int(cfg.grad_accum_steps)
    steps_per_epoch = max(1, math.ceil(len(train_rendered) / eff_batch))
    total_steps = (
        int(cfg.max_steps) if cfg.max_steps is not None else max(1, int(cfg.epochs) * steps_per_epoch)
    )
    warmup_steps = round(total_steps * float(cfg.warmup_ratio))
    if float(cfg.warmup_ratio) > 0.0 and total_steps > 1:
        warmup_steps = max(1, min(warmup_steps, total_steps - 1))

    tele_ctx = register_posttrain_run(
        proj,
        run_id=run_id,
        run_name=run_name,
        stage="qat",
        cfg=loaded.config,
        parent_checkpoint_id=loaded.checkpoint_id,
        device=str(loaded.device),
        env_meta={
            "posttrain_stage": "qat",
            "scheme": cfg.scheme,
            "group_size": int(cfg.group_size),
            "wrapped_layers": len(wrappers),
            "fp_loss_before": fp_probe.get("val_loss"),
            "quant_loss_before": fq_before_probe.get("val_loss"),
            "quant_mse_before": quant_mse_before,
        },
    )

    optimizer = _build_adamw(model, lr=float(cfg.learning_rate), weight_decay=float(cfg.weight_decay))
    _emit(
        tracker.start_phase(
            "train",
            f"QAT ({cfg.scheme.upper()})",
            step_index=2,
            total=float(total_steps),
            unit="steps",
            message=f"Step 0 / {total_steps}",
            details={"run_id": run_id, "stage": "qat", "scheme": cfg.scheme},
        )
    )
    _log("INFO", f"Starting {cfg.scheme.upper()} QAT run {run_id} ({total_steps} steps)")

    start_mono = time.perf_counter()
    step = 0
    tokens_seen = 0
    history: list[dict[str, Any]] = []
    last_val_metrics: dict[str, float] = {}
    last_checkpoint: CheckpointInfo | None = None
    final_status = "completed"

    try:
        model.train()
        order = list(range(len(train_rendered)))
        cursor = 0
        rng = random.Random(int(cfg.seed))
        rng.shuffle(order)

        def _next_mb():
            nonlocal cursor
            chosen = []
            for _ in range(int(cfg.batch_size)):
                if cursor >= len(order):
                    cursor = 0
                    rng.shuffle(order)
                chosen.append(train_rendered[order[cursor]])
                cursor += 1
            return chosen

        while step < total_steps:
            if _poll_cancel_requested(control_file):
                final_status = "cancelled"
                break
            if step >= int(cfg.qat_warmup_steps):
                for w in wrappers:
                    w.qat_enabled = True

            lr_mult = _cosine_lr_multiplier(
                step, total_steps, warmup_steps, float(cfg.min_lr_ratio)
            )
            cur_lr = float(cfg.learning_rate) * lr_mult
            for g in optimizer.param_groups:
                g["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            nll_sum = 0.0
            sup_total = 0
            for _ in range(int(cfg.grad_accum_steps)):
                in_ids, tgts, d_ids, sup_toks = _collate_sft_batch(
                    _next_mb(), pad_id=pad_id, device=loaded.device
                )
                out = _sft_forward(model, in_ids, tgts, d_ids)
                assert out.loss is not None and out.ce_loss is not None
                (out.loss * sup_toks).backward()
                nll_sum += float(out.ce_loss.item()) * sup_toks
                sup_total += sup_toks

            for p in model.parameters():
                if p.grad is not None:
                    p.grad.div_(max(1, sup_total))

            if float(cfg.grad_clip_norm) > 0.0:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        float(cfg.grad_clip_norm),
                        error_if_nonfinite=True,
                    ).item()
                )
            else:
                grad_norm = 0.0

            optimizer.step()
            step += 1
            tokens_seen += sup_total
            wall_s = time.perf_counter() - start_mono
            step_loss = nll_sum / float(max(1, sup_total))
            quant_mse = float(np.mean([w.quantization_mse() for w in wrappers]))

            scalars: dict[str, float] = {
                "train_loss": step_loss,
                "qat_loss": step_loss,
                "quant_mse": quant_mse,
                "lr": cur_lr,
                "grad_norm": grad_norm,
            }
            if val_rendered and (step % int(cfg.eval_every_steps) == 0 or step == total_steps):
                last_val_metrics = evaluate_sft_validation(
                    model,
                    val_rendered,
                    batch_size=int(cfg.batch_size),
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
            history.append(
                {
                    "step": step,
                    "qat_loss": round(step_loss, 6),
                    "quant_mse": round(quant_mse, 8),
                    "val_loss": last_val_metrics.get("val_loss"),
                    "lr": cur_lr,
                }
            )
            _emit(
                tracker.update(
                    float(step),
                    total=float(total_steps),
                    message=f"QAT {cfg.scheme.upper()} step {step}/{total_steps} | loss {step_loss:.4f} | qMSE {quant_mse:.2e}",
                    details={
                        "run_id": run_id,
                        "stage": "qat",
                        "step": step,
                        "qat_loss": _finite_float(step_loss, digits=5),
                        "quant_mse": _finite_float(quant_mse, digits=8),
                    },
                    force=(step == 1 or step == total_steps),
                )
            )

        for w in wrappers:
            w.qat_enabled = True
        fq_after_probe = evaluate_sft_validation(
            model, eval_slice, batch_size=int(cfg.batch_size), pad_id=pad_id, device=loaded.device
        )
        quant_mse_after = float(np.mean([w.quantization_mse() for w in wrappers]))
        _unwrap_fake_quant(model)

        qat_report = {
            "scheme": cfg.scheme,
            "group_size": int(cfg.group_size),
            "wrapped_layers": len(wrappers),
            "fp_loss_before": fp_probe.get("val_loss"),
            "quant_loss_before": fq_before_probe.get("val_loss"),
            "quant_loss_after": fq_after_probe.get("val_loss"),
            "quant_mse_before": quant_mse_before,
            "quant_mse_after": quant_mse_after,
            "steps_completed": step,
        }

        if step > 0:
            _emit(
                tracker.start_phase(
                    "checkpoint",
                    "Saving QAT Checkpoint",
                    step_index=3,
                    indeterminate=True,
                    message=f"Writing QAT checkpoint at step {step}…",
                )
            )
            last_checkpoint = save_branched_checkpoint(
                project_dir=proj,
                model=model,
                cfg=loaded.config,
                run_id=run_id,
                stage="qat",
                step=step,
                tokens_seen=tokens_seen,
                parent_checkpoint_id=loaded.checkpoint_id,
                parent_checkpoint_dir=loaded.checkpoint_dir,
                tokenizer_path=loaded.tokenizer_path,
                template=template,
                hyperparams=cfg.model_dump(mode="json"),
                metrics={"qat_loss": history[-1]["qat_loss"], **last_val_metrics},
                dataset_path=str(train_path),
                validation_path=str(val_path) if val_path else None,
                store=tele_ctx.storage,
                is_milestone=(final_status == "completed"),
                wall_time_s=time.perf_counter() - start_mono,
                hf_arch=model.hf_overrides or None,
                extra_meta={"qat_report": qat_report},
            )
            (last_checkpoint.path / "qat_meta.json").write_text(
                json.dumps(qat_report, indent=2, ensure_ascii=False, allow_nan=False),
                encoding="utf-8",
            )

        tele_ctx.storage.update_run_status(
            run_id, final_status, pid=None, finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        )
        if final_status == "completed":
            _emit(tracker.complete(f"Completed {cfg.scheme.upper()} QAT ({step} steps)"))
        return {
            "status": final_status,
            "stage": "qat",
            "run_id": run_id,
            "checkpoint": last_checkpoint.to_dict() if last_checkpoint else None,
            "steps_completed": step,
            "qat_report": qat_report,
            "history": history,
        }
    except Exception:
        tele_ctx.storage.update_run_status(
            run_id, "failed", finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        )
        raise
    finally:
        tele_ctx.storage.close()


__all__ = [
    "FakeQuantLinear",
    "QATConfig",
    "fake_quantize_act_ste",
    "fake_quantize_weight_ste",
    "run_qat",
]
