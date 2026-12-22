"""Model Pruning: Magnitude, Wanda (activation-aware), 2:4 semi-structured, Depth, and Width."""

from __future__ import annotations

import json
import math
import time
import uuid
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field
from torch import nn

from fit.core.progress import ProgressCallback, ProgressTracker
from fit.modeling.transformer import DecoderOnlyLM
from fit.posttrain.checkpoints import (
    load_model_for_posttrain,
    register_posttrain_run,
    save_branched_checkpoint,
)
from fit.posttrain.qlora import DEFAULT_LORA_TARGETS
from fit.posttrain.template import ChatTemplateConfig

_DEFAULT_CALIB_TEXTS = [
    "ประเทศไทยตั้งอยู่ในภูมิภาคเอเชียตะวันออกเฉียงใต้ มีเมืองหลวงคือกรุงเทพมหานครและมีวัฒนธรรมที่หลากหลาย",
    "Large language models learn language patterns by predicting the next token across diverse corpora.",
    "คำถาม: ทำไมการนอนหลับให้เพียงพอจึงสำคัญต่อสมอง คำตอบ: ช่วยฟื้นฟูความจำและจัดระเบียบข้อมูล",
    "To prune a neural network safely, compare activation-weighted importance before removing weights.",
]


class PruneConfig(BaseModel):
    """Configuration for unstructured, 2:4 semi-structured, depth, or width model pruning."""

    parent_checkpoint_id: str | None = None
    parent_checkpoint_path: str | None = None
    method: Literal["magnitude", "wanda", "structured_depth", "structured_width"] = "wanda"
    sparsity: float = Field(default=0.3, ge=0.05, le=0.9)
    pattern_2_4: bool = False
    drop_layers: int = Field(default=2, ge=1, le=64)
    width_keep_ratio: float = Field(default=0.75, ge=0.25, le=0.95)
    calibration_path: str | None = None
    calibration_samples: int = Field(default=16, ge=1, le=256)
    max_seq_len: int = Field(default=256, ge=16, le=2048)
    device: str = "auto"
    dtype: str = "auto"
    run_id: str | None = None
    run_name: str | None = None


def _load_calibration_batches(
    tokenizer: Any,
    *,
    calibration_path: Path | None,
    max_samples: int,
    max_seq_len: int,
    device: torch.device,
) -> list[torch.Tensor]:
    texts: list[str] = []
    if calibration_path is not None and calibration_path.is_file():
        if calibration_path.suffix.lower() in (".jsonl", ".ndjson"):
            for line in calibration_path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row.get("messages"), list):
                    txt = " ".join(str(m.get("content") or "") for m in row["messages"])
                else:
                    txt = str(row.get("text") or row.get("prompt") or "")
                if txt.strip():
                    texts.append(txt.strip())
                if len(texts) >= max_samples:
                    break
        elif calibration_path.suffix.lower() == ".parquet":
            import polars as pl

            df = pl.read_parquet(calibration_path, n_rows=max_samples)
            col = next(
                (c for c in ("text", "content", "document", "prompt") if c in df.columns),
                df.columns[0],
            )
            texts = [str(v).strip() for v in df[col].to_list() if v is not None and str(v).strip()]

    if not texts:
        texts = list(_DEFAULT_CALIB_TEXTS)[:max_samples]

    batches: list[torch.Tensor] = []
    for text in texts[:max_samples]:
        ids = tokenizer.encode(text).ids[:max_seq_len]
        if len(ids) >= 2:
            batches.append(torch.tensor([ids], dtype=torch.long, device=device))
    if not batches:
        ids = [0, 1, 2, 3][:max_seq_len]
        batches.append(torch.tensor([ids], dtype=torch.long, device=device))
    return batches


@torch.no_grad()
def _eval_calibration_loss(model: DecoderOnlyLM, batches: list[torch.Tensor]) -> float:
    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_toks = 0
    try:
        for seq in batches:
            if seq.shape[1] < 2:
                continue
            inp = seq[:, :-1]
            tgt = seq[:, 1:]
            out = model(inp, targets=tgt, ignore_index=-100)
            if out.ce_loss is not None:
                n = int(tgt.numel())
                val = float(out.ce_loss.item())
                if math.isfinite(val):
                    total_nll += val * n
                    total_toks += n
    finally:
        if was_training:
            model.train()
    return round(total_nll / max(1, total_toks), 6) if total_toks else 0.0


def _apply_2_4_mask(scores: torch.Tensor) -> torch.Tensor:
    """Keep exactly 2 largest entries per group of 4 along the input dimension."""
    out_f, in_f = scores.shape
    pad = (4 - (in_f % 4)) % 4
    s = F.pad(scores, (0, pad), value=float("inf")) if pad > 0 else scores
    grouped = s.view(out_f, -1, 4)
    _, keep_idx = torch.topk(grouped, k=2, dim=-1, largest=True)
    mask = torch.zeros_like(grouped, dtype=torch.bool)
    mask.scatter_(-1, keep_idx, True)
    flat = mask.view(out_f, -1)
    return flat[:, :in_f] if pad > 0 else flat


def _apply_unstructured_mask(
    scores: torch.Tensor, *, sparsity: float, pattern_2_4: bool
) -> torch.Tensor:
    if pattern_2_4:
        return _apply_2_4_mask(scores)
    # Row-wise pruning (Wanda standard) preserves balanced neuron capacity
    k_drop = round(scores.shape[1] * float(sparsity))
    if k_drop <= 0:
        return torch.ones_like(scores, dtype=torch.bool)
    if k_drop >= scores.shape[1]:
        k_drop = scores.shape[1] - 1
    thresh = torch.kthvalue(scores.float(), k_drop, dim=1, keepdim=True).values
    return scores.float() > thresh


def _compute_zero_fraction(model: nn.Module, targets: set[str]) -> float:
    zeros = 0
    total = 0
    for name, mod in model.named_modules():
        if name.rsplit(".", 1)[-1] in targets and isinstance(mod, nn.Linear):
            zeros += int((mod.weight == 0).sum().item())
            total += int(mod.weight.numel())
    return round(zeros / max(1, total), 6)


def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _slice_linear_out(linear: nn.Linear, keep_idx: torch.Tensor) -> nn.Linear:
    new_lin = nn.Linear(
        linear.in_features,
        int(keep_idx.numel()),
        bias=(linear.bias is not None),
        device=linear.weight.device,
        dtype=linear.weight.dtype,
    )
    with torch.no_grad():
        new_lin.weight.copy_(linear.weight[keep_idx])
        if linear.bias is not None and new_lin.bias is not None:
            new_lin.bias.copy_(linear.bias[keep_idx])
    return new_lin


def _slice_linear_in(linear: nn.Linear, keep_idx: torch.Tensor) -> nn.Linear:
    new_lin = nn.Linear(
        int(keep_idx.numel()),
        linear.out_features,
        bias=(linear.bias is not None),
        device=linear.weight.device,
        dtype=linear.weight.dtype,
    )
    with torch.no_grad():
        new_lin.weight.copy_(linear.weight[:, keep_idx])
        if linear.bias is not None and new_lin.bias is not None:
            new_lin.bias.copy_(linear.bias)
    return new_lin


@torch.no_grad()
def run_prune(
    project_dir: Path | str,
    config: PruneConfig | dict[str, Any],
    *,
    progress_cb: ProgressCallback | None = None,
    control_file: Path | None = None,
    log_fn: Any | None = None,
) -> dict[str, Any]:
    """Prune a FIT or imported HuggingFace checkpoint and save a branched ``pruned`` checkpoint."""
    proj = Path(project_dir).resolve()
    cfg = config if isinstance(config, PruneConfig) else PruneConfig.model_validate(dict(config))
    tracker = ProgressTracker(step_total=3, eta_scope="job")

    def _emit(payload: dict[str, Any]) -> None:
        if progress_cb is not None:
            progress_cb(payload)

    _emit(
        tracker.start_phase(
            "prepare",
            "Loading Checkpoint & Calibration Data",
            step_index=1,
            indeterminate=True,
            message=f"Preparing {cfg.method} pruning…",
        )
    )

    loaded = load_model_for_posttrain(
        proj,
        checkpoint_id=cfg.parent_checkpoint_id,
        checkpoint_path=cfg.parent_checkpoint_path,
        device=cfg.device,
        dtype=cfg.dtype,
    )
    model = loaded.model
    if "hybrid_text" in model.hf_overrides and cfg.method in (
        "structured_depth",
        "structured_width",
    ):
        raise ValueError(
            "Structured pruning cannot preserve this hybrid layer configuration. Choose magnitude or Wanda pruning."
        )
    model.eval()
    target_set = set(DEFAULT_LORA_TARGETS)

    calib_path = None
    if cfg.calibration_path and str(cfg.calibration_path).strip():
        cp = Path(cfg.calibration_path)
        calib_path = cp.resolve() if cp.is_absolute() else (proj / cp).resolve()

    batches = _load_calibration_batches(
        loaded.tokenizer,
        calibration_path=calib_path,
        max_samples=int(cfg.calibration_samples),
        max_seq_len=min(int(cfg.max_seq_len), int(loaded.config.data.packing.seq_len)),
        device=loaded.device,
    )

    params_before = _count_params(model)
    loss_before = _eval_calibration_loss(model, batches)
    report_details: dict[str, Any] = {}
    new_cfg_dict = loaded.config.model_dump(mode="python")
    new_hf_arch = dict(model.hf_overrides) if model.hf_overrides else None

    _emit(
        tracker.start_phase(
            "prune",
            f"Pruning ({cfg.method})",
            step_index=2,
            indeterminate=True,
            message=f"Applying {cfg.method} across {len(model.layers)} layers…",
        )
    )

    if cfg.method == "magnitude":
        pruned_layers = 0
        for name, mod in model.named_modules():
            if name.rsplit(".", 1)[-1] in target_set and isinstance(mod, nn.Linear):
                keep = _apply_unstructured_mask(
                    mod.weight.abs(), sparsity=cfg.sparsity, pattern_2_4=cfg.pattern_2_4
                )
                mod.weight.mul_(keep.to(dtype=mod.weight.dtype))
                pruned_layers += 1
        report_details = {"pruned_linear_layers": pruned_layers, "pattern_2_4": cfg.pattern_2_4}

    elif cfg.method == "wanda":
        act_sq_sum: dict[str, torch.Tensor] = {}
        act_counts: dict[str, int] = {}
        handles = []

        def _make_hook(mod_name: str):
            def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                sq = x.pow(2).sum(dim=0).cpu()
                if mod_name in act_sq_sum:
                    act_sq_sum[mod_name] += sq
                    act_counts[mod_name] += x.shape[0]
                else:
                    act_sq_sum[mod_name] = sq
                    act_counts[mod_name] = x.shape[0]

            return _hook

        for name, mod in model.named_modules():
            if name.rsplit(".", 1)[-1] in target_set and isinstance(mod, nn.Linear):
                handles.append(mod.register_forward_pre_hook(_make_hook(name)))
        try:
            for seq in batches:
                model(seq, compute_loss=False)
        finally:
            for h in handles:
                h.remove()

        pruned_layers = 0
        for name, mod in model.named_modules():
            if name in act_sq_sum and isinstance(mod, nn.Linear):
                norm = torch.sqrt(act_sq_sum[name] / max(1, act_counts[name])).to(
                    device=mod.weight.device, dtype=torch.float32
                )
                scores = mod.weight.detach().float().abs() * norm.unsqueeze(0)
                keep = _apply_unstructured_mask(
                    scores, sparsity=cfg.sparsity, pattern_2_4=cfg.pattern_2_4
                )
                mod.weight.mul_(keep.to(dtype=mod.weight.dtype))
                pruned_layers += 1
        report_details = {
            "pruned_linear_layers": pruned_layers,
            "pattern_2_4": cfg.pattern_2_4,
            "calibration_batches": len(batches),
        }

    elif cfg.method == "structured_depth":
        n_layers = len(model.layers)
        if n_layers <= 2:
            raise ValueError("Model must have more than 2 layers for structured depth pruning.")
        drop_n = min(int(cfg.drop_layers), n_layers - 2)
        bi_sum = [0.0] * n_layers
        bi_cnt = [0] * n_layers
        handles = []

        def _make_bi_hook(idx: int):
            def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...], out: Any) -> None:
                x_in = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                y_raw = out[0] if isinstance(out, tuple) else out
                x_out = y_raw.detach().float().reshape(-1, y_raw.shape[-1])
                cos = F.cosine_similarity(x_in, x_out, dim=-1).mean().item()
                bi_sum[idx] += 1.0 - float(cos)
                bi_cnt[idx] += 1

            return _hook

        for idx, blk in enumerate(model.layers):
            handles.append(blk.register_forward_hook(_make_bi_hook(idx)))
        try:
            for seq in batches:
                model(seq, compute_loss=False)
        finally:
            for h in handles:
                h.remove()

        scores = [
            {"layer": i, "block_influence": round(bi_sum[i] / max(1, bi_cnt[i]), 6)}
            for i in range(n_layers)
        ]
        # Protect first and last bookend layers
        interior = sorted(range(1, n_layers - 1), key=lambda i: scores[i]["block_influence"])
        dropped = sorted(interior[:drop_n])
        kept = [i for i in range(n_layers) if i not in set(dropped)]
        model.layers = nn.ModuleList([model.layers[i] for i in kept])
        model.n_layers = len(kept)
        new_cfg_dict["presets"]["model"] = "custom"
        new_cfg_dict["model"]["n_layers"] = len(kept)
        if new_hf_arch is not None:
            new_hf_arch["n_layers"] = len(kept)
            model.hf_overrides = new_hf_arch
        report_details = {
            "layers_before": n_layers,
            "layers_after": len(kept),
            "dropped_layers": dropped,
            "kept_layers": kept,
            "block_influence": scores,
        }

    elif cfg.method == "structured_width":
        old_hidden = int(model.layers[0].mlp.down_proj.in_features)
        new_hidden = max(16, (int(old_hidden * float(cfg.width_keep_ratio)) // 16) * 16)
        if new_hidden >= old_hidden:
            new_hidden = max(16, old_hidden - 16)
        if new_hidden < 16 or new_hidden >= old_hidden:
            raise ValueError(
                f"Cannot narrow mlp_hidden_dim={old_hidden} with keep_ratio={cfg.width_keep_ratio}."
            )

        act_sq: list[torch.Tensor] = [torch.zeros(old_hidden) for _ in range(len(model.layers))]
        counts = [0] * len(model.layers)
        handles = []

        def _make_mlp_hook(idx: int):
            def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                act_sq[idx] += x.pow(2).sum(dim=0).cpu()
                counts[idx] += x.shape[0]

            return _hook

        for idx, blk in enumerate(model.layers):
            handles.append(blk.mlp.down_proj.register_forward_pre_hook(_make_mlp_hook(idx)))
        try:
            for seq in batches:
                model(seq, compute_loss=False)
        finally:
            for h in handles:
                h.remove()

        for idx, blk in enumerate(model.layers):
            mlp = blk.mlp
            act_norm = torch.sqrt(act_sq[idx] / max(1, counts[idx])).to(
                device=mlp.down_proj.weight.device, dtype=torch.float32
            )
            w_norm = mlp.down_proj.weight.detach().float().norm(dim=0)
            score = act_norm * w_norm
            keep_idx = torch.topk(score, k=new_hidden, largest=True).indices.sort().values
            if hasattr(mlp, "gate_proj"):
                mlp.gate_proj = _slice_linear_out(mlp.gate_proj, keep_idx)
            mlp.up_proj = _slice_linear_out(mlp.up_proj, keep_idx)
            mlp.down_proj = _slice_linear_in(mlp.down_proj, keep_idx)

        new_cfg_dict["presets"]["model"] = "custom"
        new_cfg_dict["model"]["mlp_hidden_dim"] = new_hidden
        if new_hf_arch is not None:
            new_hf_arch["mlp_hidden_dim"] = new_hidden
            model.hf_overrides = new_hf_arch
        report_details = {
            "mlp_hidden_before": old_hidden,
            "mlp_hidden_after": new_hidden,
            "width_keep_ratio": float(cfg.width_keep_ratio),
        }

    from fit.config.schema import FitConfig

    updated_cfg = FitConfig.model_validate(new_cfg_dict)
    params_after = _count_params(model)
    zero_frac = _compute_zero_fraction(model, target_set)
    loss_after = _eval_calibration_loss(model, batches)
    size_red_pct = round(
        100.0 * (1.0 - (params_after * (1.0 - zero_frac)) / max(1, params_before)), 2
    )
    if cfg.method in ("structured_depth", "structured_width"):
        size_red_pct = round(100.0 * (1.0 - params_after / max(1, params_before)), 2)

    report = {
        "method": cfg.method,
        "sparsity": float(cfg.sparsity) if cfg.method in ("magnitude", "wanda") else None,
        "params_before": int(params_before),
        "params_after": int(params_after),
        "zero_fraction": float(zero_frac),
        "size_reduction_pct": float(size_red_pct),
        "eval_loss_before": loss_before,
        "eval_loss_after": loss_after,
        **report_details,
    }

    run_id = cfg.run_id or f"prune_{uuid.uuid4().hex[:10]}"
    run_name = cfg.run_name or f"{run_id}_{cfg.method}"
    tele_ctx = register_posttrain_run(
        proj,
        run_id=run_id,
        run_name=run_name,
        stage="pruned",
        cfg=updated_cfg,
        parent_checkpoint_id=loaded.checkpoint_id,
        device=str(loaded.device),
        env_meta={"posttrain_stage": "pruned", **report},
    )
    try:
        _emit(
            tracker.start_phase(
                "checkpoint",
                "Saving Pruned Checkpoint",
                step_index=3,
                indeterminate=True,
                message=f"Writing pruned checkpoint {run_id}…",
            )
        )
        ckpt = save_branched_checkpoint(
            project_dir=proj,
            model=model,
            cfg=updated_cfg,
            run_id=run_id,
            stage="pruned",
            step=0,
            tokens_seen=0,
            parent_checkpoint_id=loaded.checkpoint_id,
            parent_checkpoint_dir=loaded.checkpoint_dir,
            tokenizer_path=loaded.tokenizer_path,
            template=(loaded.posttrain_meta or {}).get("chat_template") or ChatTemplateConfig(),
            hyperparams=cfg.model_dump(mode="json"),
            metrics={"eval_loss_before": loss_before, "eval_loss_after": loss_after},
            dataset_path=str(calib_path or ""),
            store=tele_ctx.storage,
            is_milestone=True,
            hf_arch=new_hf_arch,
            extra_meta={"pruning_report": report},
        )
        (ckpt.path / "pruning_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        tele_ctx.storage.update_run_status(
            run_id,
            "completed",
            pid=None,
            finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        _emit(
            tracker.complete(
                f"Pruned via {cfg.method} (reduction {size_red_pct:.1f}%, loss {loss_before:.3f} → {loss_after:.3f})"
            )
        )
        return {
            "status": "completed",
            "stage": "pruned",
            "run_id": run_id,
            "checkpoint": ckpt.to_dict(),
            "report": report,
        }
    except Exception:
        tele_ctx.storage.update_run_status(
            run_id, "failed", finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        )
        raise
    finally:
        tele_ctx.storage.close()


__all__ = ["PruneConfig", "run_prune"]
