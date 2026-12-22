"""Tier 0-2 telemetry extractors, SQLite persistence, and live WS event writer."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from fit.config.schema import FitConfig
from fit.telemetry.storage import TelemetryStorage


def _append_event(
    events_path: Path | None, channel: str, run_id: str, payload: dict[str, Any]
) -> None:
    if events_path is None:
        return
    events_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "channel": channel,
        "run_id": run_id,
        "ts": time.time(),
        "payload": payload,
    }
    with events_path.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
        )


def _classify_param_component(name: str) -> str:
    if "embed_tokens" in name:
        return "embed"
    if "lm_head" in name:
        return "lm_head"
    if any(k in name for k in ("q_proj", "k_proj", "v_proj", "q_norm", "k_norm")):
        return "attn_qkv"
    if "o_proj" in name:
        return "attn_o"
    if any(k in name for k in ("gate_proj", "up_proj")):
        return "mlp_gate_up"
    if "down_proj" in name:
        return "mlp_down"
    return "norms"


def compute_component_grad_norms(model: nn.Module) -> dict[str, float]:
    """Compute global and per-component L2 gradient norms cleanly in float32."""
    sq_by_comp: dict[str, float] = {
        "embed": 0.0,
        "attn_qkv": 0.0,
        "attn_o": 0.0,
        "mlp_gate_up": 0.0,
        "mlp_down": 0.0,
        "lm_head": 0.0,
        "norms": 0.0,
    }
    seen: set[int] = set()
    total_sq = 0.0
    for name, param in model.named_parameters():
        if param.grad is None or id(param) in seen:
            continue
        seen.add(id(param))
        g_norm_sq = float(param.grad.detach().float().pow(2).sum().item())
        total_sq += g_norm_sq
        comp = _classify_param_component(name)
        sq_by_comp[comp] += g_norm_sq

    out = {"global": math.sqrt(total_sq)}
    for comp, val in sq_by_comp.items():
        out[comp] = math.sqrt(val)
    return out


def compute_component_weight_rms(model: nn.Module) -> dict[str, float]:
    """Compute per-component parameter RMS in float32."""
    sq_by_comp: dict[str, float] = {}
    cnt_by_comp: dict[str, int] = {}
    seen: set[int] = set()
    for name, param in model.named_parameters():
        if id(param) in seen:
            continue
        seen.add(id(param))
        comp = _classify_param_component(name)
        sq_by_comp[comp] = sq_by_comp.get(comp, 0.0) + float(
            param.detach().float().pow(2).sum().item()
        )
        cnt_by_comp[comp] = cnt_by_comp.get(comp, 0) + param.numel()

    return {
        comp: math.sqrt(sq / max(cnt_by_comp[comp], 1))
        for comp, sq in sq_by_comp.items()
        if cnt_by_comp.get(comp, 0) > 0
    }


def compute_layer_grad_norms_and_weight_rms(model: nn.Module) -> tuple[list[float], list[float]]:
    """Compute per-layer L2 gradient norm and weight RMS vectors."""
    layers = getattr(model, "layers", [])
    grad_norms: list[float] = []
    weight_rms: list[float] = []
    for block in layers:
        g_sq = 0.0
        w_sq = 0.0
        w_cnt = 0
        for p in block.parameters():
            w_sq += float(p.detach().float().pow(2).sum().item())
            w_cnt += p.numel()
            if p.grad is not None:
                g_sq += float(p.grad.detach().float().pow(2).sum().item())
        grad_norms.append(math.sqrt(g_sq))
        weight_rms.append(math.sqrt(w_sq / max(w_cnt, 1)))
    return grad_norms, weight_rms


@torch.no_grad()
def capture_layer_weights_cpu(model: nn.Module) -> list[list[torch.Tensor]]:
    """Snapshot per-layer weights on CPU RAM (zero VRAM overhead) prior to optimizer.step()."""
    layers = getattr(model, "layers", [])
    snapshots: list[list[torch.Tensor]] = []
    for block in layers:
        snapshots.append([p.detach().cpu().float().clone() for p in block.parameters()])
    return snapshots


@torch.no_grad()
def compute_layer_update_weight_ratios(
    model: nn.Module,
    pre_step_weights: list[list[torch.Tensor]],
) -> list[float]:
    """Compute per-layer `||ΔW||₂ / ||W||₂` between pre-step and post-step weights."""
    layers = getattr(model, "layers", [])
    ratios: list[float] = []
    for block, prev_list in zip(layers, pre_step_weights, strict=False):
        delta_sq = 0.0
        weight_sq = 0.0
        for p, prev in zip(block.parameters(), prev_list, strict=True):
            cur = p.detach().cpu().float()
            delta_sq += float((cur - prev).pow(2).sum().item())
            weight_sq += float(prev.pow(2).sum().item())
        ratios.append(math.sqrt(delta_sq) / max(math.sqrt(weight_sq), 1e-12))
    return ratios


class TelemetryCollector:
    """Writes Tier 0-2 telemetry into SQLite WAL, metrics.jsonl, and live event streams."""

    def __init__(
        self,
        storage: TelemetryStorage,
        run_id: str,
        config: FitConfig,
        *,
        events_path: Path | None = None,
    ) -> None:
        self.storage = storage
        self.run_id = run_id
        self.config = config
        self.events_path = events_path

    def log_tier0(
        self,
        *,
        step: int,
        tokens_seen: int,
        wall_time_s: float,
        metrics: dict[str, float],
    ) -> dict[str, float]:
        clean = {
            str(k): float(v)
            for k, v in metrics.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
        }
        if clean:
            self.storage.log_scalars_batch(
                run_id=self.run_id,
                step=int(step),
                tokens_seen=int(tokens_seen),
                wall_time_s=float(wall_time_s),
                metrics=clean,
            )
            _append_event(
                self.events_path,
                "metrics.t0",
                self.run_id,
                {
                    "step": int(step),
                    "tokens_seen": int(tokens_seen),
                    "wall_time_s": float(wall_time_s),
                    "metrics": clean,
                },
            )
        return clean

    def log_tier1(
        self,
        *,
        step: int,
        tokens_seen: int,
        wall_time_s: float,
        model: nn.Module,
        optimizer_telemetry: dict[str, Any],
        pre_clip_norms: dict[str, float],
        post_clip_norms: dict[str, float] | None = None,
        pre_step_weights: list[list[torch.Tensor]] | None = None,
        clip_rate_pct: float = 0.0,
        log_z: float = 0.0,
        fp8_overflow_pct: float = 0.0,
        qk_clip_count: int = 0,
    ) -> dict[str, Any]:
        scalars: dict[str, float] = {
            "log_z": float(log_z),
            "grad_clip_rate_pct": float(clip_rate_pct),
            "normuon_ortho_residual": float(optimizer_telemetry.get("ortho_residual", 0.0)),
            "cautious_wd_active_pct": float(optimizer_telemetry.get("cautious_wd_pct", 100.0)),
            "qk_clip_count": float(qk_clip_count),
            "fp8_overflow_pct": float(fp8_overflow_pct),
        }

        for comp, val in pre_clip_norms.items():
            if comp == "global":
                scalars["grad_norm/global_pre_clip"] = val
                scalars["grad_norm/global"] = val
            else:
                scalars[f"grad_norm/{comp}"] = val
                scalars[f"grad_norm/{comp}_pre_clip"] = val

        if post_clip_norms is not None:
            for comp, val in post_clip_norms.items():
                if comp == "global":
                    scalars["grad_norm/global_post_clip"] = val
                else:
                    scalars[f"grad_norm/{comp}_post_clip"] = val

        for comp, val in compute_component_weight_rms(model).items():
            scalars[f"weight_rms/{comp}"] = val

        clean_scalars = {k: float(v) for k, v in scalars.items() if math.isfinite(float(v))}
        if clean_scalars:
            self.storage.log_scalars_batch(
                run_id=self.run_id,
                step=int(step),
                tokens_seen=int(tokens_seen),
                wall_time_s=float(wall_time_s),
                metrics=clean_scalars,
            )

        layer_grad_norms, layer_weight_rms = compute_layer_grad_norms_and_weight_rms(model)
        layer_payload: dict[str, list[float]] = {
            "grad_norm": layer_grad_norms,
            "weight_rms": layer_weight_rms,
        }
        self.storage.log_layer_metrics(
            run_id=self.run_id, step=int(step), key="grad_norm", layer_values=layer_grad_norms
        )
        self.storage.log_layer_metrics(
            run_id=self.run_id, step=int(step), key="weight_rms", layer_values=layer_weight_rms
        )

        if pre_step_weights is not None:
            ratios = compute_layer_update_weight_ratios(model, pre_step_weights)
            self.storage.log_layer_metrics(
                run_id=self.run_id,
                step=int(step),
                key="update_weight_ratio",
                layer_values=ratios,
            )
            layer_payload["update_weight_ratio"] = ratios

        _append_event(
            self.events_path,
            "metrics.t1",
            self.run_id,
            {
                "step": int(step),
                "tokens_seen": int(tokens_seen),
                "wall_time_s": float(wall_time_s),
                "scalars": clean_scalars,
                "layers": layer_payload,
            },
        )
        return {"scalars": clean_scalars, "layers": layer_payload}

    @torch.no_grad()
    def run_eager_probe_tier2(
        self,
        *,
        step: int,
        tokens_seen: int,
        model: nn.Module,
        batch_ids: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Run 1 fixed validation micro-batch in temporary eager mode for Tier 2 matrices & layer stats."""
        was_training = model.training
        model.eval()
        try:
            out = model(
                batch_ids,
                doc_ids=doc_ids,
                compute_loss=False,
                capture_diagnostics=True,
                force_eager=True,
            )
        finally:
            if was_training:
                model.train()

        diags: Sequence[Any] = out.layer_diagnostics
        if not diags:
            return {}

        max_logit_rows = [
            d.attn_max_logit.detach().cpu().float().numpy()
            for d in diags
            if d.attn_max_logit is not None
        ]
        entropy_rows = [
            d.attn_entropy.detach().cpu().float().numpy()
            for d in diags
            if d.attn_entropy is not None
        ]

        matrices: dict[str, list[list[float]]] = {}
        if max_logit_rows:
            mat_max = np.stack(max_logit_rows, axis=0).astype(np.float32)
            self.storage.log_matrix_metric(
                run_id=self.run_id, step=int(step), key="attn_max_logit_lxH", matrix=mat_max
            )
            matrices["attn_max_logit_lxH"] = mat_max.tolist()
        if entropy_rows:
            mat_ent = np.stack(entropy_rows, axis=0).astype(np.float32)
            self.storage.log_matrix_metric(
                run_id=self.run_id, step=int(step), key="attn_entropy_lxH", matrix=mat_ent
            )
            matrices["attn_entropy_lxH"] = mat_ent.tolist()

        layer_vectors: dict[str, list[float]] = {
            "resid_rms": [float(d.resid_rms or 0.0) for d in diags],
            "mlp_rms": [float(d.mlp_rms or 0.0) for d in diags],
            "act_kurtosis": [float(d.act_kurtosis or 0.0) for d in diags],
            "act_max_to_rms": [float(d.act_max_to_rms or 0.0) for d in diags],
            "mlp_sparsity": [float(d.mlp_sparsity or 0.0) for d in diags],
            "resid_cos_sim": [float(d.resid_cos_sim or 0.0) for d in diags],
        }
        for key, vec in layer_vectors.items():
            self.storage.log_layer_metrics(
                run_id=self.run_id, step=int(step), key=key, layer_values=vec
            )

        _append_event(
            self.events_path,
            "metrics.t2",
            self.run_id,
            {
                "step": int(step),
                "tokens_seen": int(tokens_seen),
                "layers": layer_vectors,
                "matrices": {
                    k: {"rows": len(v), "cols": len(v[0]) if v else 0} for k, v in matrices.items()
                },
            },
        )
        return {"layers": layer_vectors, "matrices": matrices}


__all__ = [
    "TelemetryCollector",
    "capture_layer_weights_cpu",
    "compute_component_grad_norms",
    "compute_component_weight_rms",
    "compute_layer_grad_norms_and_weight_rms",
    "compute_layer_update_weight_ratios",
]
