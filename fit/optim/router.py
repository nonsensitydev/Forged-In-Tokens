"""Parameter-group router (2D hidden matrices vs embeddings/1D) and width auto-scaling."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from fit.config.schema import FitConfig
from fit.core.registry import OPTIM_REGISTRY, load_plugins

_REF_WIDTH = 960.0


def partition_parameters(
    model: nn.Module,
) -> tuple[
    list[tuple[str, nn.Parameter]], list[tuple[str, nn.Parameter]], list[tuple[str, nn.Parameter]]
]:
    """Partition model parameters into `(matrix_2d, embed_or_head, norm_or_1d)` without duplicates."""
    matrix_2d: list[tuple[str, nn.Parameter]] = []
    embed_or_head: list[tuple[str, nn.Parameter]] = []
    norm_or_1d: list[tuple[str, nn.Parameter]] = []

    seen_ids: set[int] = set()
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)

        is_embed_or_head = (
            "embed_tokens" in name or "lm_head" in name or "loop_step_embed" in name
        )
        if param.ndim == 2 and not is_embed_or_head:
            matrix_2d.append((name, param))
        elif is_embed_or_head:
            embed_or_head.append((name, param))
        else:
            norm_or_1d.append((name, param))

    return matrix_2d, embed_or_head, norm_or_1d


class HybridOptimizer:
    """Unified optimizer combining a 2D matrix optimizer (e.g. NorMuon) and 1D/embed optimizer."""

    def __init__(
        self,
        *,
        matrix_optimizer: torch.optim.Optimizer | None,
        other_optimizer: torch.optim.Optimizer | None,
        routing_summary: dict[str, Any],
    ) -> None:
        self.matrix_optimizer = matrix_optimizer
        self.other_optimizer = other_optimizer
        self.routing_summary = routing_summary
        self.current_lr_multiplier: float = 1.0

        self._matrix_base_lrs: list[float] = (
            [float(g["lr"]) for g in matrix_optimizer.param_groups]
            if matrix_optimizer is not None
            else []
        )
        self._other_base_lrs: list[float] = (
            [float(g["lr"]) for g in other_optimizer.param_groups]
            if other_optimizer is not None
            else []
        )

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.matrix_optimizer is not None:
            self.matrix_optimizer.zero_grad(set_to_none=set_to_none)
        if self.other_optimizer is not None:
            self.other_optimizer.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        if self.matrix_optimizer is not None:
            self.matrix_optimizer.step()
        if self.other_optimizer is not None:
            self.other_optimizer.step()

    def set_lr_multiplier(self, multiplier: float) -> None:
        mult = float(multiplier)
        self.current_lr_multiplier = mult
        if self.matrix_optimizer is not None:
            for group, base_lr in zip(
                self.matrix_optimizer.param_groups, self._matrix_base_lrs, strict=True
            ):
                group["lr"] = base_lr * mult
        if self.other_optimizer is not None:
            for group, base_lr in zip(
                self.other_optimizer.param_groups, self._other_base_lrs, strict=True
            ):
                group["lr"] = base_lr * mult

    def get_lrs(self) -> dict[str, float]:
        out: dict[str, float] = {}
        if self.matrix_optimizer is not None and self.matrix_optimizer.param_groups:
            out["lr/matrix_2d"] = float(self.matrix_optimizer.param_groups[0]["lr"])
        if self.other_optimizer is not None and self.other_optimizer.param_groups:
            out["lr/other_params"] = float(self.other_optimizer.param_groups[0]["lr"])
        return out

    def get_telemetry(self) -> dict[str, Any]:
        telem: dict[str, Any] = {
            "ortho_residual": 0.0,
            "cautious_wd_pct": 100.0,
        }
        if self.matrix_optimizer is not None:
            if hasattr(self.matrix_optimizer, "last_ortho_residual"):
                telem["ortho_residual"] = float(self.matrix_optimizer.last_ortho_residual)
            if hasattr(self.matrix_optimizer, "last_cautious_wd_pct"):
                telem["cautious_wd_pct"] = float(self.matrix_optimizer.last_cautious_wd_pct)
        return telem

    def state_dict(self) -> dict[str, Any]:
        return {
            "current_lr_multiplier": self.current_lr_multiplier,
            "matrix_optimizer": (
                self.matrix_optimizer.state_dict() if self.matrix_optimizer is not None else None
            ),
            "other_optimizer": (
                self.other_optimizer.state_dict() if self.other_optimizer is not None else None
            ),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if self.matrix_optimizer is not None and state.get("matrix_optimizer") is not None:
            self.matrix_optimizer.load_state_dict(state["matrix_optimizer"])
        if self.other_optimizer is not None and state.get("other_optimizer") is not None:
            self.other_optimizer.load_state_dict(state["other_optimizer"])
        if "current_lr_multiplier" in state:
            self.set_lr_multiplier(float(state["current_lr_multiplier"]))


def build_optimizer(model: nn.Module, config: FitConfig | Mapping[str, Any]) -> HybridOptimizer:
    """Construct the routed HybridOptimizer from validated FIT configuration."""
    load_plugins()
    cfg = config if isinstance(config, FitConfig) else FitConfig.model_validate(dict(config))
    d_model = float(cfg.model.d_model)
    opt_cfg = cfg.optimizer
    m2d_cfg = opt_cfg.matrix_2d
    other_cfg = opt_cfg.other_params

    matrix_2d, embed_or_head, norm_or_1d = partition_parameters(model)

    if opt_cfg.width_auto_scale:
        lr_scale = math.sqrt(_REF_WIDTH / max(d_model, 1.0))
        wd_scale = (_REF_WIDTH / max(d_model, 1.0)) ** 2
    else:
        lr_scale = 1.0
        wd_scale = 1.0

    eff_2d_lr = float(m2d_cfg.lr) * lr_scale
    eff_2d_wd = float(m2d_cfg.weight_decay) * wd_scale
    eff_other_lr = float(other_cfg.lr) * lr_scale
    eff_other_wd = float(other_cfg.weight_decay) * wd_scale

    matrix_opt: torch.optim.Optimizer | None = None
    if matrix_2d:
        m_params = [p for _, p in matrix_2d]
        if m2d_cfg.plugin in ("normuon", "muon"):
            hp = OPTIM_REGISTRY.validate(
                m2d_cfg.plugin,
                lr=eff_2d_lr,
                momentum=float(m2d_cfg.momentum),
                ortho_method=m2d_cfg.ortho_method,
                ortho_steps=int(m2d_cfg.ortho_steps),
                cautious_wd=bool(m2d_cfg.cautious_wd),
                weight_decay=eff_2d_wd,
            )
            matrix_opt = OPTIM_REGISTRY.get(m2d_cfg.plugin)(m_params, **hp)
        elif m2d_cfg.plugin in ("adamw", "adamw_8bit"):
            hp = OPTIM_REGISTRY.validate(
                m2d_cfg.plugin,
                lr=eff_2d_lr,
                betas=tuple(other_cfg.betas),
                weight_decay=eff_2d_wd,
            )
            matrix_opt = OPTIM_REGISTRY.get(m2d_cfg.plugin)(m_params, **hp)
        elif m2d_cfg.plugin == "lion":
            hp = OPTIM_REGISTRY.validate(
                m2d_cfg.plugin,
                lr=eff_2d_lr,
                weight_decay=eff_2d_wd,
                cautious_wd=bool(m2d_cfg.cautious_wd),
            )
            matrix_opt = OPTIM_REGISTRY.get(m2d_cfg.plugin)(m_params, **hp)
        else:
            raise ValueError(f"Unsupported matrix_2d optimizer plugin {m2d_cfg.plugin!r}")

    other_opt: torch.optim.Optimizer | None = None
    other_groups: list[dict[str, Any]] = []
    if embed_or_head:
        other_groups.append({"params": [p for _, p in embed_or_head], "weight_decay": eff_other_wd})
    if norm_or_1d:
        other_groups.append({"params": [p for _, p in norm_or_1d], "weight_decay": 0.0})

    if other_groups:
        if other_cfg.plugin in ("adamw", "adamw_8bit", "lion"):
            hp = OPTIM_REGISTRY.validate(
                other_cfg.plugin,
                lr=eff_other_lr,
                betas=tuple(other_cfg.betas),
                weight_decay=eff_other_wd,
            )
            other_opt = OPTIM_REGISTRY.get(other_cfg.plugin)(other_groups, **hp)
        else:
            raise ValueError(f"Unsupported other_params optimizer plugin {other_cfg.plugin!r}")

    routing_summary = {
        "width_auto_scale": bool(opt_cfg.width_auto_scale),
        "ref_width": _REF_WIDTH,
        "d_model": d_model,
        "lr_scale": round(lr_scale, 6),
        "wd_scale": round(wd_scale, 6),
        "matrix_2d": {
            "plugin": m2d_cfg.plugin,
            "param_tensors": len(matrix_2d),
            "param_count": sum(p.numel() for _, p in matrix_2d),
            "base_lr": float(m2d_cfg.lr),
            "effective_lr": eff_2d_lr,
            "base_wd": float(m2d_cfg.weight_decay),
            "effective_wd": eff_2d_wd,
            "fallback_active": bool(getattr(matrix_opt, "fallback_active", False)),
            "fallback_reason": getattr(matrix_opt, "fallback_reason", None),
        },
        "other_params": {
            "plugin": other_cfg.plugin,
            "embed_or_head_tensors": len(embed_or_head),
            "norm_or_1d_tensors": len(norm_or_1d),
            "param_count": sum(p.numel() for _, p in embed_or_head)
            + sum(p.numel() for _, p in norm_or_1d),
            "base_lr": float(other_cfg.lr),
            "effective_lr": eff_other_lr,
            "base_wd": float(other_cfg.weight_decay),
            "effective_wd": eff_other_wd,
            "fallback_active": bool(getattr(other_opt, "fallback_active", False)),
            "fallback_reason": getattr(other_opt, "fallback_reason", None),
        },
    }
    return HybridOptimizer(
        matrix_optimizer=matrix_opt,
        other_optimizer=other_opt,
        routing_summary=routing_summary,
    )


__all__ = ["HybridOptimizer", "build_optimizer", "partition_parameters"]
