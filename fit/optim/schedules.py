"""Branchable WSD, Cosine, Linear, Constant LR schedules and Curriculum weight mixer."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import Field

from fit.config.schema import FitConfig
from fit.core.registry import SCHEDULE_REGISTRY, StrictParams


class ScheduleParams(StrictParams):
    total_tokens: int = Field(gt=0)
    warmup_tokens: int = Field(default=0, ge=0)
    decay_fraction: float = Field(default=0.10, ge=0.0, lt=1.0)
    min_lr_ratio: float = Field(default=0.01, ge=0.0, le=1.0)
    decay_shape: Literal["cosine", "linear_sqrt"] = "cosine"
    branch_start_tokens: int | None = Field(default=None, ge=0)


class BaseSchedule:
    """Token-based learning rate multiplier schedule."""

    name: str = "base"

    def __init__(self, total_tokens: int, warmup_tokens: int, min_lr_ratio: float) -> None:
        self.total_tokens = max(1, int(total_tokens))
        self.warmup_tokens = max(0, int(warmup_tokens))
        self.min_lr_ratio = float(min_lr_ratio)

    def lr_multiplier(self, tokens_seen: int) -> float:
        raise NotImplementedError

    def phase(self, tokens_seen: int) -> str:
        if tokens_seen < self.warmup_tokens:
            return "warmup"
        if tokens_seen >= self.total_tokens:
            return "complete"
        return "active"


class WSDSchedule(BaseSchedule):
    """Warmup -> Stable Plateau -> Branchable Cooldown Decay schedule."""

    name = "wsd"

    def __init__(
        self,
        total_tokens: int,
        warmup_tokens: int = 0,
        decay_fraction: float = 0.10,
        min_lr_ratio: float = 0.01,
        decay_shape: Literal["cosine", "linear_sqrt"] = "cosine",
        branch_start_tokens: int | None = None,
    ) -> None:
        super().__init__(
            total_tokens=total_tokens, warmup_tokens=warmup_tokens, min_lr_ratio=min_lr_ratio
        )
        self.decay_fraction = float(decay_fraction)
        self.decay_shape = decay_shape
        self.branch_start_tokens = branch_start_tokens
        if branch_start_tokens is not None:
            self.decay_start_tokens = int(branch_start_tokens)
            self.decay_tokens = max(1, self.total_tokens - self.decay_start_tokens)
        else:
            self.decay_tokens = max(0, math.ceil(self.total_tokens * self.decay_fraction))
            self.decay_start_tokens = max(self.warmup_tokens, self.total_tokens - self.decay_tokens)

    def lr_multiplier(self, tokens_seen: int) -> float:
        toks = max(0, int(tokens_seen))
        if self.warmup_tokens > 0 and toks < self.warmup_tokens:
            return float(toks + 1) / float(self.warmup_tokens)
        if self.decay_tokens <= 0 or toks < self.decay_start_tokens:
            return 1.0
        progress = min(
            1.0, float(toks - self.decay_start_tokens) / float(max(1, self.decay_tokens))
        )
        if self.decay_shape == "cosine":
            decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        else:
            # 1 - sqrt(progress) linear-sqrt annealing
            decay = max(0.0, 1.0 - math.sqrt(progress))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * decay

    def phase(self, tokens_seen: int) -> str:
        toks = max(0, int(tokens_seen))
        if toks < self.warmup_tokens:
            return "warmup"
        if toks >= self.total_tokens:
            return "complete"
        if self.decay_tokens > 0 and toks >= self.decay_start_tokens:
            return "cooldown"
        return "stable"

    def branch_cooldown(
        self,
        *,
        from_tokens: int,
        cooldown_tokens: int,
        decay_shape: Literal["cosine", "linear_sqrt"] = "cosine",
        min_lr_ratio: float | None = None,
    ) -> WSDSchedule:
        """Spawn an independent cooldown branch starting at `from_tokens` for `cooldown_tokens`."""
        cd = max(1, int(cooldown_tokens))
        start = max(0, int(from_tokens))
        return WSDSchedule(
            total_tokens=start + cd,
            warmup_tokens=min(self.warmup_tokens, start),
            decay_fraction=float(cd) / float(start + cd),
            min_lr_ratio=self.min_lr_ratio if min_lr_ratio is None else float(min_lr_ratio),
            decay_shape=decay_shape,
            branch_start_tokens=start,
        )


class CosineSchedule(BaseSchedule):
    """Linear warmup followed by cosine decay down to min_lr_ratio."""

    name = "cosine"

    def __init__(
        self,
        total_tokens: int,
        warmup_tokens: int = 0,
        decay_fraction: float = 0.10,
        min_lr_ratio: float = 0.01,
        decay_shape: Literal["cosine", "linear_sqrt"] = "cosine",
        branch_start_tokens: int | None = None,
    ) -> None:
        del decay_fraction, decay_shape, branch_start_tokens
        super().__init__(
            total_tokens=total_tokens, warmup_tokens=warmup_tokens, min_lr_ratio=min_lr_ratio
        )

    def lr_multiplier(self, tokens_seen: int) -> float:
        toks = max(0, int(tokens_seen))
        if self.warmup_tokens > 0 and toks < self.warmup_tokens:
            return float(toks + 1) / float(self.warmup_tokens)
        span = max(1, self.total_tokens - self.warmup_tokens)
        progress = min(1.0, float(toks - self.warmup_tokens) / float(span))
        decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * decay

    def phase(self, tokens_seen: int) -> str:
        if tokens_seen < self.warmup_tokens:
            return "warmup"
        if tokens_seen >= self.total_tokens:
            return "complete"
        return "cosine_decay"


class LinearSchedule(BaseSchedule):
    """Linear warmup followed by linear decay down to min_lr_ratio."""

    name = "linear"

    def __init__(
        self,
        total_tokens: int,
        warmup_tokens: int = 0,
        decay_fraction: float = 0.10,
        min_lr_ratio: float = 0.01,
        decay_shape: Literal["cosine", "linear_sqrt"] = "cosine",
        branch_start_tokens: int | None = None,
    ) -> None:
        del decay_fraction, decay_shape, branch_start_tokens
        super().__init__(
            total_tokens=total_tokens, warmup_tokens=warmup_tokens, min_lr_ratio=min_lr_ratio
        )

    def lr_multiplier(self, tokens_seen: int) -> float:
        toks = max(0, int(tokens_seen))
        if self.warmup_tokens > 0 and toks < self.warmup_tokens:
            return float(toks + 1) / float(self.warmup_tokens)
        span = max(1, self.total_tokens - self.warmup_tokens)
        progress = min(1.0, float(toks - self.warmup_tokens) / float(span))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * (1.0 - progress)

    def phase(self, tokens_seen: int) -> str:
        if tokens_seen < self.warmup_tokens:
            return "warmup"
        if tokens_seen >= self.total_tokens:
            return "complete"
        return "linear_decay"


class ConstantSchedule(BaseSchedule):
    """Linear warmup followed by constant LR (multiplier = 1.0)."""

    name = "constant"

    def __init__(
        self,
        total_tokens: int,
        warmup_tokens: int = 0,
        decay_fraction: float = 0.10,
        min_lr_ratio: float = 0.01,
        decay_shape: Literal["cosine", "linear_sqrt"] = "cosine",
        branch_start_tokens: int | None = None,
    ) -> None:
        del decay_fraction, decay_shape, branch_start_tokens
        super().__init__(
            total_tokens=total_tokens, warmup_tokens=warmup_tokens, min_lr_ratio=min_lr_ratio
        )

    def lr_multiplier(self, tokens_seen: int) -> float:
        toks = max(0, int(tokens_seen))
        if self.warmup_tokens > 0 and toks < self.warmup_tokens:
            return float(toks + 1) / float(self.warmup_tokens)
        return 1.0

    def phase(self, tokens_seen: int) -> str:
        if tokens_seen < self.warmup_tokens:
            return "warmup"
        if tokens_seen >= self.total_tokens:
            return "complete"
        return "stable"


class CurriculumSchedule:
    """Token-milestone source weight mixer and timeline projector for Visualization #3."""

    def __init__(self, stages: Sequence[Mapping[str, Any] | Any]) -> None:
        normalized: list[dict[str, Any]] = []
        for stage in stages:
            if hasattr(stage, "model_dump"):
                s = stage.model_dump()
            else:
                s = dict(stage)
            normalized.append(
                {
                    "until_tokens": int(s["until_tokens"]),
                    "weights": {str(k): float(v) for k, v in s["weights"].items()},
                }
            )
        normalized.sort(key=lambda item: item["until_tokens"])
        self.stages = normalized

    def weights_at(self, tokens_seen: int) -> dict[str, float]:
        if not self.stages:
            return {}
        for stage in self.stages:
            if tokens_seen < stage["until_tokens"]:
                return dict(stage["weights"])
        return dict(self.stages[-1]["weights"])

    def timeline(self) -> list[dict[str, Any]]:
        """Build boundary points for ECharts stacked area timeline."""
        if not self.stages:
            return []
        sources = sorted({src for st in self.stages for src in st["weights"]})
        points: list[dict[str, Any]] = []
        prev = 0
        for st in self.stages:
            end = st["until_tokens"]
            row_start = {"tokens": prev, **{s: st["weights"].get(s, 0.0) for s in sources}}
            row_end = {"tokens": end, **{s: st["weights"].get(s, 0.0) for s in sources}}
            points.append(row_start)
            points.append(row_end)
            prev = end
        return points


def build_schedule(config: FitConfig | Mapping[str, Any]) -> BaseSchedule:
    cfg = config if isinstance(config, FitConfig) else FitConfig.model_validate(dict(config))
    sc = cfg.optimizer.schedule
    return SCHEDULE_REGISTRY.create(
        sc.plugin,
        total_tokens=int(sc.total_tokens),
        warmup_tokens=int(sc.warmup_tokens),
        decay_fraction=float(sc.decay_fraction),
        min_lr_ratio=float(sc.min_lr_ratio),
    )


def register_builtin_schedules() -> None:
    """Register all built-in FIT LR schedules into SCHEDULE_REGISTRY (idempotent)."""
    entries = (
        (
            "wsd",
            WSDSchedule,
            ScheduleParams,
            "Warmup-Stable-Decay branchable learning rate schedule.",
        ),
        ("cosine", CosineSchedule, ScheduleParams, "Linear warmup + cosine annealing schedule."),
        ("linear", LinearSchedule, ScheduleParams, "Linear warmup + linear decay schedule."),
        (
            "constant",
            ConstantSchedule,
            ScheduleParams,
            "Linear warmup + constant plateau schedule.",
        ),
    )
    for name, factory, params, desc in entries:
        if name not in SCHEDULE_REGISTRY:
            SCHEDULE_REGISTRY.register(name, factory, params, desc, hardware=("cpu", "cuda"))


register_builtin_schedules()

__all__ = [
    "BaseSchedule",
    "ConstantSchedule",
    "CosineSchedule",
    "CurriculumSchedule",
    "LinearSchedule",
    "ScheduleParams",
    "WSDSchedule",
    "build_schedule",
    "register_builtin_schedules",
]
