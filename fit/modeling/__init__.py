"""Modular FIT model architectures, precision/kernel dispatch, parameter math, and surgery."""

from __future__ import annotations

from fit.modeling.calculator import (
    analyze_config,
    count_parameters,
    estimate_flops_per_token,
    estimate_vram,
)

__all__ = [
    "analyze_config",
    "count_parameters",
    "estimate_flops_per_token",
    "estimate_vram",
]
