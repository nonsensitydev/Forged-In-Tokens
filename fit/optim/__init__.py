"""FIT optimizer plugins, parameter-group routing, and branchable LR/curriculum schedules."""

from __future__ import annotations

from fit.optim.normuon import (
    AdamW8bitWrapper,
    Lion,
    Muon,
    NorMuon,
    apply_qk_clip,
    newton_schulz_orthogonalize,
    polar_express_orthogonalize,
    register_builtin_optimizers,
)
from fit.optim.router import HybridOptimizer, build_optimizer
from fit.optim.schedules import (
    ConstantSchedule,
    CosineSchedule,
    CurriculumSchedule,
    LinearSchedule,
    WSDSchedule,
    register_builtin_schedules,
)

__all__ = [
    "AdamW8bitWrapper",
    "ConstantSchedule",
    "CosineSchedule",
    "CurriculumSchedule",
    "HybridOptimizer",
    "LinearSchedule",
    "Lion",
    "Muon",
    "NorMuon",
    "WSDSchedule",
    "apply_qk_clip",
    "build_optimizer",
    "newton_schulz_orthogonalize",
    "polar_express_orthogonalize",
    "register_builtin_optimizers",
    "register_builtin_schedules",
]
