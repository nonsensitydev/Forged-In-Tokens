"""NorMuon, Muon, Lion, AdamW/AdamW-8bit optimizers, Polar Express/Newton-Schulz, and QK-Clip."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any, Literal

import torch
from pydantic import Field
from torch import nn
from torch.optim import Optimizer

from fit.core.registry import OPTIM_REGISTRY, StrictParams

# Optimal 5-iteration Polar Express polynomial coefficients (Amsel et al., 2025)
_POLAR_EXPRESS_COEFFS: tuple[tuple[float, float, float], ...] = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119529273),
)
_NEWTON_SCHULZ_COEFFS: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)


def _orthogonalize_with_coeffs(
    grad: torch.Tensor,
    coeffs_schedule: tuple[tuple[float, float, float], ...],
    *,
    safety_factor: float,
) -> tuple[torch.Tensor, float]:
    """Run polynomial matrix-sign iteration in float32 and return `(ortho_matrix, ortho_residual)`."""
    if grad.ndim != 2:
        raise ValueError(
            f"Matrix orthogonalization requires 2D tensor, got shape {tuple(grad.shape)}"
        )

    x = grad.float()
    transposed = False
    if x.shape[0] > x.shape[1]:
        x = x.T
        transposed = True

    norm = x.norm()
    if not torch.isfinite(norm) or norm.item() < 1e-12:
        out = torch.zeros_like(grad, dtype=torch.float32)
        return out, 0.0

    x = x / (norm * safety_factor + 1e-7)
    for a, b, c in coeffs_schedule:
        gram = x @ x.T
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x

    # Compute orthogonalization residual ||X X^T - I||_F / sqrt(min(m, n))
    eye = torch.eye(x.shape[0], device=x.device, dtype=torch.float32)
    residual = float(((x @ x.T - eye).norm() / math.sqrt(max(x.shape[0], 1))).item())

    if transposed:
        x = x.T
    return x, residual


def polar_express_orthogonalize(grad: torch.Tensor, steps: int = 5) -> tuple[torch.Tensor, float]:
    """Orthogonalize 2D gradient via Polar Express polynomial iteration."""
    n_steps = max(1, int(steps))
    if n_steps <= len(_POLAR_EXPRESS_COEFFS):
        schedule = _POLAR_EXPRESS_COEFFS[:n_steps]
    else:
        schedule = _POLAR_EXPRESS_COEFFS + (_POLAR_EXPRESS_COEFFS[-1],) * (
            n_steps - len(_POLAR_EXPRESS_COEFFS)
        )
    return _orthogonalize_with_coeffs(grad, schedule, safety_factor=1.02)


def newton_schulz_orthogonalize(grad: torch.Tensor, steps: int = 5) -> tuple[torch.Tensor, float]:
    """Orthogonalize 2D gradient via Muon 5-step Newton-Schulz quintic iteration."""
    n_steps = max(1, int(steps))
    schedule = (_NEWTON_SCHULZ_COEFFS,) * n_steps
    return _orthogonalize_with_coeffs(grad, schedule, safety_factor=1.0)


# ---------------------------------------------------------------------------
# Optimizer Parameter Schemas
# ---------------------------------------------------------------------------


class NorMuonParams(StrictParams):
    lr: float = Field(default=0.02, gt=0.0)
    momentum: float = Field(default=0.95, ge=0.0, lt=1.0)
    beta2: float = Field(default=0.95, ge=0.0, lt=1.0)
    ortho_method: Literal["polar_express", "newton_schulz"] = "polar_express"
    ortho_steps: int = Field(default=5, ge=1, le=20)
    cautious_wd: bool = True
    weight_decay: float = Field(default=0.01, ge=0.0)
    nesterov: bool = True
    neuron_adaptive: bool = True
    eps: float = Field(default=1e-8, gt=0.0)


class MuonParams(NorMuonParams):
    neuron_adaptive: bool = False


class AdamWParams(StrictParams):
    lr: float = Field(default=3e-4, gt=0.0)
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = Field(default=0.0, ge=0.0)
    eps: float = Field(default=1e-8, gt=0.0)


class LionParams(StrictParams):
    lr: float = Field(default=1e-4, gt=0.0)
    betas: tuple[float, float] = (0.9, 0.99)
    weight_decay: float = Field(default=0.01, ge=0.0)
    cautious_wd: bool = True


# ---------------------------------------------------------------------------
# Optimizer Implementations
# ---------------------------------------------------------------------------


class NorMuon(Optimizer):
    """NorMuon / Muon optimizer with Polar Express / Newton-Schulz and Cautious Weight Decay."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
        *,
        lr: float = 0.02,
        momentum: float = 0.95,
        beta2: float = 0.95,
        ortho_method: Literal["polar_express", "newton_schulz"] = "polar_express",
        ortho_steps: int = 5,
        cautious_wd: bool = True,
        weight_decay: float = 0.01,
        nesterov: bool = True,
        neuron_adaptive: bool = True,
        eps: float = 1e-8,
    ) -> None:
        defaults = {
            "lr": float(lr),
            "momentum": float(momentum),
            "beta2": float(beta2),
            "ortho_method": str(ortho_method),
            "ortho_steps": int(ortho_steps),
            "cautious_wd": bool(cautious_wd),
            "weight_decay": float(weight_decay),
            "nesterov": bool(nesterov),
            "neuron_adaptive": bool(neuron_adaptive),
            "eps": float(eps),
        }
        super().__init__(params, defaults)
        self.last_ortho_residual: float = 0.0
        self.last_cautious_wd_pct: float = 100.0

    @torch.no_grad()
    def step(self, closure: Any | None = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        residuals: list[float] = []
        wd_active_elems = 0
        wd_total_elems = 0

        for group in self.param_groups:
            lr = float(group["lr"])
            momentum = float(group["momentum"])
            beta2 = float(group["beta2"])
            ortho_method = str(group["ortho_method"])
            ortho_steps = int(group["ortho_steps"])
            cautious_wd = bool(group["cautious_wd"])
            weight_decay = float(group["weight_decay"])
            nesterov = bool(group["nesterov"])
            neuron_adaptive = bool(group["neuron_adaptive"])
            eps = float(group["eps"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.detach()
                if grad.ndim != 2:
                    raise ValueError(
                        f"NorMuon expects 2D weight matrices, got shape {tuple(grad.shape)}"
                    )

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad, dtype=torch.float32)
                    if neuron_adaptive:
                        state["neuron_var"] = torch.ones(
                            (grad.shape[0], 1), device=grad.device, dtype=torch.float32
                        )
                    state["step"] = 0

                state["step"] += 1
                buf = state["momentum_buffer"]
                g_f32 = grad.float()
                buf.mul_(momentum).add_(g_f32)
                update_in = g_f32.add(buf, alpha=momentum) if nesterov else buf

                if ortho_method == "polar_express":
                    ortho, res = polar_express_orthogonalize(update_in, steps=ortho_steps)
                elif ortho_method == "newton_schulz":
                    ortho, res = newton_schulz_orthogonalize(update_in, steps=ortho_steps)
                else:
                    raise ValueError(f"Unknown ortho_method {ortho_method!r}")
                residuals.append(res)

                if neuron_adaptive:
                    row_ms = ortho.pow(2).mean(dim=-1, keepdim=True)
                    n_var = state["neuron_var"]
                    n_var.mul_(beta2).add_(row_ms, alpha=1.0 - beta2)
                    # Bias-corrected relative per-neuron scaling preserves spectral magnitude
                    v_hat = n_var / (1.0 - beta2 ** state["step"])
                    rel_var = v_hat / v_hat.mean().clamp_min(eps)
                    ortho = ortho * torch.rsqrt(rel_var + eps)

                aspect_scale = math.sqrt(max(1.0, ortho.shape[0] / max(ortho.shape[1], 1)))
                scaled_update = ortho * aspect_scale

                p_f32 = p.data.float()
                if weight_decay > 0.0:
                    if cautious_wd:
                        mask = (scaled_update * p_f32) > 0.0
                        wd_active_elems += int(mask.sum().item())
                        wd_total_elems += mask.numel()
                        p_f32.add_(p_f32 * mask.to(torch.float32), alpha=-lr * weight_decay)
                    else:
                        wd_active_elems += p_f32.numel()
                        wd_total_elems += p_f32.numel()
                        p_f32.mul_(1.0 - lr * weight_decay)

                p_f32.add_(scaled_update, alpha=-lr)
                p.data.copy_(p_f32.to(dtype=p.dtype))

        self.last_ortho_residual = float(sum(residuals) / len(residuals)) if residuals else 0.0
        self.last_cautious_wd_pct = (
            100.0 * wd_active_elems / wd_total_elems if wd_total_elems > 0 else 100.0
        )
        return loss


class Muon(NorMuon):
    """Standard Muon optimizer (orthogonalized momentum without per-neuron variance scaling)."""

    def __init__(self, params: Any, **kwargs: Any) -> None:
        kwargs["neuron_adaptive"] = False
        super().__init__(params, **kwargs)


class Lion(Optimizer):
    """Sign-momentum Lion optimizer with optional Cautious Weight Decay."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
        *,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.01,
        cautious_wd: bool = True,
    ) -> None:
        defaults = {
            "lr": float(lr),
            "betas": (float(betas[0]), float(betas[1])),
            "weight_decay": float(weight_decay),
            "cautious_wd": bool(cautious_wd),
        }
        super().__init__(params, defaults)
        self.last_cautious_wd_pct: float = 100.0

    @torch.no_grad()
    def step(self, closure: Any | None = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        wd_active = 0
        wd_total = 0

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            wd = float(group["weight_decay"])
            cautious_wd = bool(group["cautious_wd"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad_f32 = p.grad.detach().float()
                state = self.state[p]
                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(grad_f32)
                exp_avg = state["exp_avg"]

                update = (beta1 * exp_avg + (1.0 - beta1) * grad_f32).sign()
                exp_avg.mul_(beta2).add_(grad_f32, alpha=1.0 - beta2)

                p_f32 = p.data.float()
                if wd > 0.0:
                    if cautious_wd:
                        mask = (update * p_f32) > 0.0
                        wd_active += int(mask.sum().item())
                        wd_total += mask.numel()
                        p_f32.add_(p_f32 * mask.to(torch.float32), alpha=-lr * wd)
                    else:
                        wd_active += p_f32.numel()
                        wd_total += p_f32.numel()
                        p_f32.mul_(1.0 - lr * wd)
                p_f32.add_(update, alpha=-lr)
                p.data.copy_(p_f32.to(dtype=p.dtype))

        self.last_cautious_wd_pct = 100.0 * wd_active / wd_total if wd_total > 0 else 100.0
        return loss


class AdamW8bitWrapper:
    """Factory returning bitsandbytes AdamW8bit when available on CUDA, else explicit PyTorch AdamW."""

    def __new__(
        cls,
        params: Any,
        *,
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.0,
        eps: float = 1e-8,
    ) -> Optimizer:
        param_list = list(params)
        has_cuda = any(
            (p["params"][0] if isinstance(p, dict) else p).is_cuda
            for p in param_list
            if (p["params"] if isinstance(p, dict) else p) is not None
        )
        fallback_reason: str | None = None
        if has_cuda:
            try:
                import bitsandbytes as bnb  # type: ignore[import-not-found]

                opt = bnb.optim.AdamW8bit(
                    param_list, lr=lr, betas=betas, weight_decay=weight_decay, eps=eps
                )
                opt.fallback_active = False  # type: ignore[attr-defined]
                opt.fallback_reason = None  # type: ignore[attr-defined]
                return opt
            except Exception as exc:  # noqa: BLE001
                fallback_reason = f"bitsandbytes unavailable ({type(exc).__name__}: {exc})"
        else:
            fallback_reason = "CPU parameters do not use CUDA 8-bit paged AdamW"

        opt = torch.optim.AdamW(param_list, lr=lr, betas=betas, weight_decay=weight_decay, eps=eps)
        opt.fallback_active = True  # type: ignore[attr-defined]
        opt.fallback_reason = fallback_reason  # type: ignore[attr-defined]
        return opt


def _build_torch_adamw(
    params: Any,
    *,
    lr: float = 3e-4,
    betas: tuple[float, float] = (0.9, 0.95),
    weight_decay: float = 0.0,
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    opt = torch.optim.AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay, eps=eps)
    opt.fallback_active = False  # type: ignore[attr-defined]
    opt.fallback_reason = None  # type: ignore[attr-defined]
    return opt


@torch.no_grad()
def apply_qk_clip(
    model: nn.Module,
    max_logits_per_layer: list[torch.Tensor],
    *,
    tau: float = 100.0,
    alpha: float = 0.5,
) -> dict[str, Any]:
    """Rescale W_q by gamma^alpha and W_k by gamma^(1-alpha) whenever head max logit > tau."""
    if not max_logits_per_layer:
        return {"clip_count": 0, "max_logit_before": 0.0, "events": []}

    layers = getattr(model, "layers", None)
    if layers is None:
        return {"clip_count": 0, "max_logit_before": 0.0, "events": []}

    clip_count = 0
    max_before = 0.0
    events: list[dict[str, Any]] = []

    for layer_idx, (block, max_vec) in enumerate(zip(layers, max_logits_per_layer, strict=False)):
        attn = getattr(block, "attn", None)
        if attn is None or max_vec is None:
            continue
        vec = max_vec.detach().float().cpu()
        if vec.numel() == 0:
            continue
        layer_peak = float(vec.max().item())
        max_before = max(max_before, layer_peak)

        n_heads = int(attn.n_heads)
        n_kv_heads = int(attn.n_kv_heads)
        head_dim = int(attn.head_dim)
        n_rep = n_heads // n_kv_heads

        kv_gammas = [1.0] * n_kv_heads
        q_gammas = [1.0] * n_heads

        for h in range(n_heads):
            ml = float(vec[h].item())
            if ml > tau:
                gamma = float(tau / ml)
                q_gammas[h] = gamma
                kv_idx = h // n_rep
                kv_gammas[kv_idx] = min(kv_gammas[kv_idx], gamma)
                clip_count += 1
                events.append(
                    {
                        "layer": layer_idx,
                        "head": h,
                        "max_logit_before": ml,
                        "gamma": gamma,
                    }
                )

        if any(g < 1.0 for g in q_gammas):
            q_w = attn.q_proj.weight.data
            k_w = attn.k_proj.weight.data
            for h, gamma in enumerate(q_gammas):
                if gamma < 1.0:
                    s = h * head_dim
                    e = s + head_dim
                    q_w[s:e].mul_(gamma ** float(alpha))
            for kv_idx, gamma in enumerate(kv_gammas):
                if gamma < 1.0:
                    s = kv_idx * head_dim
                    e = s + head_dim
                    k_w[s:e].mul_(gamma ** (1.0 - float(alpha)))

    return {
        "clip_count": clip_count,
        "max_logit_before": max_before,
        "events": events,
    }


def register_builtin_optimizers() -> None:
    """Register all built-in FIT optimizer plugins into OPTIM_REGISTRY (idempotent)."""
    entries = (
        (
            "normuon",
            NorMuon,
            NorMuonParams,
            "NorMuon matrix optimizer with Polar Express/Newton-Schulz, per-neuron adaptive variance, and Cautious WD.",
        ),
        (
            "muon",
            Muon,
            MuonParams,
            "Muon matrix optimizer with Polar Express/Newton-Schulz orthogonalization and Cautious WD.",
        ),
        (
            "adamw",
            _build_torch_adamw,
            AdamWParams,
            "PyTorch decoupled AdamW optimizer.",
        ),
        (
            "adamw_8bit",
            AdamW8bitWrapper,
            AdamWParams,
            "bitsandbytes 8-bit AdamW with explicit PyTorch AdamW fallback when unavailable.",
        ),
        (
            "lion",
            Lion,
            LionParams,
            "Sign-momentum Lion optimizer with optional Cautious Weight Decay.",
        ),
    )
    for name, factory, params, desc in entries:
        if name not in OPTIM_REGISTRY:
            OPTIM_REGISTRY.register(name, factory, params, desc, hardware=("cpu", "cuda"))


register_builtin_optimizers()

__all__ = [
    "AdamW8bitWrapper",
    "AdamWParams",
    "Lion",
    "LionParams",
    "Muon",
    "MuonParams",
    "NorMuon",
    "NorMuonParams",
    "apply_qk_clip",
    "newton_schulz_orthogonalize",
    "polar_express_orthogonalize",
    "register_builtin_optimizers",
]
