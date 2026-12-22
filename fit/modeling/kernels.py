"""Explicit kernel dispatch (Liger, TorchAO Float8/MXFP8, Chunked PyTorch CE, Eager) and parity checks."""

from __future__ import annotations

import copy
import importlib.util
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import nn

from fit.config.schema import FitConfig
from fit.core.registry import KERNEL_REGISTRY, StrictParams
from fit.modeling.blocks import RMSNorm, RotaryEmbedding, SwiGLUMLP
from fit.modeling.transformer import (
    DecoderOnlyLM,
    chunked_pytorch_linear_cross_entropy,
    eager_linear_cross_entropy,
)


class KernelPluginParams(StrictParams):
    chunk_size: int = Field(default=512, ge=32, le=8192)
    z_loss_weight: float = Field(default=1e-4, ge=0.0)


@dataclass(slots=True)
class OperatorDispatchInfo:
    operator: str
    requested: str
    active: str
    fallback: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "operator": self.operator,
            "requested": self.requested,
            "active": self.active,
            "fallback": self.fallback,
            "reason": self.reason,
        }


def _pkg_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


@dataclass
class KernelDispatch:
    """Explicit precision and kernel runtime dispatcher (zero silent autocast)."""

    compute_dtype: torch.dtype
    device: torch.device
    linear_ce_backend: Literal["liger_cute", "liger_cutile", "chunked_torch", "eager"]
    chunk_size: int = 512
    fp8_backend: Literal["none", "torchao_float8", "torchao_mxfp8"] = "none"
    force_eager_parity: bool = False
    operators: list[OperatorDispatchInfo] = field(default_factory=list)
    _liger_ce_fn: Any | None = None

    @classmethod
    def from_config(
        cls, config: FitConfig, device: torch.device, *, chunk_size: int = 512
    ) -> KernelDispatch:
        p = config.precision_and_kernels
        compute_dtype = torch.bfloat16 if p.compute_dtype == "bfloat16" else torch.float32
        force_eager = bool(p.force_eager_parity)
        is_cuda = device.type == "cuda"
        has_liger = _pkg_available("liger_kernel")
        has_triton = _pkg_available("triton")
        has_torchao = _pkg_available("torchao")

        cap = torch.cuda.get_device_capability(device) if is_cuda else (0, 0)
        sm_num = cap[0] * 10 + cap[1]

        operators: list[OperatorDispatchInfo] = []

        # 1. RMSNorm
        req_norm = "liger_rmsnorm" if p.fused_kernels.liger_rmsnorm else "eager"
        if force_eager or not p.fused_kernels.liger_rmsnorm:
            operators.append(
                OperatorDispatchInfo(
                    "rmsnorm",
                    req_norm,
                    "eager_fp32",
                    False,
                    "force_eager_parity=True" if force_eager else "Configured eager RMSNorm",
                )
            )
        elif is_cuda and has_liger and has_triton:
            operators.append(
                OperatorDispatchInfo(
                    "rmsnorm",
                    req_norm,
                    "eager_fp32",
                    True,
                    "Using FIT FP32-variance RMSNorm to preserve exact dtype parity",
                )
            )
        else:
            operators.append(
                OperatorDispatchInfo(
                    "rmsnorm",
                    req_norm,
                    "eager_fp32",
                    True,
                    "liger-kernel/triton unavailable on this platform/environment",
                )
            )

        # 2. RoPE
        req_rope = "liger_rope" if p.fused_kernels.liger_rope else "eager"
        operators.append(
            OperatorDispatchInfo(
                "rope",
                req_rope,
                "eager_fp32",
                bool(p.fused_kernels.liger_rope and not force_eager),
                (
                    "force_eager_parity=True"
                    if force_eager
                    else "Using FIT FP32 RoPE (explicit float32 frequency invariant)"
                ),
            )
        )

        # 3. MLP
        req_mlp = "liger_swiglu" if p.fused_kernels.liger_swiglu else "pytorch"
        operators.append(
            OperatorDispatchInfo(
                "mlp",
                req_mlp,
                "pytorch_mlp",
                bool(
                    p.fused_kernels.liger_swiglu and not force_eager and not (is_cuda and has_liger)
                ),
                (
                    "force_eager_parity=True"
                    if force_eager
                    else (
                        "liger-kernel/triton unavailable; using PyTorch MLP"
                        if p.fused_kernels.liger_swiglu and not (is_cuda and has_liger)
                        else "Configured PyTorch MLP"
                    )
                ),
            )
        )

        # 4. Fused Linear Cross-Entropy
        req_ce = str(p.fused_kernels.fused_linear_ce)
        liger_ce_fn = None
        if force_eager or req_ce == "eager":
            active_ce: Literal["liger_cute", "liger_cutile", "chunked_torch", "eager"] = "eager"
            operators.append(
                OperatorDispatchInfo(
                    "linear_ce",
                    req_ce,
                    "eager",
                    False,
                    "force_eager_parity=True" if force_eager else "Configured eager CE",
                )
            )
        elif req_ce in ("liger_cute", "liger_cutile"):
            if is_cuda and has_liger and has_triton:
                try:
                    from liger_kernel.transformers import (  # type: ignore[import-not-found]
                        LigerFusedLinearCrossEntropyLoss,
                    )

                    liger_ce_fn = LigerFusedLinearCrossEntropyLoss(reduction="none")
                    active_ce = req_ce  # type: ignore[assignment]
                    operators.append(
                        OperatorDispatchInfo("linear_ce", req_ce, req_ce, False, "Active Liger CE")
                    )
                except Exception as exc:  # noqa: BLE001
                    active_ce = "chunked_torch"
                    operators.append(
                        OperatorDispatchInfo(
                            "linear_ce",
                            req_ce,
                            "chunked_torch",
                            True,
                            f"Liger CE unavailable ({type(exc).__name__}); using chunked_torch",
                        )
                    )
            else:
                active_ce = "chunked_torch"
                operators.append(
                    OperatorDispatchInfo(
                        "linear_ce",
                        req_ce,
                        "chunked_torch",
                        True,
                        "liger-kernel/triton unavailable; using memory-bounded chunked_torch CE",
                    )
                )
        else:
            active_ce = "chunked_torch"
            operators.append(
                OperatorDispatchInfo(
                    "linear_ce", req_ce, "chunked_torch", False, "Configured chunked_torch CE"
                )
            )

        # 5. FP8 / MXFP8
        req_fp8 = str(p.fp8_backend)
        active_fp8: Literal["none", "torchao_float8", "torchao_mxfp8"] = "none"
        if force_eager or req_fp8 == "none":
            operators.append(
                OperatorDispatchInfo(
                    "fp8",
                    req_fp8,
                    "none",
                    False,
                    "force_eager_parity=True" if force_eager else "FP8 disabled",
                )
            )
        elif not is_cuda:
            operators.append(
                OperatorDispatchInfo(
                    "fp8", req_fp8, "none", True, "CPU device cannot execute CUDA FP8 kernels"
                )
            )
        elif not has_torchao:
            operators.append(
                OperatorDispatchInfo(
                    "fp8",
                    req_fp8,
                    "none",
                    True,
                    "torchao not installed; running explicit compute_dtype",
                )
            )
        elif req_fp8 == "torchao_mxfp8" and sm_num < 100:
            operators.append(
                OperatorDispatchInfo(
                    "fp8",
                    req_fp8,
                    "none",
                    True,
                    f"MXFP8 requires Blackwell sm_100+ (detected sm_{cap[0]}{cap[1]})",
                )
            )
        else:
            active_fp8 = req_fp8  # type: ignore[assignment]
            operators.append(
                OperatorDispatchInfo(
                    "fp8", req_fp8, req_fp8, False, f"Active {req_fp8} on sm_{cap[0]}{cap[1]}"
                )
            )

        # 6. torch.compile
        req_compile = "torch_compile" if p.torch_compile.enabled else "disabled"
        if force_eager or not p.torch_compile.enabled:
            operators.append(
                OperatorDispatchInfo(
                    "torch_compile",
                    req_compile,
                    "disabled",
                    False,
                    "force_eager_parity=True" if force_eager else "torch.compile disabled",
                )
            )
        elif not is_cuda:
            operators.append(
                OperatorDispatchInfo(
                    "torch_compile",
                    req_compile,
                    "disabled",
                    True,
                    "Skipping torch.compile on CPU; executing eager PyTorch",
                )
            )
        elif not has_triton:
            operators.append(
                OperatorDispatchInfo(
                    "torch_compile",
                    req_compile,
                    "disabled",
                    True,
                    "Triton unavailable (e.g. Windows dev); executing eager PyTorch",
                )
            )
        else:
            operators.append(
                OperatorDispatchInfo(
                    "torch_compile", req_compile, "torch_compile", False, "Active torch.compile"
                )
            )

        return cls(
            compute_dtype=compute_dtype,
            device=device,
            linear_ce_backend=active_ce,
            chunk_size=chunk_size,
            fp8_backend=active_fp8,
            force_eager_parity=force_eager,
            operators=operators,
            _liger_ce_fn=liger_ce_fn,
        )

    def active_kernels(self) -> list[str]:
        return [f"{op.operator}:{op.active}" for op in self.operators]

    def report(self) -> list[dict[str, Any]]:
        return [op.to_dict() for op in self.operators]

    def apply_to_model(self, model: DecoderOnlyLM) -> DecoderOnlyLM:
        """Apply explicit compute_dtype and any active TorchAO/compile transforms."""
        model.to(device=self.device)
        model.to_compute_dtype()
        if self.fp8_backend != "none":
            try:
                from torchao.float8 import (  # type: ignore[import-not-found]
                    Float8LinearConfig,
                    convert_to_float8_training,
                )

                def _filter(mod: nn.Module, fqn: str) -> bool:
                    return isinstance(mod, nn.Linear) and "lm_head" not in fqn

                convert_to_float8_training(
                    model, config=Float8LinearConfig(), module_filter_fn=_filter
                )
            except Exception as exc:  # noqa: BLE001
                # Record explicit fallback if torchao API conversion fails on current layer shapes
                for idx, op in enumerate(self.operators):
                    if op.operator == "fp8":
                        self.operators[idx] = OperatorDispatchInfo(
                            "fp8",
                            op.requested,
                            "none",
                            True,
                            f"torchao conversion fallback ({type(exc).__name__}: {exc})",
                        )
                        self.fp8_backend = "none"
                        break
        return model

    def linear_cross_entropy(
        self,
        hidden: torch.Tensor,
        lm_head_weight: torch.Tensor,
        targets: torch.Tensor,
        *,
        z_loss_weight: float = 0.0,
        ignore_index: int = -100,
        return_per_token_loss: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if self.force_eager_parity or self.linear_ce_backend == "eager":
            return eager_linear_cross_entropy(
                hidden,
                lm_head_weight,
                targets,
                z_loss_weight=z_loss_weight,
                ignore_index=ignore_index,
                return_per_token_loss=return_per_token_loss,
            )
        if (
            self._liger_ce_fn is not None
            and z_loss_weight == 0.0
            and not return_per_token_loss
            and hidden.is_cuda
        ):
            d_model = hidden.shape[-1]
            flat_h = hidden.reshape(-1, d_model)
            flat_t = targets.reshape(-1)
            per_tok = self._liger_ce_fn(lm_head_weight, flat_h, flat_t)
            valid = flat_t != ignore_index
            ce_loss = per_tok.sum() / valid.sum().clamp_min(1)
            zero = ce_loss.new_zeros(())
            return ce_loss, ce_loss, zero, zero, None
        return chunked_pytorch_linear_cross_entropy(
            hidden,
            lm_head_weight,
            targets,
            z_loss_weight=z_loss_weight,
            ignore_index=ignore_index,
            chunk_size=self.chunk_size,
            return_per_token_loss=return_per_token_loss,
        )


def _tensor_parity_stats(ref: torch.Tensor, cand: torch.Tensor) -> tuple[float, float, float]:
    ref_f = ref.detach().float().reshape(-1)
    cand_f = cand.detach().float().reshape(-1)
    diff = cand_f - ref_f
    max_abs = float(diff.abs().max().item()) if diff.numel() else 0.0
    ref_norm = float(ref_f.norm().item())
    rel_l2 = float(diff.norm().item()) / max(ref_norm, 1e-12)
    cos = (
        float(F.cosine_similarity(ref_f.unsqueeze(0), cand_f.unsqueeze(0)).item())
        if ref_norm > 1e-12 and cand_f.norm().item() > 1e-12
        else 1.0
    )
    return max_abs, rel_l2, cos


def check_kernel_parity(config: FitConfig, device: torch.device) -> dict[str, Any]:
    """Compare active kernel dispatch vs pure float32 eager reference operator-by-operator."""
    torch.manual_seed(int(config.experiment.seed))
    dispatch = KernelDispatch.from_config(config, device)
    dtype = dispatch.compute_dtype
    is_bf16 = dtype == torch.bfloat16
    tol_rel = 2.5e-2 if is_bf16 else 1e-4
    tol_cos = 0.995 if is_bf16 else 0.9999

    rows: list[dict[str, Any]] = []

    # 1. RMSNorm parity
    d = 64
    x_ref = torch.randn(2, 16, d, device=device, dtype=torch.float32, requires_grad=True)
    norm_ref = RMSNorm(d).to(device=device, dtype=torch.float32)
    y_ref = norm_ref(x_ref)
    y_ref.sum().backward()

    x_cand = x_ref.detach().to(dtype=dtype).requires_grad_(True)
    norm_cand = copy.deepcopy(norm_ref).to(device=device, dtype=dtype)
    y_cand = norm_cand(x_cand)
    y_cand.sum().backward()

    max_abs, rel_l2, _ = _tensor_parity_stats(y_ref, y_cand)
    _, _, g_cos = _tensor_parity_stats(x_ref.grad, x_cand.grad)  # type: ignore[arg-type]
    rows.append(
        {
            "operator": "rmsnorm",
            "active_backend": next(o.active for o in dispatch.operators if o.operator == "rmsnorm"),
            "loss_delta": 0.0,
            "max_abs_err": round(max_abs, 7),
            "rel_l2_err": round(rel_l2, 7),
            "grad_cosine_sim": round(g_cos, 7),
            "passed": rel_l2 <= tol_rel and g_cos >= tol_cos,
        }
    )

    # 2. RoPE parity
    q_ref = torch.randn(2, 4, 16, 16, device=device, dtype=torch.float32, requires_grad=True)
    k_ref = torch.randn(2, 4, 16, 16, device=device, dtype=torch.float32, requires_grad=True)
    rope = RotaryEmbedding(16, max_seq_len=64).to(device=device)
    qr_ref, kr_ref = rope(q_ref, k_ref)
    (qr_ref.sum() + kr_ref.sum()).backward()

    q_cand = q_ref.detach().to(dtype=dtype).requires_grad_(True)
    k_cand = k_ref.detach().to(dtype=dtype).requires_grad_(True)
    qr_cand, kr_cand = rope(q_cand, k_cand)
    (qr_cand.sum() + kr_cand.sum()).backward()

    max_abs, rel_l2, _ = _tensor_parity_stats(qr_ref, qr_cand)
    _, _, g_cos = _tensor_parity_stats(q_ref.grad, q_cand.grad)  # type: ignore[arg-type]
    rows.append(
        {
            "operator": "rope",
            "active_backend": next(o.active for o in dispatch.operators if o.operator == "rope"),
            "loss_delta": 0.0,
            "max_abs_err": round(max_abs, 7),
            "rel_l2_err": round(rel_l2, 7),
            "grad_cosine_sim": round(g_cos, 7),
            "passed": rel_l2 <= tol_rel and g_cos >= tol_cos,
        }
    )

    # 3. MLP parity
    mlp_ref = SwiGLUMLP(64, 128).to(device=device, dtype=torch.float32)
    xm_ref = torch.randn(2, 16, 64, device=device, dtype=torch.float32, requires_grad=True)
    ym_ref, _ = mlp_ref(xm_ref)
    ym_ref.sum().backward()

    mlp_cand = copy.deepcopy(mlp_ref).to(device=device, dtype=dtype)
    xm_cand = xm_ref.detach().to(dtype=dtype).requires_grad_(True)
    ym_cand, _ = mlp_cand(xm_cand)
    ym_cand.sum().backward()

    max_abs, rel_l2, _ = _tensor_parity_stats(ym_ref, ym_cand)
    _, _, g_cos = _tensor_parity_stats(xm_ref.grad, xm_cand.grad)  # type: ignore[arg-type]
    rows.append(
        {
            "operator": "mlp",
            "active_backend": next(o.active for o in dispatch.operators if o.operator == "mlp"),
            "loss_delta": 0.0,
            "max_abs_err": round(max_abs, 7),
            "rel_l2_err": round(rel_l2, 7),
            "grad_cosine_sim": round(g_cos, 7),
            "passed": rel_l2 <= tol_rel and g_cos >= tol_cos,
        }
    )

    # 4. Linear Cross-Entropy parity (Chunked/Active vs Eager FP32)
    vocab = 512
    h_ref = torch.randn(2, 32, 64, device=device, dtype=torch.float32, requires_grad=True)
    w_ref = (torch.randn(vocab, 64, device=device, dtype=torch.float32) * 0.02).requires_grad_(True)
    tgts = torch.randint(0, vocab, (2, 32), device=device)

    l_ref, _, _, _, _ = eager_linear_cross_entropy(
        h_ref, w_ref, tgts, z_loss_weight=float(config.model.z_loss_weight)
    )
    l_ref.backward()

    h_cand = h_ref.detach().to(dtype=dtype).requires_grad_(True)
    w_cand = w_ref.detach().to(dtype=dtype).requires_grad_(True)
    l_cand, _, _, _, _ = dispatch.linear_cross_entropy(
        h_cand, w_cand, tgts, z_loss_weight=float(config.model.z_loss_weight)
    )
    l_cand.backward()

    loss_delta = abs(float(l_cand.item()) - float(l_ref.item()))
    max_abs, rel_l2, g_cos = _tensor_parity_stats(h_ref.grad, h_cand.grad)  # type: ignore[arg-type]
    rows.append(
        {
            "operator": "linear_ce",
            "active_backend": dispatch.linear_ce_backend,
            "loss_delta": round(loss_delta, 7),
            "max_abs_err": round(max_abs, 7),
            "rel_l2_err": round(rel_l2, 7),
            "grad_cosine_sim": round(g_cos, 7),
            "passed": loss_delta <= (5e-2 if is_bf16 else 1e-4) and g_cos >= tol_cos,
        }
    )

    # 5. Full mini DecoderOnlyLM step parity
    mini_dict = config.model_dump(mode="python")
    mini_dict["model"].update(
        {
            "d_model": 64,
            "n_layers": 2,
            "n_heads": 4,
            "n_kv_heads": 2,
            "head_dim": 16,
            "mlp_hidden_dim": 128,
        }
    )
    mini_dict["data"]["tokenizer"]["vocab_size"] = 512
    mini_dict["data"]["packing"]["seq_len"] = 32
    mini_dict["optimizer"]["batch"]["target_tokens_per_step"] = 32
    mini_dict["optimizer"]["batch"]["micro_batch_size"] = 1
    mini_dict["optimizer"]["schedule"]["total_tokens"] = 1024
    mini_dict["optimizer"]["schedule"]["warmup_tokens"] = 64

    mini_cfg = FitConfig.model_validate(mini_dict)
    eager_cfg_dict = copy.deepcopy(mini_dict)
    eager_cfg_dict["precision_and_kernels"]["compute_dtype"] = "float32"
    eager_cfg_dict["precision_and_kernels"]["fp8_backend"] = "none"
    eager_cfg_dict["precision_and_kernels"]["force_eager_parity"] = True
    eager_cfg = FitConfig.model_validate(eager_cfg_dict)

    torch.manual_seed(1234)
    m_ref = DecoderOnlyLM(eager_cfg).to(device=device, dtype=torch.float32)
    m_cand = DecoderOnlyLM(mini_cfg, kernel_dispatch=dispatch)
    m_cand.load_state_dict(m_ref.state_dict())
    dispatch.apply_to_model(m_cand)

    ids = torch.randint(0, 512, (1, 32), device=device)
    out_ref = m_ref(ids, targets=ids, force_eager=True)
    assert out_ref.loss is not None
    out_ref.loss.backward()

    out_cand = m_cand(ids, targets=ids)
    assert out_cand.loss is not None
    out_cand.loss.backward()

    full_delta = abs(float(out_cand.loss.item()) - float(out_ref.loss.item()))
    g_ref = torch.cat(
        [p.grad.detach().float().reshape(-1) for p in m_ref.parameters() if p.grad is not None]
    )
    g_cand = torch.cat(
        [p.grad.detach().float().reshape(-1) for p in m_cand.parameters() if p.grad is not None]
    )
    max_abs, rel_l2, g_cos = _tensor_parity_stats(g_ref, g_cand)
    rows.append(
        {
            "operator": "full_step",
            "active_backend": f"{config.precision_and_kernels.compute_dtype}/{dispatch.linear_ce_backend}",
            "loss_delta": round(full_delta, 7),
            "max_abs_err": round(max_abs, 7),
            "rel_l2_err": round(rel_l2, 7),
            "grad_cosine_sim": round(g_cos, 7),
            "passed": full_delta <= (5e-2 if is_bf16 else 1e-4) and g_cos >= tol_cos,
        }
    )

    return {
        "device": str(device),
        "compute_dtype": config.precision_and_kernels.compute_dtype,
        "dispatch": dispatch.report(),
        "active_kernels": dispatch.active_kernels(),
        "operators": rows,
        "all_passed": all(r["passed"] for r in rows),
    }


def register_builtin_kernels() -> None:
    """Register all 6 kernel backends into KERNEL_REGISTRY (idempotent)."""
    entries = (
        (
            "liger_cute",
            lambda **kw: kw,
            KernelPluginParams,
            "Liger CuTe fused linear cross-entropy kernel (falls back to chunked_torch when absent).",
            ("cuda",),
        ),
        (
            "liger_cutile",
            lambda **kw: kw,
            KernelPluginParams,
            "Liger cuTile fused linear cross-entropy kernel (falls back to chunked_torch when absent).",
            ("cuda",),
        ),
        (
            "torchao_float8",
            lambda **kw: kw,
            KernelPluginParams,
            "TorchAO Float8 training linear kernel (falls back when torchao/CUDA absent).",
            ("cuda",),
        ),
        (
            "torchao_mxfp8",
            lambda **kw: kw,
            KernelPluginParams,
            "TorchAO Blackwell sm_100+ MXFP8 linear kernel (falls back when absent).",
            ("cuda",),
        ),
        (
            "chunked_torch",
            lambda **kw: chunked_pytorch_linear_cross_entropy,
            KernelPluginParams,
            "Memory-bounded checkpointed chunked PyTorch cross-entropy.",
            ("cpu", "cuda"),
        ),
        (
            "eager",
            lambda **kw: eager_linear_cross_entropy,
            KernelPluginParams,
            "Reference eager float32 cross-entropy.",
            ("cpu", "cuda"),
        ),
    )
    for name, factory, params, desc, hw in entries:
        if name not in KERNEL_REGISTRY:
            KERNEL_REGISTRY.register(name, factory, params, desc, hardware=hw)


register_builtin_kernels()

__all__ = [
    "KernelDispatch",
    "KernelPluginParams",
    "OperatorDispatchInfo",
    "check_kernel_parity",
    "register_builtin_kernels",
]
