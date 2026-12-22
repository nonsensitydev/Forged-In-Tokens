"""Pure-PyTorch 4-bit NF4 QLoRA and LoRA adapter modules, saving, loading, and merging."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field
from torch import nn

# Exact Dettmers et al. (2023) QLoRA NormalFloat4 16-level codebook
NF4_LEVELS: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

DEFAULT_LORA_TARGETS: list[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


class LoRAConfig(BaseModel):
    """Adapter configuration for full fine-tuning, LoRA, NF4 QLoRA, or arch heads_only."""

    method: Literal["full", "lora", "qlora", "heads_only"] = "full"
    rank: int = Field(default=16, ge=1, le=256)
    alpha: float = Field(default=32.0, gt=0.0)
    dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: list[str] = Field(default_factory=lambda: list(DEFAULT_LORA_TARGETS))
    nf4_blocksize: int = Field(default=64, ge=16, le=256)
    merge_on_save: bool = False
    arch_adapt: dict[str, Any] | None = None
    quantize_base_4bit: bool = False


class NF4Linear(nn.Module):
    """Frozen linear layer storing weights packed as 4-bit NormalFloat4 (2 nibbles/byte)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        blocksize: int = 64,
        has_bias: bool = False,
        absmax_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.blocksize = int(blocksize)
        self.numel = self.in_features * self.out_features
        self.n_blocks = math.ceil(self.numel / self.blocksize)
        self.padded_numel = self.n_blocks * self.blocksize
        if self.padded_numel % 2 != 0:
            self.padded_numel += 1
        packed_len = self.padded_numel // 2
        self.register_buffer("weight_packed", torch.zeros(packed_len, dtype=torch.uint8))
        self.register_buffer("absmax", torch.ones(self.n_blocks, dtype=absmax_dtype))
        self.register_buffer("codebook", torch.tensor(NF4_LEVELS, dtype=torch.float32))
        if has_bias:
            self.register_buffer("bias", torch.zeros(self.out_features, dtype=absmax_dtype))
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_weight(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        blocksize: int = 64,
        absmax_dtype: torch.dtype = torch.bfloat16,
    ) -> NF4Linear:
        """Quantize a 2D weight tensor blockwise into packed 4-bit NF4 storage."""
        out_features, in_features = weight.shape
        layer = cls(
            in_features,
            out_features,
            blocksize=blocksize,
            has_bias=(bias is not None),
            absmax_dtype=absmax_dtype,
        )
        device = weight.device
        flat = weight.detach().float().reshape(-1)
        pad = layer.n_blocks * layer.blocksize - flat.numel()
        if pad > 0:
            flat = F.pad(flat, (0, pad))
        blocks = flat.view(layer.n_blocks, layer.blocksize)
        absmax = blocks.abs().amax(dim=1)
        safe_scale = absmax.clamp_min(1e-12)
        normed = blocks / safe_scale.unsqueeze(1)

        codebook = torch.tensor(NF4_LEVELS, dtype=torch.float32, device=device)
        # Nearest-level quantization via midpoint boundaries (15 thresholds)
        # Using searchsorted avoids allocating an [n_blocks, blocksize, 16] tensor for 7B weights.
        boundaries = 0.5 * (codebook[:-1] + codebook[1:])
        flat_normed = normed.reshape(-1)
        q_idx = torch.bucketize(flat_normed, boundaries, out_int32=True).to(torch.uint8)
        if q_idx.numel() < layer.padded_numel:
            q_idx = F.pad(q_idx, (0, layer.padded_numel - q_idx.numel()))
        packed = (q_idx[0::2] << 4) | (q_idx[1::2] & 0x0F)

        layer.weight_packed = packed.contiguous()
        layer.absmax = absmax.to(dtype=absmax_dtype).contiguous()
        layer.codebook = codebook
        if bias is not None:
            layer.bias = bias.detach().to(device=device, dtype=absmax_dtype).contiguous()
        return layer

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        blocksize: int = 64,
        absmax_dtype: torch.dtype = torch.bfloat16,
    ) -> NF4Linear:
        return cls.from_weight(
            linear.weight, linear.bias, blocksize=blocksize, absmax_dtype=absmax_dtype
        )

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Unpack 4-bit NF4 nibbles back into a 2D weight tensor of ``dtype``."""
        packed = self.weight_packed
        # Bound temporary indices and float32 intermediates for wide projections.
        cb = self.codebook.to(device=packed.device, dtype=torch.float32)
        result = torch.empty(self.n_blocks * self.blocksize, device=packed.device, dtype=dtype)
        chunk = max(2, (4194304 // (2 * self.blocksize)) * 2)
        for i in range(0, self.n_blocks, chunk):
            j = min(self.n_blocks, i + chunk)
            start, end = i * self.blocksize, j * self.blocksize
            data = packed[start // 2 : (end + 1) // 2]
            indices = torch.stack((data >> 4, data & 15), dim=1).flatten()[: end - start].int()
            vals = cb[indices].view(j - i, self.blocksize)
            vals.mul_(self.absmax[i:j].float().unsqueeze(1))
            result[start:end].copy_(vals.flatten())
        return result[: self.numel].view(self.out_features, self.in_features)

    def storage_bytes(self) -> int:
        total = int(self.weight_packed.numel() * self.weight_packed.element_size())
        total += int(self.absmax.numel() * self.absmax.element_size())
        if self.bias is not None:
            total += int(self.bias.numel() * self.bias.element_size())
        return total

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping a frozen ``nn.Linear`` or ``NF4Linear`` base layer."""

    def __init__(
        self,
        base: nn.Linear | NF4Linear,
        *,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base = base
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.base_scaling = self.alpha / float(self.rank)
        self.scaling = self.base_scaling
        self.adapter_enabled = True
        self.drop = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()

        for p in self.base.parameters():
            p.requires_grad_(False)

        ref_device = (
            base.weight_packed.device if isinstance(base, NF4Linear) else base.weight.device
        )
        # Keep adapter parameters in FP32 for stable small AdamW updates on CUDA/CPU.
        self.lora_A = nn.Parameter(
            torch.empty((self.rank, self.in_features), dtype=torch.float32, device=ref_device)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((self.out_features, self.rank), dtype=torch.float32, device=ref_device)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.adapter_enabled or self.scaling == 0.0:
            return out
        x_d = self.drop(x)
        a = self.lora_A.to(dtype=x_d.dtype)
        b = self.lora_B.to(dtype=x_d.dtype)
        delta = F.linear(F.linear(x_d, a), b) * float(self.scaling)
        return out + delta.to(dtype=out.dtype)

    def merge_into_linear(self, dtype: torch.dtype | None = None) -> nn.Linear:
        """Materialize a standard merged ``nn.Linear`` containing base + LoRA delta."""
        if isinstance(self.base, NF4Linear):
            target_dtype = dtype or self.base.absmax.dtype
            base_w = self.base.dequantize(dtype=torch.float32)
            base_b = self.base.bias.detach().float() if self.base.bias is not None else None
        else:
            target_dtype = dtype or self.base.weight.dtype
            base_w = self.base.weight.detach().float()
            base_b = self.base.bias.detach().float() if self.base.bias is not None else None

        delta = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * float(
            self.base_scaling
        )
        merged_w = (base_w + delta).to(dtype=target_dtype)
        linear = nn.Linear(
            self.in_features,
            self.out_features,
            bias=(base_b is not None),
            device=merged_w.device,
            dtype=target_dtype,
        )
        with torch.no_grad():
            linear.weight.copy_(merged_w)
            if base_b is not None and linear.bias is not None:
                linear.bias.copy_(base_b.to(dtype=target_dtype))
        return linear


def _set_submodule(root: nn.Module, dotted_name: str, new_mod: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_mod)


def _tensor_nbytes(t: torch.Tensor | None) -> int:
    return 0 if t is None else int(t.numel() * t.element_size())


def apply_lora(
    model: nn.Module,
    cfg: LoRAConfig,
    *,
    exclude_prefixes: tuple[str, ...] = ("mtp_heads.",),
) -> dict[str, Any]:
    """Freeze base weights and wrap matching Linear modules with LoRA or NF4 QLoRA."""
    if cfg.method == "full":
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        return {
            "method": "full",
            "replaced_layers": 0,
            "trainable_params": int(trainable),
            "total_params": int(total),
            "trainable_pct": round(100.0 * trainable / max(1, total), 4),
            "base_bytes": sum(_tensor_nbytes(p) for p in model.parameters()),
            "adapter_bytes": 0,
        }

    targets = set(cfg.target_modules or DEFAULT_LORA_TARGETS)
    for param in model.parameters():
        param.requires_grad_(False)

    if cfg.method == "heads_only":
        unfreeze_arch_adapt_params(model)
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        nf4_params = sum(m.numel for m in model.modules() if isinstance(m, NF4Linear))
        total_params = trainable_params + frozen_params + nf4_params
        adapter_bytes = sum(_tensor_nbytes(p) for p in model.parameters() if p.requires_grad)
        base_bytes = sum(
            _tensor_nbytes(p) for p in model.parameters() if not p.requires_grad
        ) + sum(m.storage_bytes() for m in model.modules() if isinstance(m, NF4Linear))
        return {
            "method": "heads_only",
            "replaced_layers": 0,
            "trainable_params": int(trainable_params),
            "total_params": int(total_params),
            "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 4),
            "base_bytes": int(base_bytes),
            "adapter_bytes": int(adapter_bytes),
        }

    candidates: list[tuple[str, nn.Linear | NF4Linear]] = []
    for name, mod in list(model.named_modules()):
        if exclude_prefixes and any(name.startswith(pref) for pref in exclude_prefixes):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in targets and isinstance(mod, (nn.Linear, NF4Linear)):
            candidates.append((name, mod))

    replaced = 0
    for name, mod in candidates:
        base: nn.Linear | NF4Linear
        if cfg.method == "qlora" and isinstance(mod, nn.Linear):
            abs_dt = torch.bfloat16 if mod.weight.dtype == torch.bfloat16 else torch.float32
            base = NF4Linear.from_linear(mod, blocksize=int(cfg.nf4_blocksize), absmax_dtype=abs_dt)
        else:
            base = mod
        wrapped = LoRALinear(
            base,
            rank=int(cfg.rank),
            alpha=float(cfg.alpha),
            dropout=float(cfg.dropout),
        )
        _set_submodule(model, name, wrapped)
        replaced += 1

    if replaced == 0:
        raise ValueError(f"No matching Linear modules found for LoRA targets: {sorted(targets)}")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    nf4_params = sum(m.numel for m in model.modules() if isinstance(m, NF4Linear))
    total_params = trainable_params + frozen_params + nf4_params
    adapter_bytes = sum(_tensor_nbytes(p) for p in model.parameters() if p.requires_grad)
    base_bytes = sum(_tensor_nbytes(p) for p in model.parameters() if not p.requires_grad) + sum(
        m.storage_bytes() for m in model.modules() if isinstance(m, NF4Linear)
    )

    return {
        "method": cfg.method,
        "replaced_layers": replaced,
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 4),
        "base_bytes": int(base_bytes),
        "adapter_bytes": int(adapter_bytes),
    }


def unfreeze_arch_adapt_params(model: nn.Module) -> int:
    """Enable gradients on Looped Transformer controls and MTP heads without unfreezing backbone."""
    unfrozen = 0
    for name, param in model.named_parameters():
        if name in ("loop_gates", "loop_step_embed") or name.startswith("mtp_heads."):
            param.requires_grad_(True)
            unfrozen += int(param.numel())
    return unfrozen


def set_adapters_enabled(model: nn.Module, enabled: bool) -> None:
    """Temporarily toggle LoRA adapters on/off (used for zero-extra-VRAM DPO reference pass)."""
    if getattr(model, "script_gate", None) is not None:
        model.script_gate.enabled = bool(enabled)
    for mod in model.modules():
        if isinstance(mod, LoRALinear):
            mod.adapter_enabled = bool(enabled)


def extract_adapter_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract trainable LoRA A/B tensors plus any Loop/MTP retrofit tensors on CPU."""
    sd: dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            sd[f"{name}.lora_A"] = mod.lora_A.detach().cpu().clone()
            sd[f"{name}.lora_B"] = mod.lora_B.detach().cpu().clone()
    if getattr(model, "script_gate", None) is not None:
        sd.update(
            {
                "script_gate." + k: v.detach().cpu().clone()
                for k, v in model.script_gate.state_dict().items()
            }
        )
    for pname, param in model.named_parameters():
        if pname in ("loop_gates", "loop_step_embed") or pname.startswith("mtp_heads."):
            sd[pname] = param.detach().cpu().clone()
    return sd


def load_adapter_state_dict(
    model: nn.Module,
    state_dict: dict[str, torch.Tensor],
    *,
    allow_no_lora: bool = False,
) -> int:
    """Load saved LoRA A/B tensors and any Loop/MTP retrofit tensors into ``model``."""
    if getattr(model, "script_gate", None) is not None:
        model.script_gate.load_state_dict(
            {
                k.removeprefix("script_gate."): v
                for k, v in state_dict.items()
                if k.startswith("script_gate.")
            }
        )
    loaded_lora = 0
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            a_key = f"{name}.lora_A"
            b_key = f"{name}.lora_B"
            if a_key in state_dict and b_key in state_dict:
                with torch.no_grad():
                    mod.lora_A.copy_(
                        state_dict[a_key].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype)
                    )
                    mod.lora_B.copy_(
                        state_dict[b_key].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype)
                    )
                loaded_lora += 1

    loaded_arch = 0
    param_map = dict(model.named_parameters())
    for key, tensor in state_dict.items():
        if (
            key in ("loop_gates", "loop_step_embed") or key.startswith("mtp_heads.")
        ) and key in param_map:
            p = param_map[key]
            with torch.no_grad():
                p.copy_(tensor.to(device=p.device, dtype=p.dtype))
            loaded_arch += 1

    if loaded_lora == 0 and not (allow_no_lora and loaded_arch > 0):
        raise ValueError("Adapter weights file did not match any LoRA layer in the model.")
    return loaded_lora + loaded_arch


def merge_lora_weights(model: nn.Module, dtype: torch.dtype | None = None) -> int:
    """Replace all ``LoRALinear`` wrappers with merged standard ``nn.Linear`` layers."""
    targets = [
        (name, mod) for name, mod in list(model.named_modules()) if isinstance(mod, LoRALinear)
    ]
    for name, mod in targets:
        _set_submodule(model, name, mod.merge_into_linear(dtype=dtype))
    # NF4 also covers untargeted linears. A standalone checkpoint must
    # materialize those weights too or strict reload will fail.
    for name, mod in list(model.named_modules()):
        if isinstance(mod, NF4Linear):
            weight = mod.dequantize(dtype=dtype or mod.absmax.dtype)
            layer = nn.Linear(
                mod.in_features, mod.out_features, bias=mod.bias is not None, device="meta"
            )
            layer.weight = nn.Parameter(weight)
            if mod.bias is not None:
                layer.bias = nn.Parameter(mod.bias.to(weight.dtype))
            _set_submodule(model, name, layer)
    return len(targets)


def save_adapter_files(
    target_dir: Path,
    model: nn.Module,
    cfg: LoRAConfig,
    *,
    parent_checkpoint_id: str,
    parent_checkpoint_path: str,
) -> dict[str, Any]:
    """Write ``adapter_weights.pt`` and ``adapter_config.json`` into ``target_dir``."""
    sd = extract_adapter_state_dict(model)
    torch.save(sd, target_dir / "adapter_weights.pt")
    meta = {
        **cfg.model_dump(mode="json"),
        "discouraged_scripts": model.script_gate.scripts
        if getattr(model, "script_gate", None) is not None
        else [],
        "parent_checkpoint_id": parent_checkpoint_id,
        "parent_checkpoint_path": str(parent_checkpoint_path),
        "adapter_tensors": len(sd),
    }
    (target_dir / "adapter_config.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    return meta


__all__ = [
    "DEFAULT_LORA_TARGETS",
    "NF4_LEVELS",
    "LoRAConfig",
    "LoRALinear",
    "NF4Linear",
    "apply_lora",
    "extract_adapter_state_dict",
    "load_adapter_state_dict",
    "merge_lora_weights",
    "save_adapter_files",
    "set_adapters_enabled",
    "unfreeze_arch_adapt_params",
]
