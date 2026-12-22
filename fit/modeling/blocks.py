"""Modular registered Transformer building blocks with explicit COMPUTE_DTYPE and FP32 invariants."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import nn

from fit.core.registry import (
    ATTN_REGISTRY,
    MLP_REGISTRY,
    NORM_REGISTRY,
    POS_EMB_REGISTRY,
    StrictParams,
)


@dataclass(slots=True)
class BlockDiagnostics:
    """Layer-level mechanistic telemetry captured during eager diagnostic probes or QK-Clip."""

    attn_max_logit: torch.Tensor | None = None  # [n_heads]
    attn_entropy: torch.Tensor | None = None  # [n_heads]
    resid_rms: float | None = None
    mlp_rms: float | None = None
    act_kurtosis: float | None = None
    act_max_to_rms: float | None = None
    mlp_sparsity: float | None = None
    resid_cos_sim: float | None = None


# ---------------------------------------------------------------------------
# Normalization Plugins (NORM_REGISTRY)
# ---------------------------------------------------------------------------


class NormParams(StrictParams):
    dim: int = Field(gt=0)
    eps: float = Field(default=1e-6, gt=0.0, lt=1.0)


class DynamicTanhParams(NormParams):
    init_alpha: float = Field(default=0.5, gt=0.0)


class RMSNorm(nn.Module):
    """RMSNorm accumulating variance strictly in float32, casting back explicitly."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = x_f32 * inv_rms
        out = normed * self.weight.float()
        return out.to(dtype=x.dtype)


class LayerNorm(nn.Module):
    """LayerNorm accumulating mean and variance strictly in float32."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))
        self.bias = nn.Parameter(torch.zeros(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        mean = x_f32.mean(dim=-1, keepdim=True)
        var = (x_f32 - mean).pow(2).mean(dim=-1, keepdim=True)
        normed = (x_f32 - mean) * torch.rsqrt(var + self.eps)
        out = normed * self.weight.float() + self.bias.float()
        return out.to(dtype=x.dtype)


class DynamicTanh(nn.Module):
    """Dynamic Tanh (DyT) normalization-free layer evaluated in float32."""

    def __init__(self, dim: int, eps: float = 1e-6, init_alpha: float = 0.5) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.alpha = nn.Parameter(torch.full((1,), float(init_alpha)))
        self.weight = nn.Parameter(torch.ones(self.dim))
        self.bias = nn.Parameter(torch.zeros(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.tanh(self.alpha.float() * x.float()) * self.weight.float() + self.bias.float()
        return out.to(dtype=x.dtype)


# ---------------------------------------------------------------------------
# Positional Embedding Plugins (POS_EMB_REGISTRY)
# ---------------------------------------------------------------------------


class RopeParams(StrictParams):
    head_dim: int = Field(gt=0)
    rope_theta: float = Field(default=500000.0, ge=10.0)
    max_seq_len: int = Field(default=4096, ge=4)


class YarnRopeParams(RopeParams):
    original_max_seq_len: int = Field(default=2048, ge=4)
    scale_factor: float = Field(default=2.0, ge=1.0)
    beta_fast: float = Field(default=32.0, gt=0.0)
    beta_slow: float = Field(default=1.0, gt=0.0)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding with frequencies and rotations strictly in float32."""

    def __init__(
        self,
        head_dim: int,
        rope_theta: float = 500000.0,
        max_seq_len: int = 4096,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        self.head_dim = int(head_dim)
        self.rope_theta = float(rope_theta)
        self.mscale = 1.0
        inv_freq = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("_cos_cache", torch.empty(0, dtype=torch.float32), persistent=False)
        self.register_buffer("_sin_cache", torch.empty(0, dtype=torch.float32), persistent=False)
        self._cached_seq_len = 0
        self._build_cache(max_seq_len, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        if (
            seq_len <= self._cached_seq_len
            and self._cos_cache.device == device
            and self._cos_cache.dtype == torch.float32
        ):
            return
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device=device, dtype=torch.float32))
        emb = torch.cat((freqs, freqs), dim=-1)
        self._cos_cache = emb.cos() * self.mscale
        self._sin_cache = emb.sin() * self.mscale
        self._cached_seq_len = seq_len

    def _apply(self, fn: Any, recurse: bool = True) -> RotaryEmbedding:
        """Keep RoPE frequency tables and caches in float32 even across `.to(dtype=bf16)`."""
        inv_orig = self.inv_freq
        super()._apply(fn, recurse=recurse)
        if (
            not inv_orig.is_meta
            and self.inv_freq.is_floating_point()
            and self.inv_freq.dtype != torch.float32
        ):
            self.inv_freq = inv_orig.to(device=self.inv_freq.device, dtype=torch.float32)
            self._cached_seq_len = 0
            self._cos_cache = torch.empty(0, device=self.inv_freq.device, dtype=torch.float32)
            self._sin_cache = torch.empty(0, device=self.inv_freq.device, dtype=torch.float32)
        elif self._cos_cache.is_floating_point() and self._cos_cache.dtype != torch.float32:
            self._cached_seq_len = 0
            self._cos_cache = torch.empty(0, device=self.inv_freq.device, dtype=torch.float32)
            self._sin_cache = torch.empty(0, device=self.inv_freq.device, dtype=torch.float32)
        return self

    def configure_hf_rope_scaling(
        self,
        rope_scaling: Mapping[str, Any],
        *,
        max_seq_len: int | None = None,
    ) -> None:
        """Apply HuggingFace-compatible RoPE scaling (`linear`, `yarn`, `llama3`) in float32."""
        rope_type = str(rope_scaling.get("rope_type") or rope_scaling.get("type") or "default").lower()
        if rope_type == "default":
            return
        device = self.inv_freq.device
        base = float(rope_scaling.get("rope_theta") or self.rope_theta)
        dim = self.head_dim
        pos_freqs = base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim)
        base_inv = 1.0 / pos_freqs

        if rope_type == "linear":
            factor = float(rope_scaling["factor"])
            new_inv = base_inv / factor
            new_mscale = float(rope_scaling.get("attention_factor") or 1.0)
        elif rope_type == "yarn":
            orig_max_pos = int(
                rope_scaling.get("original_max_position_embeddings")
                or max_seq_len
                or max(self._cached_seq_len, 1)
            )
            raw_factor = rope_scaling.get("factor")
            if raw_factor is None:
                eff_max = int(max_seq_len or orig_max_pos)
                factor = float(eff_max) / float(orig_max_pos)
            else:
                factor = float(raw_factor)

            def _yarn_mscale(scale: float, mscale_val: float = 1.0) -> float:
                if scale <= 1.0:
                    return 1.0
                return 0.1 * mscale_val * math.log(scale) + 1.0

            attn_factor = rope_scaling.get("attention_factor")
            if attn_factor is not None:
                new_mscale = float(attn_factor)
            else:
                mscale_num = rope_scaling.get("mscale")
                mscale_den = rope_scaling.get("mscale_all_dim")
                if mscale_num and mscale_den:
                    new_mscale = _yarn_mscale(factor, float(mscale_num)) / _yarn_mscale(
                        factor, float(mscale_den)
                    )
                else:
                    new_mscale = _yarn_mscale(factor)

            beta_fast = float(rope_scaling.get("beta_fast") or 32.0)
            beta_slow = float(rope_scaling.get("beta_slow") or 1.0)
            truncate = bool(rope_scaling.get("truncate", True))

            def _find_correction_dim(num_rotations: float) -> float:
                return (dim * math.log(orig_max_pos / (num_rotations * 2.0 * math.pi))) / (
                    2.0 * math.log(base)
                )

            low = _find_correction_dim(beta_fast)
            high = _find_correction_dim(beta_slow)
            if truncate:
                low = float(math.floor(low))
                high = float(math.ceil(high))
            low = max(low, 0.0)
            high = min(high, float(dim - 1))
            if low == high:
                high += 0.001

            ramp = torch.clamp(
                (torch.arange(dim // 2, device=device, dtype=torch.float32) - low) / (high - low),
                min=0.0,
                max=1.0,
            )
            extrap_factor = 1.0 - ramp
            inv_interp = base_inv / factor
            new_inv = inv_interp * (1.0 - extrap_factor) + base_inv * extrap_factor
        elif rope_type == "llama3":
            factor = float(rope_scaling["factor"])
            low_freq_factor = float(rope_scaling["low_freq_factor"])
            high_freq_factor = float(rope_scaling["high_freq_factor"])
            old_ctx = float(
                rope_scaling.get("original_max_position_embeddings")
                or max_seq_len
                or max(self._cached_seq_len, 1)
            )
            low_w = old_ctx / low_freq_factor
            high_w = old_ctx / high_freq_factor
            wavelen = (2.0 * math.pi) / base_inv
            inv_scaled = torch.where(wavelen > low_w, base_inv / factor, base_inv)
            smooth = (old_ctx / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
            smoothed = (1.0 - smooth) * inv_scaled / factor + smooth * inv_scaled
            is_med = (~(wavelen < high_w)) & (~(wavelen > low_w))
            new_inv = torch.where(is_med, smoothed, inv_scaled)
            new_mscale = float(rope_scaling.get("attention_factor") or 1.0)
        else:
            raise ValueError(f"Unsupported HuggingFace rope_type {rope_type!r}")

        self.rope_theta = base
        self.register_buffer("inv_freq", new_inv.to(device=device, dtype=torch.float32), persistent=False)
        self.mscale = new_mscale
        target_len = max(self._cached_seq_len, int(max_seq_len or 0))
        self._cached_seq_len = 0
        if target_len > 0:
            self._build_cache(target_len, device=device)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        positions: torch.Tensor | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # q, k: [B, H, S, D]
        seq_len = q.shape[-2]
        if positions is None:
            end_pos = int(pos_offset) + seq_len
            self._build_cache(end_pos, device=q.device)
            cos = self._cos_cache[int(pos_offset) : end_pos].unsqueeze(0).unsqueeze(0)
            sin = self._sin_cache[int(pos_offset) : end_pos].unsqueeze(0).unsqueeze(0)
        else:
            needed = int(positions.max().item()) + 1
            self._build_cache(max(needed, seq_len), device=q.device)
            if positions.ndim == 1:
                cos = self._cos_cache[positions].unsqueeze(0).unsqueeze(0)
                sin = self._sin_cache[positions].unsqueeze(0).unsqueeze(0)
            else:
                cos = self._cos_cache[positions].unsqueeze(1)
                sin = self._sin_cache[positions].unsqueeze(1)

        q_f32 = q.float()
        k_f32 = k.float()
        q_rot = q_f32 * cos + _rotate_half(q_f32) * sin
        k_rot = k_f32 * cos + _rotate_half(k_f32) * sin
        return q_rot.to(dtype=q.dtype), k_rot.to(dtype=k.dtype)


class YaRNRotaryEmbedding(RotaryEmbedding):
    """YaRN NTK-by-parts frequency-ramped RoPE in float32."""

    def __init__(
        self,
        head_dim: int,
        rope_theta: float = 500000.0,
        max_seq_len: int = 4096,
        original_max_seq_len: int = 2048,
        scale_factor: float = 2.0,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
    ) -> None:
        super().__init__(head_dim=head_dim, rope_theta=rope_theta, max_seq_len=max_seq_len)
        self.original_max_seq_len = int(original_max_seq_len)
        self.scale_factor = float(scale_factor)
        self.beta_fast = float(beta_fast)
        self.beta_slow = float(beta_slow)
        if self.scale_factor > 1.0:
            dim = float(head_dim)
            base_inv = 1.0 / (
                self.rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / dim)
            )
            wavelengths = (2.0 * math.pi) / base_inv
            low_w = self.original_max_seq_len / self.beta_fast
            high_w = self.original_max_seq_len / self.beta_slow
            ramp = torch.clamp((wavelengths - low_w) / max(high_w - low_w, 1e-6), min=0.0, max=1.0)
            inv_freq_extrap = base_inv
            inv_freq_interp = base_inv / self.scale_factor
            yarn_inv = inv_freq_extrap * (1.0 - ramp) + inv_freq_interp * ramp
            self.register_buffer("inv_freq", yarn_inv, persistent=False)
            self.mscale = 0.1 * math.log(self.scale_factor) + 1.0
            self._cached_seq_len = 0
            self._build_cache(max_seq_len, device=yarn_inv.device)


# ---------------------------------------------------------------------------
# Attention Plugins (ATTN_REGISTRY)
# ---------------------------------------------------------------------------


class GQAParams(StrictParams):
    d_model: int = Field(gt=0)
    n_heads: int = Field(gt=0)
    n_kv_heads: int = Field(gt=0)
    head_dim: int = Field(gt=0)
    qk_norm: bool = True
    attention_bias: bool = False
    o_proj_bias: bool = False
    norm_eps: float = Field(default=1e-6, gt=0.0, lt=1.0)
    sliding_window: int | None = Field(default=None, ge=1)
    doc_boundary_mask: bool = True


def build_attention_mask(
    seq_len: int,
    device: torch.device,
    *,
    doc_ids: torch.Tensor | None = None,
    sliding_window: int | None = None,
) -> torch.Tensor | None:
    """Build boolean attention mask `[B or 1, 1, S, S]` (True = attend allowed).

    Enforces strict causal ordering, optional document-boundary isolation (with self-attend
    fallback on padding positions `doc_id < 0` so softmax never yields NaN), and optional
    sliding window.
    """
    if doc_ids is None and sliding_window is None:
        return None
    idx = torch.arange(seq_len, device=device)
    causal = idx[:, None] >= idx[None, :]
    if sliding_window is not None:
        causal = causal & ((idx[:, None] - idx[None, :]) < sliding_window)

    if doc_ids is None:
        return causal.unsqueeze(0).unsqueeze(0)

    # doc_ids: [B, S]; -1 indicates pad token
    valid_q = doc_ids >= 0
    same_doc = (doc_ids[:, :, None] == doc_ids[:, None, :]) & valid_q[:, :, None]
    mask = causal.unsqueeze(0) & same_doc
    # Ensure pad rows attend strictly to themselves so softmax stays finite
    diag = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0)
    pad_row = (~valid_q).unsqueeze(-1)
    mask = torch.where(pad_row, diag, mask)
    return mask.unsqueeze(1)


def build_incremental_attention_mask(
    q_len: int,
    k_len: int,
    past_len: int,
    device: torch.device,
    *,
    sliding_window: int | None = None,
) -> torch.Tensor | None:
    """Build boolean attention mask `[1, 1, q_len, k_len]` for KV-cached incremental decoding.

    Returns ``None`` when the caller can run unmasked (single-token decode without sliding window)
    or standard causal attention (prefill with ``past_len == 0`` and no sliding window).
    """
    if q_len == 1 and sliding_window is None:
        return None
    if past_len == 0 and sliding_window is None:
        return None
    q_pos = torch.arange(past_len, past_len + q_len, device=device)[:, None]
    k_pos = torch.arange(k_len, device=device)[None, :]
    mask = q_pos >= k_pos
    if sliding_window is not None:
        mask = mask & ((q_pos - k_pos) < sliding_window)
    return mask.unsqueeze(0).unsqueeze(0)


class GroupedQueryAttention(nn.Module):
    """Grouped Query Attention with optional QK-Norm, doc-boundary isolation, and eager probes."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        *,
        qk_norm: bool = True,
        attention_bias: bool = False,
        o_proj_bias: bool = False,
        norm_eps: float = 1e-6,
        sliding_window: int | None = None,
        doc_boundary_mask: bool = True,
    ) -> None:
        super().__init__()
        if n_heads % n_kv_heads != 0:
            raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.n_rep = self.n_heads // self.n_kv_heads
        self.qk_norm = bool(qk_norm)
        self.attention_bias = bool(attention_bias)
        self.o_proj_bias = bool(o_proj_bias)
        self.sliding_window = sliding_window
        self.doc_boundary_mask = bool(doc_boundary_mask)
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(self.d_model, self.n_heads * self.head_dim, bias=self.attention_bias)
        self.k_proj = nn.Linear(
            self.d_model, self.n_kv_heads * self.head_dim, bias=self.attention_bias
        )
        self.v_proj = nn.Linear(
            self.d_model, self.n_kv_heads * self.head_dim, bias=self.attention_bias
        )
        self.o_proj = nn.Linear(
            self.n_heads * self.head_dim, self.d_model, bias=self.o_proj_bias
        )

        if self.qk_norm:
            self.q_norm: RMSNorm | None = RMSNorm(self.head_dim, eps=norm_eps)
            self.k_norm: RMSNorm | None = RMSNorm(self.head_dim, eps=norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_rep == 1:
            return x
        bsz, n_kv, seq_len, hdim = x.shape
        return (
            x[:, :, None, :, :]
            .expand(bsz, n_kv, self.n_rep, seq_len, hdim)
            .reshape(bsz, self.n_heads, seq_len, hdim)
        )

    @torch.no_grad()
    def _compute_tiled_max_logits(
        self,
        q: torch.Tensor,
        k_rep: torch.Tensor,
        attn_mask: torch.Tensor | None,
        tile_size: int = 256,
    ) -> torch.Tensor:
        """Compute exact per-head max attention logit in O(tile_size * S) memory."""
        _bsz, n_heads, seq_len, _ = q.shape
        k_len = int(k_rep.shape[-2])
        past_len = k_len - seq_len
        q_f32 = q.float()
        k_f32 = k_rep.float()
        k_t = k_f32.transpose(-2, -1)
        head_max = torch.full((n_heads,), float("-inf"), device=q.device, dtype=torch.float32)

        for start in range(0, seq_len, tile_size):
            end = min(seq_len, start + tile_size)
            scores = torch.matmul(q_f32[:, :, start:end, :], k_t) * self.scale
            if attn_mask is not None:
                tile_mask = attn_mask[:, :, start:end, :]
                scores = scores.masked_fill(~tile_mask, float("-inf"))
            else:
                q_idx = torch.arange(past_len + start, past_len + end, device=q.device)[:, None]
                k_idx = torch.arange(k_len, device=q.device)[None, :]
                causal = q_idx >= k_idx
                scores = scores.masked_fill(~causal.view(1, 1, end - start, k_len), float("-inf"))
            # Ignore entries masked to -inf
            finite = torch.where(torch.isfinite(scores), scores, float("-inf"))
            tile_max = finite.amax(dim=(0, 2, 3))
            head_max = torch.maximum(head_max, tile_max)
        return torch.where(torch.isfinite(head_max), head_max, torch.zeros_like(head_max))

    def forward(
        self,
        x: torch.Tensor,
        pos_emb: RotaryEmbedding,
        *,
        doc_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        force_eager: bool = False,
        capture_diagnostics: bool = False,
        track_max_logits: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]
        | tuple[
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
            tuple[torch.Tensor, torch.Tensor],
        ]
    ):
        bsz, seq_len, _ = x.shape
        past_len = int(past_key_value[0].shape[-2]) if past_key_value is not None else 0

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q, k = pos_emb(q, k, positions=positions, pos_offset=past_len)

        if past_key_value is not None:
            k_past, v_past = past_key_value
            k = torch.cat((k_past, k), dim=-2)
            v = torch.cat((v_past, v), dim=-2)
        present_kv = (k, v) if use_cache else None

        k_rep = self._repeat_kv(k)
        v_rep = self._repeat_kv(v)
        k_len = int(k.shape[-2])

        effective_doc_ids = doc_ids if (self.doc_boundary_mask and past_len == 0) else None
        if past_len == 0:
            attn_mask = build_attention_mask(
                seq_len,
                x.device,
                doc_ids=effective_doc_ids,
                sliding_window=self.sliding_window,
            )
        else:
            attn_mask = build_incremental_attention_mask(
                seq_len,
                k_len,
                past_len,
                x.device,
                sliding_window=self.sliding_window,
            )

        max_logit_vec: torch.Tensor | None = None
        entropy_vec: torch.Tensor | None = None

        if force_eager or capture_diagnostics:
            scores = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) * self.scale
            if attn_mask is not None:
                scores = scores.masked_fill(~attn_mask, float("-inf"))
            elif seq_len > 1:
                q_pos = torch.arange(past_len, past_len + seq_len, device=x.device)[:, None]
                k_pos = torch.arange(k_len, device=x.device)[None, :]
                causal = q_pos >= k_pos
                scores = scores.masked_fill(~causal.view(1, 1, seq_len, k_len), float("-inf"))

            probs = F.softmax(scores, dim=-1, dtype=torch.float32)
            out_heads = torch.matmul(probs, v_rep.float()).to(dtype=x.dtype)

            if capture_diagnostics or track_max_logits:
                with torch.no_grad():
                    finite_scores = torch.where(
                        torch.isfinite(scores), scores, torch.full_like(scores, float("-inf"))
                    )
                    max_logit_vec = finite_scores.amax(dim=(0, 2, 3))
                    max_logit_vec = torch.where(
                        torch.isfinite(max_logit_vec),
                        max_logit_vec,
                        torch.zeros_like(max_logit_vec),
                    )
            if capture_diagnostics:
                with torch.no_grad():
                    log_probs = torch.where(probs > 0, torch.log(probs.clamp_min(1e-12)), 0.0)
                    token_ent = -(probs * log_probs).sum(dim=-1)  # [B, H, S]
                    if effective_doc_ids is not None:
                        valid = (effective_doc_ids >= 0).unsqueeze(1).float()  # [B, 1, S]
                        denom = valid.sum(dim=(0, 2)).clamp_min(1.0)
                        entropy_vec = (token_ent * valid).sum(dim=(0, 2)) / denom
                    else:
                        entropy_vec = token_ent.mean(dim=(0, 2))
        else:
            if track_max_logits:
                max_logit_vec = self._compute_tiled_max_logits(q, k_rep, attn_mask)
            if attn_mask is not None:
                out_heads = F.scaled_dot_product_attention(
                    q, k_rep, v_rep, attn_mask=attn_mask, is_causal=False
                )
            else:
                out_heads = F.scaled_dot_product_attention(
                    q, k_rep, v_rep, is_causal=(seq_len > 1 and past_len == 0)
                )

        out = (
            out_heads.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        )
        proj_out = self.o_proj(out)
        if use_cache:
            assert present_kv is not None
            return proj_out, max_logit_vec, entropy_vec, present_kv
        return proj_out, max_logit_vec, entropy_vec


# ---------------------------------------------------------------------------
# MLP Plugins (MLP_REGISTRY)
# ---------------------------------------------------------------------------


class MLPParams(StrictParams):
    d_model: int = Field(gt=0)
    mlp_hidden_dim: int = Field(gt=0)


def _compute_activation_stats(act: torch.Tensor) -> tuple[float, float, float, float]:
    """Return (mlp_rms, act_kurtosis, act_max_to_rms, mlp_sparsity) on float32 tensor."""
    with torch.no_grad():
        a = act.float()
        rms = float(torch.sqrt(a.pow(2).mean()).item())
        mean = a.mean()
        centered = a - mean
        var = centered.pow(2).mean()
        kurt = float((centered.pow(4).mean() / (var.pow(2) + 1e-12)).item())
        max_abs = float(a.abs().max().item())
        max_to_rms = max_abs / max(rms, 1e-12)
        sparsity = float((a.abs() < 1e-3).float().mean().item())
    return rms, kurt, max_to_rms, sparsity


class SwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, mlp_hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, mlp_hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, mlp_hidden_dim, bias=False)
        self.down_proj = nn.Linear(mlp_hidden_dim, d_model, bias=False)

    def forward(
        self, x: torch.Tensor, *, capture_diagnostics: bool = False
    ) -> tuple[torch.Tensor, tuple[float, float, float, float] | None]:
        act = F.silu(self.gate_proj(x)) * self.up_proj(x)
        stats = _compute_activation_stats(act) if capture_diagnostics else None
        return self.down_proj(act), stats


class GeGLUMLP(nn.Module):
    def __init__(self, d_model: int, mlp_hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, mlp_hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, mlp_hidden_dim, bias=False)
        self.down_proj = nn.Linear(mlp_hidden_dim, d_model, bias=False)

    def forward(
        self, x: torch.Tensor, *, capture_diagnostics: bool = False
    ) -> tuple[torch.Tensor, tuple[float, float, float, float] | None]:
        act = F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x)
        stats = _compute_activation_stats(act) if capture_diagnostics else None
        return self.down_proj(act), stats


class ReLU2MLP(nn.Module):
    def __init__(self, d_model: int, mlp_hidden_dim: int) -> None:
        super().__init__()
        self.up_proj = nn.Linear(d_model, mlp_hidden_dim, bias=False)
        self.down_proj = nn.Linear(mlp_hidden_dim, d_model, bias=False)

    def forward(
        self, x: torch.Tensor, *, capture_diagnostics: bool = False
    ) -> tuple[torch.Tensor, tuple[float, float, float, float] | None]:
        act = F.relu(self.up_proj(x)).square()
        stats = _compute_activation_stats(act) if capture_diagnostics else None
        return self.down_proj(act), stats


# ---------------------------------------------------------------------------
# Transformer Block
# ---------------------------------------------------------------------------


class TransformerBlock(nn.Module):
    """Modular decoder block supporting `pre` and `olmo2_reordered` norm placement."""

    def __init__(
        self,
        *,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        mlp_hidden_dim: int,
        mlp_type: Literal["swiglu", "geglu", "relu2"] = "swiglu",
        norm_type: Literal["rmsnorm", "layernorm", "dynamic_tanh"] = "rmsnorm",
        norm_eps: float = 1e-6,
        norm_placement: Literal["pre", "olmo2_reordered"] = "pre",
        qk_norm: bool = True,
        attention_bias: bool = False,
        o_proj_bias: bool = False,
        sliding_window: int | None = None,
        doc_boundary_mask: bool = True,
    ) -> None:
        super().__init__()
        self.norm_placement = norm_placement
        self.norm1 = NORM_REGISTRY.create(norm_type, dim=d_model, eps=norm_eps)
        self.norm2 = NORM_REGISTRY.create(norm_type, dim=d_model, eps=norm_eps)
        self.attn: GroupedQueryAttention = ATTN_REGISTRY.create(
            "gqa",
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            qk_norm=qk_norm,
            attention_bias=attention_bias,
            o_proj_bias=o_proj_bias,
            norm_eps=norm_eps,
            sliding_window=sliding_window,
            doc_boundary_mask=doc_boundary_mask,
        )
        self.mlp = MLP_REGISTRY.create(mlp_type, d_model=d_model, mlp_hidden_dim=mlp_hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        pos_emb: RotaryEmbedding,
        *,
        doc_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        force_eager: bool = False,
        capture_diagnostics: bool = False,
        track_max_logits: bool = False,
    ) -> (
        tuple[torch.Tensor, BlockDiagnostics | None]
        | tuple[torch.Tensor, BlockDiagnostics | None, tuple[torch.Tensor, torch.Tensor]]
    ):
        x_in = x
        present_kv: tuple[torch.Tensor, torch.Tensor] | None = None
        if self.norm_placement == "pre":
            attn_res = self.attn(
                self.norm1(x),
                pos_emb,
                doc_ids=doc_ids,
                positions=positions,
                past_key_value=past_key_value,
                use_cache=use_cache,
                force_eager=force_eager,
                capture_diagnostics=capture_diagnostics,
                track_max_logits=track_max_logits,
            )
            if use_cache:
                attn_out, max_logits, ent, present_kv = attn_res  # type: ignore[misc]
            else:
                attn_out, max_logits, ent = attn_res  # type: ignore[misc]
            h = x + attn_out
            mlp_out, mlp_stats = self.mlp(self.norm2(h), capture_diagnostics=capture_diagnostics)
            out = h + mlp_out
        elif self.norm_placement == "olmo2_reordered":
            attn_res = self.attn(
                x,
                pos_emb,
                doc_ids=doc_ids,
                positions=positions,
                past_key_value=past_key_value,
                use_cache=use_cache,
                force_eager=force_eager,
                capture_diagnostics=capture_diagnostics,
                track_max_logits=track_max_logits,
            )
            if use_cache:
                attn_out, max_logits, ent, present_kv = attn_res  # type: ignore[misc]
            else:
                attn_out, max_logits, ent = attn_res  # type: ignore[misc]
            h = x + self.norm1(attn_out)
            mlp_out, mlp_stats = self.mlp(h, capture_diagnostics=capture_diagnostics)
            out = h + self.norm2(mlp_out)
        else:
            raise ValueError(f"Unsupported norm_placement {self.norm_placement!r}")

        if not capture_diagnostics and not track_max_logits:
            if use_cache:
                assert present_kv is not None
                return out, None, present_kv
            return out, None

        diag = BlockDiagnostics(attn_max_logit=max_logits, attn_entropy=ent)
        if capture_diagnostics:
            with torch.no_grad():
                out_f32 = out.float()
                in_f32 = x_in.float()
                diag.resid_rms = float(torch.sqrt(out_f32.pow(2).mean()).item())
                diag.resid_cos_sim = float(
                    F.cosine_similarity(in_f32, out_f32, dim=-1).mean().item()
                )
            if mlp_stats is not None:
                diag.mlp_rms, diag.act_kurtosis, diag.act_max_to_rms, diag.mlp_sparsity = mlp_stats
        if use_cache:
            assert present_kv is not None
            return out, diag, present_kv
        return out, diag


class MTPModule(nn.Module):
    """DeepSeek-V3 style sequential Multi-Token Prediction module.

    Fuses the previous hidden representation and next-token embedding via
    ``proj([norm_h(h_prev), norm_e(next_embed)]) -> TransformerBlock -> final_norm``,
    sharing ``embed_tokens`` and ``lm_head`` with the main trunk.
    """

    def __init__(
        self,
        *,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        mlp_hidden_dim: int,
        mlp_type: str = "swiglu",
        norm_type: str = "rmsnorm",
        norm_eps: float = 1e-6,
        norm_placement: str = "pre",
        qk_norm: bool = True,
        attention_bias: bool = False,
        o_proj_bias: bool = False,
        doc_boundary_mask: bool = True,
    ) -> None:
        super().__init__()
        self.norm_h = NORM_REGISTRY.create(norm_type, dim=d_model, eps=norm_eps)
        self.norm_e = NORM_REGISTRY.create(norm_type, dim=d_model, eps=norm_eps)
        self.proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.block = TransformerBlock(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            mlp_hidden_dim=mlp_hidden_dim,
            mlp_type=mlp_type,
            norm_type=norm_type,
            norm_eps=norm_eps,
            norm_placement=norm_placement,
            qk_norm=qk_norm,
            attention_bias=attention_bias,
            o_proj_bias=o_proj_bias,
            doc_boundary_mask=doc_boundary_mask,
        )
        self.final_norm = NORM_REGISTRY.create(norm_type, dim=d_model, eps=norm_eps)

    def forward(
        self,
        h_prev: torch.Tensor,
        next_embed: torch.Tensor,
        pos_emb: RotaryEmbedding,
        *,
        doc_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        force_eager: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fused = torch.cat([self.norm_h(h_prev), self.norm_e(next_embed)], dim=-1)
        h_in = self.proj(fused)
        h_out, _ = self.block(
            h_in,
            pos_emb,
            doc_ids=doc_ids,
            positions=positions,
            force_eager=force_eager,
            capture_diagnostics=False,
            track_max_logits=False,
        )
        return h_out, self.final_norm(h_out)


def register_builtin_modeling_blocks() -> None:
    """Register all built-in norm, pos_emb, attention, and MLP plugins (idempotent)."""
    norm_entries = (
        ("rmsnorm", RMSNorm, NormParams, "RMSNorm with float32 variance accumulation."),
        ("layernorm", LayerNorm, NormParams, "LayerNorm with float32 mean/variance accumulation."),
        (
            "dynamic_tanh",
            DynamicTanh,
            DynamicTanhParams,
            "Dynamic Tanh (DyT) normalization-free layer.",
        ),
    )
    for name, factory, params, desc in norm_entries:
        if name not in NORM_REGISTRY:
            NORM_REGISTRY.register(name, factory, params, desc, hardware=("cpu", "cuda"))

    pos_entries = (
        ("rope", RotaryEmbedding, RopeParams, "Rotary Position Embedding in float32."),
        (
            "yarn_rope",
            YaRNRotaryEmbedding,
            YarnRopeParams,
            "YaRN NTK-by-parts frequency-ramped RoPE in float32.",
        ),
    )
    for name, factory, params, desc in pos_entries:
        if name not in POS_EMB_REGISTRY:
            POS_EMB_REGISTRY.register(name, factory, params, desc, hardware=("cpu", "cuda"))

    if "gqa" not in ATTN_REGISTRY:
        ATTN_REGISTRY.register(
            "gqa",
            GroupedQueryAttention,
            GQAParams,
            "Grouped Query Attention with optional QK-Norm, sliding window, and doc-boundary mask.",
            hardware=("cpu", "cuda"),
        )

    mlp_entries = (
        ("swiglu", SwiGLUMLP, MLPParams, "SwiGLU gated MLP (SiLU(gate) * up -> down)."),
        ("geglu", GeGLUMLP, MLPParams, "GeGLU gated MLP (GELU(gate) * up -> down)."),
        ("relu2", ReLU2MLP, MLPParams, "Squared-ReLU 2-matrix MLP (ReLU(up)^2 -> down)."),
    )
    for name, factory, params, desc in mlp_entries:
        if name not in MLP_REGISTRY:
            MLP_REGISTRY.register(name, factory, params, desc, hardware=("cpu", "cuda"))


register_builtin_modeling_blocks()


__all__ = [
    "BlockDiagnostics",
    "DynamicTanh",
    "GeGLUMLP",
    "GroupedQueryAttention",
    "LayerNorm",
    "MLPParams",
    "MTPModule",
    "NormParams",
    "RMSNorm",
    "ReLU2MLP",
    "RotaryEmbedding",
    "SwiGLUMLP",
    "TransformerBlock",
    "YaRNRotaryEmbedding",
    "build_attention_mask",
    "build_incremental_attention_mask",
    "register_builtin_modeling_blocks",
]
