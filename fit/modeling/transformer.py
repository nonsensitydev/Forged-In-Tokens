"""Modular DecoderOnlyLM with explicit COMPUTE_DTYPE, gradient checkpointing, and probes."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from fit.config.schema import FitConfig
from fit.core.registry import POS_EMB_REGISTRY, load_plugins
from fit.modeling.blocks import BlockDiagnostics, MTPModule, RotaryEmbedding, TransformerBlock


@dataclass(slots=True)
class ModelOutput:
    """Structured forward output from DecoderOnlyLM."""

    loss: torch.Tensor | None = None
    ce_loss: torch.Tensor | None = None
    z_loss: torch.Tensor | None = None
    mtp_loss: torch.Tensor | None = None
    log_z_mean: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    per_token_loss: torch.Tensor | None = None
    layer_diagnostics: list[BlockDiagnostics] = field(default_factory=list)
    attn_max_logits: list[torch.Tensor] = field(default_factory=list)
    past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None
    hidden_states: torch.Tensor | None = None


def eager_linear_cross_entropy(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    z_loss_weight: float = 0.0,
    ignore_index: int = -100,
    return_per_token_loss: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Reference eager FP32 linear + cross-entropy + Z-loss."""
    logits = F.linear(hidden, lm_head_weight).float()  # [B, S, V]
    bsz, seq_len, vocab = logits.shape
    flat_logits = logits.view(-1, vocab)
    flat_targets = targets.reshape(-1)
    valid_mask = flat_targets != ignore_index

    per_tok = F.cross_entropy(
        flat_logits, flat_targets, ignore_index=ignore_index, reduction="none"
    )
    log_z = torch.logsumexp(flat_logits, dim=-1)

    valid_count = valid_mask.sum().clamp_min(1)
    ce_loss = per_tok.sum() / valid_count
    if valid_mask.any():
        z_loss = (log_z[valid_mask] ** 2).mean()
        log_z_mean = log_z[valid_mask].mean()
    else:
        z_loss = logits.new_zeros(())
        log_z_mean = logits.new_zeros(())

    total_loss = ce_loss + float(z_loss_weight) * z_loss
    per_tok_out = per_tok.view(bsz, seq_len) if return_per_token_loss else None
    return total_loss, ce_loss, z_loss, log_z_mean, per_tok_out


def chunked_pytorch_linear_cross_entropy(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    z_loss_weight: float = 0.0,
    ignore_index: int = -100,
    chunk_size: int = 512,
    script_gate: nn.Module | None = None,
    return_per_token_loss: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Memory-bounded chunked PyTorch linear + CE + Z-loss (never materializes full [B, S, V])."""
    bsz, seq_len, d_model = hidden.shape
    flat_hidden = hidden.reshape(-1, d_model)
    flat_targets = targets.reshape(-1)
    total_tokens = flat_hidden.shape[0]
    valid_total = int((flat_targets != ignore_index).sum().item())

    if valid_total == 0:
        zero = hidden.new_zeros((), dtype=torch.float32)
        per_tok = (
            hidden.new_zeros((bsz, seq_len), dtype=torch.float32) if return_per_token_loss else None
        )
        return zero, zero, zero, zero, per_tok

    def _chunk_fn(
        h_chunk: torch.Tensor, t_chunk: torch.Tensor, w: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits_f32 = F.linear(h_chunk, w).float()
        if script_gate is not None:
            logits_f32 = script_gate(h_chunk, logits_f32)
        ce_sum = F.cross_entropy(logits_f32, t_chunk, ignore_index=ignore_index, reduction="sum")
        log_z = torch.logsumexp(logits_f32, dim=-1)
        valid = t_chunk != ignore_index
        z_sum = torch.where(valid, log_z.square(), torch.zeros_like(log_z)).sum()
        lz_sum = torch.where(valid, log_z, torch.zeros_like(log_z)).sum()
        return ce_sum, z_sum, lz_sum

    ce_acc = hidden.new_zeros((), dtype=torch.float32)
    z_acc = hidden.new_zeros((), dtype=torch.float32)
    lz_acc = hidden.new_zeros((), dtype=torch.float32)
    per_tok_chunks: list[torch.Tensor] = []

    use_ckpt = torch.is_grad_enabled() and (
        flat_hidden.requires_grad or lm_head_weight.requires_grad
    )

    for start in range(0, total_tokens, chunk_size):
        end = min(total_tokens, start + chunk_size)
        h_c = flat_hidden[start:end]
        t_c = flat_targets[start:end]
        if use_ckpt:
            ce_c, z_c, lz_c = checkpoint(_chunk_fn, h_c, t_c, lm_head_weight, use_reentrant=False)
        else:
            ce_c, z_c, lz_c = _chunk_fn(h_c, t_c, lm_head_weight)
        ce_acc = ce_acc + ce_c
        z_acc = z_acc + z_c
        lz_acc = lz_acc + lz_c

        if return_per_token_loss:
            with torch.no_grad():
                logits_c = F.linear(h_c, lm_head_weight).float()
                if script_gate is not None:
                    logits_c = script_gate(h_c, logits_c)
                pt_c = F.cross_entropy(logits_c, t_c, ignore_index=ignore_index, reduction="none")
                per_tok_chunks.append(pt_c)

    denom = float(valid_total)
    ce_loss = ce_acc / denom
    z_loss = z_acc / denom
    log_z_mean = lz_acc / denom
    total_loss = ce_loss + float(z_loss_weight) * z_loss
    per_tok_out = (
        torch.cat(per_tok_chunks, dim=0).view(bsz, seq_len) if return_per_token_loss else None
    )
    return total_loss, ce_loss, z_loss, log_z_mean, per_tok_out


class DecoderOnlyLM(nn.Module):
    """Modular pretraining Transformer with explicit compute dtype and mechanistic probes."""

    def __init__(
        self,
        config: FitConfig | Mapping[str, Any],
        *,
        kernel_dispatch: Any | None = None,
        hf_overrides: Mapping[str, Any] | None = None,
        defer_base_init: bool = False,
    ) -> None:
        super().__init__()
        load_plugins()
        self.cfg = (
            config if isinstance(config, FitConfig) else FitConfig.model_validate(dict(config))
        )
        self.kernel_dispatch = kernel_dispatch
        self.hf_overrides: dict[str, Any] = dict(hf_overrides) if hf_overrides else {}

        m = self.cfg.model
        p = self.cfg.precision_and_kernels
        tok = self.cfg.data.tokenizer
        pack = self.cfg.data.packing
        ov = self.hf_overrides

        self.vocab_size = int(ov.get("vocab_size", tok.vocab_size))
        self.d_model = int(ov.get("d_model", m.d_model))
        self.n_layers = int(ov.get("n_layers", m.n_layers))
        self.n_heads = int(ov.get("n_heads", m.n_heads))
        self.n_kv_heads = int(ov.get("n_kv_heads", m.n_kv_heads))
        self.head_dim = int(ov.get("head_dim", m.head_dim))
        self.mlp_hidden_dim = int(ov.get("mlp_hidden_dim", m.mlp_hidden_dim))
        self.norm_eps = float(ov.get("norm_eps", m.norm_eps))
        self.rope_theta = float(ov.get("rope_theta", m.rope_theta))
        self.qk_norm = bool(ov.get("qk_norm", m.qk_norm))
        self.attention_bias = bool(ov.get("attention_bias", False))
        self.o_proj_bias = bool(ov.get("o_proj_bias", False))
        raw_sw = ov.get("sliding_window")
        self.sliding_window: int | None = int(raw_sw) if raw_sw is not None else None
        raw_lt = ov.get("layer_types")
        self.layer_types: list[str] | None = (
            [str(lt) for lt in raw_lt] if isinstance(raw_lt, list) else None
        )
        raw_rope_scaling = ov.get("rope_scaling")
        self.rope_scaling: dict[str, Any] | None = (
            dict(raw_rope_scaling) if isinstance(raw_rope_scaling, Mapping) and raw_rope_scaling else None
        )
        self.max_seq_len = int(ov.get("max_seq_len", max(int(pack.seq_len), 2048)))
        self.tie_embeddings = bool(ov.get("tie_embeddings", m.tie_embeddings))
        self.z_loss_weight = float(m.z_loss_weight)
        self.init_scheme = str(m.init_scheme)
        self.compute_dtype = torch.bfloat16 if p.compute_dtype == "bfloat16" else torch.float32
        self.grad_checkpointing = (
            "selective" if p.grad_checkpointing == "auto" else str(p.grad_checkpointing)
        )

        # Looped Transformer configuration (recurrent middle core)
        self.loop_count = max(1, int(ov.get("loop_count", m.loop_count)))
        raw_loop_start = ov.get("loop_start_layer", m.loop_start_layer)
        raw_loop_end = ov.get("loop_end_layer", m.loop_end_layer)
        self.loop_start_layer: int | None = None if raw_loop_start is None else int(raw_loop_start)
        self.loop_end_layer: int | None = None if raw_loop_end is None else int(raw_loop_end)
        self.loop_gate = bool(ov.get("loop_gate", m.loop_gate))
        self.loop_step_embedding = bool(ov.get("loop_step_embedding", m.loop_step_embedding))
        if self.loop_count > 1:
            default_start = 1 if self.n_layers >= 3 else 0
            default_end = self.n_layers - 1 if self.n_layers >= 3 else self.n_layers
            self.loop_start = (
                default_start if self.loop_start_layer is None else self.loop_start_layer
            )
            self.loop_end = default_end if self.loop_end_layer is None else self.loop_end_layer
            if not (0 <= self.loop_start < self.loop_end <= self.n_layers):
                raise ValueError(
                    f"Invalid loop layer span [{self.loop_start}, {self.loop_end}) for n_layers={self.n_layers}"
                )
        else:
            self.loop_start = 0
            self.loop_end = 0

        # Multi-Token Prediction (DeepSeek-V3 style sequential MTP modules)
        self.mtp_num_predict = max(1, int(ov.get("mtp_num_predict", m.mtp_num_predict)))
        self.mtp_loss_weight = float(ov.get("mtp_loss_weight", m.mtp_loss_weight))

        from contextlib import nullcontext

        from fit.modeling.hf_backbones import HybridFactory

        self.native_mtp_loaded = False
        self.script_gate = None
        self.static_dense_loss = False
        hybrid = HybridFactory(ov["hybrid_text"]) if "hybrid_text" in ov else None
        with torch.device("meta") if defer_base_init else nullcontext():
            self.embed_tokens = nn.Embedding(self.vocab_size, self.d_model)
        self.pos_emb: RotaryEmbedding = POS_EMB_REGISTRY.create(
            m.pos_emb,
            head_dim=self.head_dim,
            rope_theta=self.rope_theta,
            max_seq_len=int(pack.seq_len) if ov else max(self.max_seq_len, int(pack.seq_len)),
        )
        if self.rope_scaling is not None:
            self.pos_emb.configure_hf_rope_scaling(
                self.rope_scaling, max_seq_len=self.max_seq_len
            )

        def _layer_sliding_window(layer_idx: int) -> int | None:
            if self.sliding_window is None:
                return None
            if self.layer_types is not None and layer_idx < len(self.layer_types):
                return (
                    self.sliding_window
                    if self.layer_types[layer_idx] == "sliding_attention"
                    else None
                )
            return self.sliding_window

        with torch.device("meta") if defer_base_init else nullcontext():
            self.layers = nn.ModuleList(
                [
                    hybrid.layer(i)
                    if hybrid
                    else TransformerBlock(
                        d_model=self.d_model,
                        n_heads=self.n_heads,
                        n_kv_heads=self.n_kv_heads,
                        head_dim=self.head_dim,
                        mlp_hidden_dim=self.mlp_hidden_dim,
                        mlp_type=m.mlp_type,
                        norm_type=m.norm_type,
                        norm_eps=self.norm_eps,
                        norm_placement=m.norm_placement,
                        qk_norm=self.qk_norm,
                        attention_bias=self.attention_bias,
                        o_proj_bias=self.o_proj_bias,
                        sliding_window=_layer_sliding_window(i),
                        doc_boundary_mask=bool(pack.doc_boundary_mask),
                    )
                    for i in range(self.n_layers)
                ]
            )

        if self.loop_count > 1 and self.loop_step_embedding:
            self.loop_step_embed: nn.Parameter | None = nn.Parameter(
                torch.zeros(self.loop_count - 1, self.d_model)
            )
        else:
            self.loop_step_embed = None

        if self.loop_count > 1 and self.loop_gate:
            self.loop_gates: nn.Parameter | None = nn.Parameter(torch.zeros(self.loop_count - 1))
        else:
            self.loop_gates = None

        from fit.core.registry import NORM_REGISTRY

        self.final_norm = (
            hybrid.norm()
            if hybrid
            else NORM_REGISTRY.create(m.norm_type, dim=self.d_model, eps=self.norm_eps)
        )
        if self.tie_embeddings:
            self.lm_head: nn.Linear | None = None
        else:
            self.lm_head = nn.Linear(
                self.d_model,
                self.vocab_size,
                bias=False,
                device="meta" if defer_base_init else None,
            )

        self.mtp_heads = nn.ModuleList(
            [
                MTPModule(
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    n_kv_heads=self.n_kv_heads,
                    head_dim=self.head_dim,
                    mlp_hidden_dim=self.mlp_hidden_dim,
                    mlp_type=m.mlp_type,
                    norm_type=m.norm_type,
                    norm_eps=self.norm_eps,
                    norm_placement=m.norm_placement,
                    qk_norm=self.qk_norm,
                    attention_bias=self.attention_bias,
                    o_proj_bias=self.o_proj_bias,
                    doc_boundary_mask=bool(pack.doc_boundary_mask),
                )
                for _ in range(max(0, self.mtp_num_predict - 1))
            ]
        )

        self._init_weights()
        if hybrid:
            for head in self.mtp_heads:
                hybrid.adapt_head(head)

    @property
    def lm_head_weight(self) -> torch.Tensor:
        return self.embed_tokens.weight if self.lm_head is None else self.lm_head.weight

    def _init_weights(self) -> None:
        base_std = 0.02
        width_scale = math.sqrt(self.d_model / 960.0) if self.init_scheme == "mup" else 1.0
        hidden_std = base_std / max(width_scale, 1e-6)
        if self.init_scheme in ("depth_scaled", "mup"):
            resid_std = hidden_std / math.sqrt(2.0 * max(self.n_layers, 1))
        else:
            resid_std = base_std / math.sqrt(2.0 * max(self.n_layers, 1))

        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=base_std)
        if self.lm_head is not None:
            head_std = (
                base_std / max(self.d_model / 960.0, 1e-6)
                if self.init_scheme == "mup"
                else base_std
            )
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=head_std)

        def _init_block(block: TransformerBlock) -> None:
            nn.init.normal_(block.attn.q_proj.weight, mean=0.0, std=hidden_std)
            nn.init.normal_(block.attn.k_proj.weight, mean=0.0, std=hidden_std)
            nn.init.normal_(block.attn.v_proj.weight, mean=0.0, std=hidden_std)
            if block.attn.q_proj.bias is not None:
                nn.init.zeros_(block.attn.q_proj.bias)
            if block.attn.k_proj.bias is not None:
                nn.init.zeros_(block.attn.k_proj.bias)
            if block.attn.v_proj.bias is not None:
                nn.init.zeros_(block.attn.v_proj.bias)
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=resid_std)
            if block.attn.o_proj.bias is not None:
                nn.init.zeros_(block.attn.o_proj.bias)
            if hasattr(block.mlp, "gate_proj"):
                nn.init.normal_(block.mlp.gate_proj.weight, mean=0.0, std=hidden_std)
            nn.init.normal_(block.mlp.up_proj.weight, mean=0.0, std=hidden_std)
            nn.init.normal_(block.mlp.down_proj.weight, mean=0.0, std=resid_std)

        for block in self.layers:
            if not hasattr(block, "decoder"):
                _init_block(block)

        if self.loop_step_embed is not None:
            nn.init.zeros_(self.loop_step_embed)
        if self.loop_gates is not None:
            nn.init.zeros_(self.loop_gates)

        for head in self.mtp_heads:
            assert isinstance(head, MTPModule)
            nn.init.normal_(head.proj.weight, mean=0.0, std=hidden_std)
            _init_block(head.block)

    @torch.no_grad()
    def init_mtp_from_backbone(self) -> int:
        """Warm-start MTP modules from the backbone's final Transformer block and norm.

        Supports standard ``nn.Linear`` layers as well as NF4-quantized layers (by
        dequantizing weights into BF16/FP32 for the MTP head). Returns the number of
        initialized MTP heads.
        """
        new_heads = list(self.mtp_heads)[int(self.native_mtp_loaded) :]
        if not new_heads or not self.layers:
            return 0
        last_block = self.layers[-1]
        # Build a clean dequantized state_dict of the last TransformerBlock
        last_sd: dict[str, torch.Tensor] = {}
        for mod_name, mod in last_block.named_modules():
            if hasattr(mod, "dequantize") and callable(mod.dequantize):
                w = mod.dequantize()
                last_sd[f"{mod_name}.weight"] = w
                b = getattr(mod, "bias", None)
                if b is not None:
                    last_sd[f"{mod_name}.bias"] = b
            elif isinstance(mod, nn.Linear):
                last_sd[f"{mod_name}.weight"] = mod.weight.detach()
                if mod.bias is not None:
                    last_sd[f"{mod_name}.bias"] = mod.bias.detach()
        for k, v in last_block.state_dict().items():
            if k not in last_sd:
                last_sd[k] = v

        fn_sd = self.final_norm.state_dict()
        eye = torch.eye(self.d_model, dtype=torch.float32)
        count = 0
        for head in new_heads:
            assert isinstance(head, MTPModule)
            # Load matching tensors by shape/key (works even if last_block had NF4 buffers)
            target_sd = head.block.state_dict()
            filtered_sd = {
                k: v.to(device=target_sd[k].device, dtype=target_sd[k].dtype)
                for k, v in last_sd.items()
                if k in target_sd and tuple(v.shape) == tuple(target_sd[k].shape)
            }
            if filtered_sd:
                head.block.load_state_dict(filtered_sd, strict=False)
            try:
                head.final_norm.load_state_dict(fn_sd, strict=True)
                head.norm_h.load_state_dict(fn_sd, strict=True)
            except RuntimeError:
                pass
            # Blend hidden state and next-token embedding smoothly at initialization
            dev = head.proj.weight.device
            dt = head.proj.weight.dtype
            eye_dev = eye.to(device=dev, dtype=torch.float32)
            noise = (
                torch.randn((self.d_model, 2 * self.d_model), device=dev, dtype=torch.float32)
                * 0.005
            )
            init_w = torch.cat([0.5 * eye_dev, 0.5 * eye_dev], dim=1) + noise
            head.proj.weight.copy_(init_w.to(dtype=dt))
            count += 1
        return count

    def arch_summary(self) -> dict[str, Any]:
        """Return active Looped Transformer & MTP architecture metadata."""
        return {
            "loop_count": self.loop_count,
            "loop_start_layer": self.loop_start if self.loop_count > 1 else None,
            "loop_end_layer": self.loop_end if self.loop_count > 1 else None,
            "loop_gate": self.loop_gate,
            "loop_step_embedding": self.loop_step_embedding,
            "mtp_num_predict": self.mtp_num_predict,
            "mtp_loss_weight": self.mtp_loss_weight,
        }

    def to_compute_dtype(self) -> DecoderOnlyLM:
        """Cast module parameters explicitly to `compute_dtype`, preserving float32 RoPE buffers."""
        self.to(dtype=self.compute_dtype)
        # Keep RotaryEmbedding inv_freq and caches strictly in float32
        self.pos_emb.inv_freq = self.pos_emb.inv_freq.float()
        self.pos_emb._cos_cache = self.pos_emb._cos_cache.float()
        self.pos_emb._sin_cache = self.pos_emb._sin_cache.float()
        return self

    def _should_checkpoint_layer(self, layer_idx: int) -> bool:
        if not self.training or not torch.is_grad_enabled():
            return False
        if self.grad_checkpointing == "full":
            return True
        if self.grad_checkpointing == "selective":
            return (layer_idx % 2) == 0
        return False

    @property
    def supports_kv_cache(self) -> bool:
        """Return True when every trunk layer is a standard TransformerBlock supporting KV cache."""
        return all(
            isinstance(blk, TransformerBlock)
            and not hasattr(blk, "decoder")
            and hasattr(blk, "attn")
            for blk in self.layers
        )

    def _run_block(
        self,
        idx: int,
        block: TransformerBlock,
        h: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None,
        positions: torch.Tensor | None,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        force_eager: bool,
        capture_diagnostics: bool,
        track_max_logits: bool,
    ) -> tuple[
        torch.Tensor,
        BlockDiagnostics | None,
        torch.Tensor | None,
        tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        use_ckpt = (
            self._should_checkpoint_layer(idx)
            and not capture_diagnostics
            and not force_eager
            and not use_cache
            and past_key_value is None
        )
        if use_ckpt:
            if track_max_logits:

                def _ckpt_fn(
                    x_in: torch.Tensor,
                    blk: TransformerBlock = block,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    out_t, diag_t = blk(
                        x_in,
                        self.pos_emb,
                        doc_ids=doc_ids,
                        positions=positions,
                        force_eager=False,
                        capture_diagnostics=False,
                        track_max_logits=True,
                    )
                    assert diag_t is not None and diag_t.attn_max_logit is not None
                    return out_t, diag_t.attn_max_logit.detach()

                h_out, max_l = checkpoint(_ckpt_fn, h, use_reentrant=False)
                return h_out, None, max_l, None

            def _ckpt_plain(
                x_in: torch.Tensor,
                blk: TransformerBlock = block,
            ) -> torch.Tensor:
                out_t, _ = blk(
                    x_in,
                    self.pos_emb,
                    doc_ids=doc_ids,
                    positions=positions,
                    force_eager=False,
                    capture_diagnostics=False,
                    track_max_logits=False,
                )
                return out_t

            h_out = checkpoint(_ckpt_plain, h, use_reentrant=False)
            return h_out, None, None, None

        if use_cache:
            h_out, diag, present_kv = block(
                h,
                self.pos_emb,
                doc_ids=doc_ids,
                positions=positions,
                past_key_value=past_key_value,
                use_cache=True,
                force_eager=force_eager,
                capture_diagnostics=capture_diagnostics,
                track_max_logits=track_max_logits,
            )
        else:
            h_out, diag = block(
                h,
                self.pos_emb,
                doc_ids=doc_ids,
                positions=positions,
                past_key_value=past_key_value,
                use_cache=False,
                force_eager=force_eager,
                capture_diagnostics=capture_diagnostics,
                track_max_logits=track_max_logits,
            )
            present_kv = None
        max_l = (
            diag.attn_max_logit.detach()
            if (diag is not None and track_max_logits and diag.attn_max_logit is not None)
            else None
        )
        return h_out, (diag if capture_diagnostics else None), max_l, present_kv

    def _compute_linear_ce(
        self,
        hidden: torch.Tensor,
        head_weight: torch.Tensor,
        targets: torch.Tensor,
        *,
        z_loss_weight: float,
        ignore_index: int,
        return_per_token_loss: bool,
        force_eager: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if self.static_dense_loss:
            # Hybrid runners use static, unpadded rows with no masked targets.
            # Avoid scalar reads and variable-size boolean indexing on XLA.
            logits = F.linear(hidden, head_weight).float()
            ce = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
            zero = ce.new_zeros(())
            z = torch.logsumexp(logits, -1).square().mean() if z_loss_weight else zero
            return ce + z_loss_weight * z, ce, z, zero, None
        if self.script_gate is not None:
            return chunked_pytorch_linear_cross_entropy(
                hidden,
                head_weight,
                targets,
                z_loss_weight=z_loss_weight,
                ignore_index=ignore_index,
                chunk_size=128,
                script_gate=self.script_gate,
                return_per_token_loss=return_per_token_loss,
            )
        effective_eager = force_eager or self.cfg.precision_and_kernels.force_eager_parity
        if self.kernel_dispatch is not None and not effective_eager:
            return self.kernel_dispatch.linear_cross_entropy(
                hidden,
                head_weight,
                targets,
                z_loss_weight=z_loss_weight,
                ignore_index=ignore_index,
                return_per_token_loss=return_per_token_loss,
            )
        if (
            effective_eager
            or self.cfg.precision_and_kernels.fused_kernels.fused_linear_ce == "eager"
        ):
            return eager_linear_cross_entropy(
                hidden,
                head_weight,
                targets,
                z_loss_weight=z_loss_weight,
                ignore_index=ignore_index,
                return_per_token_loss=return_per_token_loss,
            )
        return chunked_pytorch_linear_cross_entropy(
            hidden,
            head_weight,
            targets,
            z_loss_weight=z_loss_weight,
            ignore_index=ignore_index,
            return_per_token_loss=return_per_token_loss,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        ignore_index: int = -100,
        compute_loss: bool = True,
        return_logits: bool = False,
        return_per_token_loss: bool = False,
        capture_diagnostics: bool = False,
        force_eager: bool = False,
        track_max_logits: bool = False,
        override_loop_count: int | None = None,
        last_logit_only: bool = False,
        logit_positions: torch.Tensor | None = None,
        past_key_values: Sequence[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        return_hidden: bool = False,
    ) -> ModelOutput:
        if (use_cache or past_key_values is not None) and not self.supports_kv_cache:
            raise ValueError("KV-cache decoding is not supported for this hybrid backbone.")

        h = self.embed_tokens(input_ids)
        if h.dtype != self.compute_dtype:
            h = h.to(dtype=self.compute_dtype)

        layer_diagnostics: list[BlockDiagnostics] = []
        attn_max_logits: list[torch.Tensor] = []
        present_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        slot = 0

        eff_loops = (
            self.loop_count if override_loop_count is None else max(1, int(override_loop_count))
        )

        if eff_loops <= 1:
            expected_slots = len(self.layers)
            if past_key_values is not None and len(past_key_values) != expected_slots:
                raise ValueError(
                    f"Expected {expected_slots} KV cache slots, got {len(past_key_values)}"
                )
            for idx, block in enumerate(self.layers):
                assert isinstance(block, TransformerBlock)
                pkv = past_key_values[slot] if past_key_values is not None else None
                h, diag, max_l, present_kv = self._run_block(
                    idx,
                    block,
                    h,
                    doc_ids=doc_ids,
                    positions=positions,
                    past_key_value=pkv,
                    use_cache=use_cache,
                    force_eager=force_eager,
                    capture_diagnostics=capture_diagnostics,
                    track_max_logits=track_max_logits,
                )
                slot += 1
                if present_kv is not None:
                    present_kvs.append(present_kv)
                if diag is not None:
                    layer_diagnostics.append(diag)
                if max_l is not None:
                    attn_max_logits.append(max_l)
        else:
            l_start = self.loop_start if self.loop_count > 1 else (1 if self.n_layers >= 3 else 0)
            l_end = (
                self.loop_end
                if self.loop_count > 1
                else (self.n_layers - 1 if self.n_layers >= 3 else self.n_layers)
            )
            expected_slots = l_start + eff_loops * (l_end - l_start) + (self.n_layers - l_end)
            if past_key_values is not None and len(past_key_values) != expected_slots:
                raise ValueError(
                    f"Expected {expected_slots} KV cache slots for looped pass, got {len(past_key_values)}"
                )
            layer_max_by_idx: dict[int, torch.Tensor] = {}

            # 1. Prelude layers (executed once)
            for idx in range(l_start):
                block = self.layers[idx]
                assert isinstance(block, TransformerBlock)
                pkv = past_key_values[slot] if past_key_values is not None else None
                h, diag, max_l, present_kv = self._run_block(
                    idx,
                    block,
                    h,
                    doc_ids=doc_ids,
                    positions=positions,
                    past_key_value=pkv,
                    use_cache=use_cache,
                    force_eager=force_eager,
                    capture_diagnostics=capture_diagnostics,
                    track_max_logits=track_max_logits,
                )
                slot += 1
                if present_kv is not None:
                    present_kvs.append(present_kv)
                if diag is not None:
                    layer_diagnostics.append(diag)
                if max_l is not None:
                    layer_max_by_idx[idx] = max_l

            # 2. Recurrent core layers (executed eff_loops times)
            for loop_idx in range(eff_loops):
                h_prev = h
                if loop_idx > 0 and self.loop_step_embed is not None:
                    emb_idx = min(loop_idx - 1, self.loop_step_embed.shape[0] - 1)
                    h = h + self.loop_step_embed[emb_idx].to(dtype=h.dtype)

                for idx in range(l_start, l_end):
                    block = self.layers[idx]
                    assert isinstance(block, TransformerBlock)
                    pkv = past_key_values[slot] if past_key_values is not None else None
                    h, diag, max_l, present_kv = self._run_block(
                        idx,
                        block,
                        h,
                        doc_ids=doc_ids,
                        positions=positions,
                        past_key_value=pkv,
                        use_cache=use_cache,
                        force_eager=force_eager,
                        capture_diagnostics=(capture_diagnostics and loop_idx == 0),
                        track_max_logits=track_max_logits,
                    )
                    slot += 1
                    if present_kv is not None:
                        present_kvs.append(present_kv)
                    if diag is not None:
                        layer_diagnostics.append(diag)
                    if max_l is not None:
                        prev_m = layer_max_by_idx.get(idx)
                        layer_max_by_idx[idx] = (
                            max_l if prev_m is None else torch.maximum(prev_m, max_l)
                        )

                if loop_idx > 0 and self.loop_gates is not None:
                    gate_idx = min(loop_idx - 1, self.loop_gates.shape[0] - 1)
                    gate = torch.tanh(self.loop_gates[gate_idx]).to(dtype=h.dtype)
                    h = h_prev + gate * (h - h_prev)

            # 3. Coda layers (executed once)
            for idx in range(l_end, self.n_layers):
                block = self.layers[idx]
                assert isinstance(block, TransformerBlock)
                pkv = past_key_values[slot] if past_key_values is not None else None
                h, diag, max_l, present_kv = self._run_block(
                    idx,
                    block,
                    h,
                    doc_ids=doc_ids,
                    positions=positions,
                    past_key_value=pkv,
                    use_cache=use_cache,
                    force_eager=force_eager,
                    capture_diagnostics=capture_diagnostics,
                    track_max_logits=track_max_logits,
                )
                slot += 1
                if present_kv is not None:
                    present_kvs.append(present_kv)
                if diag is not None:
                    layer_diagnostics.append(diag)
                if max_l is not None:
                    layer_max_by_idx[idx] = max_l

            if track_max_logits and layer_max_by_idx:
                attn_max_logits = [
                    layer_max_by_idx[i] for i in range(self.n_layers) if i in layer_max_by_idx
                ]

        h_trunk = h
        h = self.final_norm(h_trunk)
        head_weight = self.lm_head_weight
        if head_weight.dtype != h.dtype:
            head_weight = head_weight.to(dtype=h.dtype)

        logits_out: torch.Tensor | None = None
        if return_logits:
            if logit_positions is not None:
                # Score the final real token of each right-padded prompt
                # without materializing [batch, sequence, vocabulary].
                if last_logit_only or logit_positions.shape != (h.size(0),):
                    raise ValueError("Specify one logit position per row instead of last_logit_only")
                projected = h[torch.arange(h.size(0), device=h.device), logit_positions][:, None]
            else:
                projected = h[:, -1:] if last_logit_only else h
            logits_out = F.linear(projected, head_weight).float()
            if self.script_gate is not None:
                logits_out = self.script_gate(projected, logits_out)

        loss = ce_loss = z_loss = mtp_loss = log_z_mean = per_tok = None
        if targets is not None and compute_loss:
            loss, ce_loss, z_loss, log_z_mean, per_tok = self._compute_linear_ce(
                h,
                head_weight,
                targets,
                z_loss_weight=self.z_loss_weight,
                ignore_index=ignore_index,
                return_per_token_loss=return_per_token_loss,
                force_eager=force_eager,
            )

            # Sequential Multi-Token Prediction (MTP) heads predicting t+2 .. t+mtp_num_predict
            if self.mtp_heads and self.mtp_loss_weight > 0 and self.training:
                seq_len = input_ids.shape[1]
                h_curr = h_trunk
                mtp_losses: list[torch.Tensor] = []
                for depth_idx, mtp_mod in enumerate(self.mtp_heads):
                    assert isinstance(mtp_mod, MTPModule)
                    k = depth_idx + 1
                    if seq_len <= k:
                        break
                    h_prev_k = h_curr[:, :-1, :]
                    next_tok_k = input_ids[:, k:]
                    next_emb_k = self.embed_tokens(next_tok_k)
                    if next_emb_k.dtype != h_prev_k.dtype:
                        next_emb_k = next_emb_k.to(dtype=h_prev_k.dtype)

                    mtp_targets_k = targets[:, k:]
                    mtp_doc_k: torch.Tensor | None = None
                    if doc_ids is not None:
                        same_doc = (doc_ids[:, : seq_len - k] == doc_ids[:, k:]) & (
                            doc_ids[:, k:] >= 0
                        )
                        mtp_targets_k = torch.where(
                            same_doc,
                            mtp_targets_k,
                            torch.full_like(mtp_targets_k, ignore_index),
                        )
                        # An invalid boundary query must never become a key/value
                        # for valid examples from the following document.
                        mtp_doc_k = doc_ids[:, k:].masked_fill(~same_doc, -1)
                        h_prev_k = h_prev_k.masked_fill(~same_doc.unsqueeze(-1), 0)
                    mtp_pos_k = positions[:, k:] if positions is not None else None

                    use_mtp_ckpt = (
                        self.training
                        and torch.is_grad_enabled()
                        and self.grad_checkpointing in ("full", "selective")
                        and not force_eager
                    )
                    if use_mtp_ckpt:

                        def _mtp_ckpt(
                            hp: torch.Tensor,
                            ne: torch.Tensor,
                            mod: MTPModule = mtp_mod,
                            d_ids: torch.Tensor | None = mtp_doc_k,
                            pos_k: torch.Tensor | None = mtp_pos_k,
                        ) -> tuple[torch.Tensor, torch.Tensor]:
                            return mod(
                                hp,
                                ne,
                                self.pos_emb,
                                doc_ids=d_ids,
                                positions=pos_k,
                                force_eager=False,
                            )

                        h_curr, h_norm_k = checkpoint(
                            _mtp_ckpt, h_prev_k, next_emb_k, use_reentrant=False
                        )
                    else:
                        h_curr, h_norm_k = mtp_mod(
                            h_prev_k,
                            next_emb_k,
                            self.pos_emb,
                            doc_ids=mtp_doc_k,
                            positions=mtp_pos_k,
                            force_eager=force_eager,
                        )

                    if self.static_dense_loss or bool((mtp_targets_k != ignore_index).any().item()):
                        _tot_k, ce_k, _z_k, _lz_k, _pt_k = self._compute_linear_ce(
                            h_norm_k,
                            head_weight,
                            mtp_targets_k,
                            z_loss_weight=0.0,
                            ignore_index=ignore_index,
                            return_per_token_loss=False,
                            force_eager=force_eager,
                        )
                        mtp_losses.append(ce_k)

                if mtp_losses:
                    mtp_loss = torch.stack(mtp_losses).mean()
                    loss = loss + float(self.mtp_loss_weight) * mtp_loss

        return ModelOutput(
            loss=loss,
            ce_loss=ce_loss,
            z_loss=z_loss,
            mtp_loss=mtp_loss,
            log_z_mean=log_z_mean,
            logits=logits_out,
            per_token_loss=per_tok,
            layer_diagnostics=layer_diagnostics,
            attn_max_logits=attn_max_logits,
            past_key_values=tuple(present_kvs) if use_cache else None,
            hidden_states=h_trunk if return_hidden else None,
        )

    @torch.no_grad()
    def predict_mtp_tokens(
        self,
        input_ids: torch.Tensor,
        *,
        override_loop_count: int | None = None,
    ) -> list[torch.Tensor]:
        """Predict greedy next tokens `[t+1, t+2, ..., t+mtp_num_predict]` from the final position."""
        was_training = self.training
        self.eval()
        try:
            h = self.embed_tokens(input_ids)
            if h.dtype != self.compute_dtype:
                h = h.to(dtype=self.compute_dtype)
            eff_loops = (
                self.loop_count if override_loop_count is None else max(1, int(override_loop_count))
            )
            if eff_loops <= 1:
                for block in self.layers:
                    assert isinstance(block, TransformerBlock)
                    h, _ = block(h, self.pos_emb)
            else:
                l_start = (
                    self.loop_start if self.loop_count > 1 else (1 if self.n_layers >= 3 else 0)
                )
                l_end = (
                    self.loop_end
                    if self.loop_count > 1
                    else (self.n_layers - 1 if self.n_layers >= 3 else self.n_layers)
                )
                for idx in range(l_start):
                    h, _ = self.layers[idx](h, self.pos_emb)
                for loop_idx in range(eff_loops):
                    h_prev = h
                    if loop_idx > 0 and self.loop_step_embed is not None:
                        emb_idx = min(loop_idx - 1, self.loop_step_embed.shape[0] - 1)
                        h = h + self.loop_step_embed[emb_idx].to(dtype=h.dtype)
                    for idx in range(l_start, l_end):
                        h, _ = self.layers[idx](h, self.pos_emb)
                    if loop_idx > 0 and self.loop_gates is not None:
                        gate_idx = min(loop_idx - 1, self.loop_gates.shape[0] - 1)
                        h = h_prev + torch.tanh(self.loop_gates[gate_idx]).to(dtype=h.dtype) * (
                            h - h_prev
                        )
                for idx in range(l_end, self.n_layers):
                    h, _ = self.layers[idx](h, self.pos_emb)

            head_weight = self.lm_head_weight
            if head_weight.dtype != h.dtype:
                head_weight = head_weight.to(dtype=h.dtype)

            final = self.final_norm(h[:, -1:])
            logits_0 = F.linear(final, head_weight).float()
            if self.script_gate is not None:
                logits_0 = self.script_gate(final, logits_0)
            tok_curr = torch.argmax(logits_0[:, -1, :], dim=-1, keepdim=True)
            preds = [tok_curr]

            # Keep the full causal history of each auxiliary attention block,
            # matching the shifted sequences used in teacher-forced training.
            h_curr = h
            context = input_ids
            for depth_idx, mtp_mod in enumerate(self.mtp_heads):
                context = torch.cat((context[:, 1:], tok_curr), dim=1)
                next_emb = self.embed_tokens(context).to(h_curr.dtype)
                positions = torch.arange(
                    depth_idx + 1, depth_idx + 1 + context.shape[1], device=context.device
                ).expand_as(context)
                h_curr, h_norm_k = mtp_mod(h_curr, next_emb, self.pos_emb, positions=positions)
                final = h_norm_k[:, -1:]
                logits_k = F.linear(final, head_weight).float()
                if self.script_gate is not None:
                    logits_k = self.script_gate(final, logits_k)
                tok_curr = torch.argmax(logits_k[:, -1, :], dim=-1, keepdim=True)
                preds.append(tok_curr)
            return preds
        finally:
            if was_training:
                self.train()

    @staticmethod
    def _apply_repetition_penalty(
        logits: torch.Tensor, tokens: torch.Tensor, repetition_penalty: float
    ) -> torch.Tensor:
        if repetition_penalty == 1.0:
            return logits
        out = logits.clone()
        for b in range(out.shape[0]):
            seen = torch.unique(tokens[b])
            scores = out[b, seen]
            out[b, seen] = torch.where(
                scores < 0, scores * repetition_penalty, scores / repetition_penalty
            )
        return out

    @staticmethod
    def _compute_filtered_probs(
        logits: torch.Tensor,
        *,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
    ) -> torch.Tensor:
        scaled = logits / float(temperature)
        if top_k > 0 and top_k < scaled.shape[-1]:
            kth_vals = torch.topk(scaled, top_k, dim=-1).values[:, -1:]
            scaled = scaled.masked_fill(scaled < kth_vals, float("-inf"))
        if min_p > 0.0:
            probs_tmp = F.softmax(scaled, dim=-1)
            max_p = probs_tmp.max(dim=-1, keepdim=True).values
            scaled = scaled.masked_fill(probs_tmp < (min_p * max_p), float("-inf"))
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
            sorted_probs = F.softmax(sorted_logits, dim=-1)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            remove = cum_probs > top_p
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            scaled = torch.zeros_like(scaled).scatter_(-1, sorted_indices, sorted_logits)
        return F.softmax(scaled, dim=-1)

    @staticmethod
    def _record_token_stat(
        chosen_id: int,
        raw_probs: torch.Tensor,
        raw_log_probs: torch.Tensor,
        top_logprobs: int,
    ) -> dict[str, Any]:
        p_row = raw_probs[0]
        lp_row = raw_log_probs[0]
        ent = float(-(p_row * torch.log(p_row.clamp_min(1e-12))).sum().item())
        k_count = min(max(1, int(top_logprobs)), p_row.shape[0])
        top_vals, top_ids = torch.topk(p_row, k_count)
        top_items = [
            {
                "token_id": int(tid.item()),
                "prob": float(val.item()),
                "logprob": float(lp_row[tid].item()),
            }
            for tid, val in zip(top_ids, top_vals, strict=True)
        ]
        return {
            "token_id": chosen_id,
            "prob": float(p_row[chosen_id].item()),
            "logprob": float(lp_row[chosen_id].item()),
            "entropy": ent,
            "top_k": top_items,
        }

    @staticmethod
    def _truncate_kv_cache(
        past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None,
        keep_len: int,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...] | None:
        if past_key_values is None:
            return None
        return tuple((k[:, :, :keep_len, :], v[:, :, :keep_len, :]) for k, v in past_key_values)

    @torch.no_grad()
    def generate_with_telemetry(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        eos_token_id: int | None = None,
        seed: int | None = None,
        return_token_probs: bool = False,
        top_logprobs: int = 5,
        override_loop_count: int | None = None,
        use_cache: bool = True,
        force_eager: bool = False,
        use_mtp: bool = False,
        mtp_steps: int = 1,
    ) -> tuple[torch.Tensor, list[dict[str, Any]], dict[str, Any]]:
        """Autoregressive or MTP-speculative generation with exact timing, VRAM, and MTP telemetry."""
        was_training = self.training
        self.eval()
        generator = None
        if seed is not None:
            generator = torch.Generator(device=input_ids.device)
            generator.manual_seed(int(seed))

        is_cuda = input_ids.device.type == "cuda" and torch.cuda.is_available()
        if is_cuda:
            torch.cuda.synchronize(input_ids.device)
            try:
                torch.cuda.reset_peak_memory_stats(input_ids.device)
            except RuntimeError:
                pass

        t_start = time.perf_counter()
        ttft_ms: float | None = None
        tokens = input_ids.clone()
        prompt_len = int(input_ids.shape[1])
        max_ctx = int(self.cfg.data.packing.seq_len)
        token_stats: list[dict[str, Any]] = []
        effective_use_cache = bool(use_cache and self.supports_kv_cache)
        past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None
        cached_len = 0

        req_mtp_steps = max(1, int(mtp_steps))
        mtp_active = False
        mtp_accepted_tokens = 0
        mtp_total_drafts = 0
        mtp_note: str | None = None

        can_run_mtp = bool(
            use_mtp
            and len(self.mtp_heads) > 0
            and int(tokens.shape[0]) == 1
            and int(max_new_tokens) > 1
        )
        if use_mtp and not can_run_mtp:
            if len(self.mtp_heads) == 0:
                mtp_note = (
                    "Selected checkpoint has no loaded MTP head weights; "
                    "ran standard autoregressive decoding."
                )
            elif int(tokens.shape[0]) != 1:
                mtp_note = (
                    "MTP speculative decoding requires batch_size=1; "
                    "ran standard autoregressive decoding."
                )
            else:
                mtp_note = "max_new_tokens <= 1; ran standard single-token decode."

        def _sample_step(
            raw_logits: torch.Tensor, prefix_tokens: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
            logits = self._apply_repetition_penalty(
                raw_logits.float(), prefix_tokens, float(repetition_penalty)
            )
            raw_probs = F.softmax(logits, dim=-1)
            raw_log_probs = F.log_softmax(logits, dim=-1)
            if temperature <= 0.0:
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)
                return next_tok, None, raw_probs, raw_log_probs
            sample_probs = self._compute_filtered_probs(
                logits,
                temperature=float(temperature),
                top_p=float(top_p),
                top_k=int(top_k),
                min_p=float(min_p),
            )
            next_tok = torch.multinomial(sample_probs, num_samples=1, generator=generator)
            return next_tok, sample_probs, raw_probs, raw_log_probs

        try:
            if can_run_mtp:
                mtp_active = True
                k_draft_max = min(req_mtp_steps, len(self.mtp_heads))
                if req_mtp_steps > len(self.mtp_heads):
                    mtp_note = (
                        f"Requested {req_mtp_steps} draft steps, clamped to "
                        f"{k_draft_max} available MTP head(s)."
                    )
                else:
                    mtp_note = f"MTP speculative verification active ({k_draft_max} draft step(s))."

                head_weight = self.lm_head_weight
                if head_weight.dtype != self.compute_dtype:
                    head_weight = head_weight.to(dtype=self.compute_dtype)

                # Step 0: prefill to obtain trunk hidden states + first verified token
                ctx = tokens[:, -max_ctx:] if tokens.shape[1] > max_ctx else tokens
                out = self.forward(
                    ctx,
                    compute_loss=False,
                    return_logits=True,
                    return_hidden=True,
                    force_eager=force_eager,
                    override_loop_count=override_loop_count,
                    last_logit_only=True,
                    past_key_values=None,
                    use_cache=effective_use_cache,
                )
                assert out.logits is not None and out.hidden_states is not None
                past_key_values = out.past_key_values if effective_use_cache else None
                cached_len = int(ctx.shape[1]) if effective_use_cache else 0
                h_history = out.hidden_states  # [1, len(ctx), D]

                first_tok, _, raw_p, raw_lp = _sample_step(out.logits[:, -1, :], tokens)
                if is_cuda:
                    torch.cuda.synchronize(input_ids.device)
                ttft_ms = (time.perf_counter() - t_start) * 1000.0

                if return_token_probs:
                    token_stats.append(
                        self._record_token_stat(
                            int(first_tok[0, 0].item()), raw_p, raw_lp, top_logprobs
                        )
                    )
                tokens = torch.cat([tokens, first_tok], dim=1)
                generated = 1

                hit_eos = eos_token_id is not None and int(first_tok[0, 0].item()) == eos_token_id
                while not hit_eos and generated < max_new_tokens:
                    rem = max_new_tokens - generated
                    k_draft = min(k_draft_max, rem)

                    # Align h_history with tokens[:, :-1] within max_ctx window
                    if h_history.shape[1] > max_ctx:
                        h_history = h_history[:, -max_ctx:, :]
                    win_len = int(h_history.shape[1])
                    next_ctx = tokens[:, -win_len:]

                    # Draft up to k_draft tokens sequentially with MTP heads
                    draft_tokens: list[torch.Tensor] = []
                    draft_probs_list: list[torch.Tensor | None] = []
                    h_curr = h_history
                    sim_tokens = tokens
                    for depth_idx in range(k_draft):
                        mtp_mod = self.mtp_heads[depth_idx]
                        next_emb = self.embed_tokens(next_ctx).to(dtype=h_curr.dtype)
                        pos = torch.arange(
                            depth_idx + 1,
                            depth_idx + 1 + next_ctx.shape[1],
                            device=tokens.device,
                        ).unsqueeze(0)
                        h_curr, h_norm_k = mtp_mod(
                            h_curr,
                            next_emb,
                            self.pos_emb,
                            positions=pos,
                            force_eager=force_eager,
                        )
                        final_h = h_norm_k[:, -1:]
                        hw = head_weight if head_weight.dtype == final_h.dtype else head_weight.to(dtype=final_h.dtype)
                        d_logits = F.linear(final_h, hw).float()
                        if self.script_gate is not None:
                            d_logits = self.script_gate(final_h, d_logits)
                        d_tok, d_probs, _, _ = _sample_step(d_logits[:, -1, :], sim_tokens)
                        draft_tokens.append(d_tok)
                        draft_probs_list.append(d_probs)
                        sim_tokens = torch.cat([sim_tokens, d_tok], dim=1)
                        if depth_idx + 1 < k_draft:
                            next_ctx = torch.cat([next_ctx[:, 1:], d_tok], dim=1)

                    # Verify [last_verified_tok, d_0, ..., d_{k-1}] in a single trunk pass
                    cand_suffix = torch.cat([tokens[:, -1:], *draft_tokens], dim=1)
                    cand_len = int(cand_suffix.shape[1])  # 1 + k_draft
                    used_incremental_cache = (
                        effective_use_cache
                        and past_key_values is not None
                        and (cached_len + cand_len) <= max_ctx
                    )
                    if used_incremental_cache:
                        ver_out = self.forward(
                            cand_suffix,
                            compute_loss=False,
                            return_logits=True,
                            return_hidden=True,
                            force_eager=force_eager,
                            override_loop_count=override_loop_count,
                            last_logit_only=False,
                            past_key_values=past_key_values,
                            use_cache=True,
                        )
                        assert ver_out.logits is not None and ver_out.hidden_states is not None
                        verify_logits = ver_out.logits  # [1, 1 + k_draft, V]
                        cand_hidden = ver_out.hidden_states  # [1, 1 + k_draft, D]
                        new_pkv = ver_out.past_key_values
                    else:
                        full_cand = torch.cat([tokens, *draft_tokens], dim=1)
                        if full_cand.shape[1] > max_ctx:
                            full_cand = full_cand[:, -max_ctx:]
                        ver_out = self.forward(
                            full_cand,
                            compute_loss=False,
                            return_logits=True,
                            return_hidden=True,
                            force_eager=force_eager,
                            override_loop_count=override_loop_count,
                            last_logit_only=False,
                            past_key_values=None,
                            use_cache=effective_use_cache,
                        )
                        assert ver_out.logits is not None and ver_out.hidden_states is not None
                        verify_logits = ver_out.logits[:, -cand_len:, :]
                        cand_hidden = ver_out.hidden_states[:, -cand_len:, :]
                        new_pkv = ver_out.past_key_values if effective_use_cache else None
                        cached_len = int(full_cand.shape[1]) - cand_len

                    accepted_in_round = 0
                    rejected = False
                    for j in range(k_draft):
                        target_raw_j = verify_logits[:, j, :].float()
                        target_logits_j = self._apply_repetition_penalty(
                            target_raw_j, tokens, float(repetition_penalty)
                        )
                        raw_p_j = F.softmax(target_logits_j, dim=-1)
                        raw_lp_j = F.log_softmax(target_logits_j, dim=-1)
                        d_tok_j = draft_tokens[j]
                        d_id = int(d_tok_j[0, 0].item())
                        mtp_total_drafts += 1

                        if temperature <= 0.0:
                            target_top = torch.argmax(target_logits_j, dim=-1, keepdim=True)
                            is_acc = int(target_top[0, 0].item()) == d_id
                            corr_tok = target_top
                        else:
                            q_target = self._compute_filtered_probs(
                                target_logits_j,
                                temperature=float(temperature),
                                top_p=float(top_p),
                                top_k=int(top_k),
                                min_p=float(min_p),
                            )
                            q_draft = draft_probs_list[j]
                            assert q_draft is not None
                            p_t = float(q_target[0, d_id].item())
                            p_d = float(q_draft[0, d_id].item())
                            acc_prob = 1.0 if p_d <= 0.0 else min(1.0, p_t / p_d)
                            u = float(torch.rand((), device=tokens.device, generator=generator).item())
                            is_acc = u < acc_prob
                            if not is_acc:
                                residual = (q_target - q_draft).clamp_min(0.0)
                                r_sum = float(residual.sum().item())
                                if r_sum > 1e-9:
                                    corr_tok = torch.multinomial(
                                        residual / r_sum, num_samples=1, generator=generator
                                    )
                                else:
                                    corr_tok = torch.multinomial(
                                        q_target, num_samples=1, generator=generator
                                    )
                            else:
                                corr_tok = d_tok_j

                        if is_acc:
                            mtp_accepted_tokens += 1
                            accepted_in_round += 1
                            if return_token_probs:
                                token_stats.append(
                                    self._record_token_stat(d_id, raw_p_j, raw_lp_j, top_logprobs)
                                )
                            tokens = torch.cat([tokens, d_tok_j], dim=1)
                            generated += 1
                            if eos_token_id is not None and d_id == eos_token_id:
                                hit_eos = True
                                break
                            if generated >= max_new_tokens:
                                break
                        else:
                            rejected = True
                            corr_id = int(corr_tok[0, 0].item())
                            if return_token_probs:
                                token_stats.append(
                                    self._record_token_stat(corr_id, raw_p_j, raw_lp_j, top_logprobs)
                                )
                            tokens = torch.cat([tokens, corr_tok], dim=1)
                            generated += 1
                            if eos_token_id is not None and corr_id == eos_token_id:
                                hit_eos = True
                            break

                    if not hit_eos and not rejected and generated < max_new_tokens:
                        # All k_draft tokens accepted — take bonus token from verify_logits[:, k_draft, :]
                        bonus_tok, _, raw_pb, raw_lpb = _sample_step(
                            verify_logits[:, k_draft, :], tokens
                        )
                        bonus_id = int(bonus_tok[0, 0].item())
                        if return_token_probs:
                            token_stats.append(
                                self._record_token_stat(bonus_id, raw_pb, raw_lpb, top_logprobs)
                            )
                        tokens = torch.cat([tokens, bonus_tok], dim=1)
                        generated += 1
                        if eos_token_id is not None and bonus_id == eos_token_id:
                            hit_eos = True
                        # All cand_len positions (last_verified + k_draft) are now in history
                        h_history = torch.cat([h_history, cand_hidden[:, :cand_len, :]], dim=1)
                        if effective_use_cache:
                            past_key_values = new_pkv
                            cached_len = cached_len + cand_len
                    else:
                        # Keep trunk hidden states for [old_last_verified, accepted drafts...]
                        keep_cand = 1 + accepted_in_round
                        h_history = torch.cat([h_history, cand_hidden[:, :keep_cand, :]], dim=1)
                        if effective_use_cache:
                            new_keep = cached_len + keep_cand
                            past_key_values = self._truncate_kv_cache(new_pkv, new_keep)
                            cached_len = new_keep
            else:
                for step_i in range(max_new_tokens):
                    if effective_use_cache:
                        if past_key_values is None or cached_len >= max_ctx:
                            ctx = tokens[:, -max_ctx:] if tokens.shape[1] > max_ctx else tokens
                            out = self.forward(
                                ctx,
                                compute_loss=False,
                                return_logits=True,
                                force_eager=force_eager,
                                override_loop_count=override_loop_count,
                                last_logit_only=True,
                                past_key_values=None,
                                use_cache=True,
                            )
                            past_key_values = out.past_key_values
                            cached_len = int(ctx.shape[1])
                        else:
                            out = self.forward(
                                tokens[:, -1:],
                                compute_loss=False,
                                return_logits=True,
                                force_eager=force_eager,
                                override_loop_count=override_loop_count,
                                last_logit_only=True,
                                past_key_values=past_key_values,
                                use_cache=True,
                            )
                            past_key_values = out.past_key_values
                            cached_len += 1
                    else:
                        ctx = tokens[:, -max_ctx:] if tokens.shape[1] > max_ctx else tokens
                        out = self.forward(
                            ctx,
                            compute_loss=False,
                            return_logits=True,
                            force_eager=force_eager,
                            override_loop_count=override_loop_count,
                            last_logit_only=True,
                        )
                    assert out.logits is not None
                    next_token, _, raw_probs, raw_log_probs = _sample_step(
                        out.logits[:, -1, :], tokens
                    )
                    if step_i == 0:
                        if is_cuda:
                            torch.cuda.synchronize(input_ids.device)
                        ttft_ms = (time.perf_counter() - t_start) * 1000.0

                    if return_token_probs and tokens.shape[0] == 1:
                        token_stats.append(
                            self._record_token_stat(
                                int(next_token[0, 0].item()),
                                raw_probs,
                                raw_log_probs,
                                top_logprobs,
                            )
                        )

                    tokens = torch.cat([tokens, next_token], dim=1)
                    if eos_token_id is not None and bool((next_token == eos_token_id).all().item()):
                        break
        finally:
            if was_training:
                self.train()

        if is_cuda:
            torch.cuda.synchronize(input_ids.device)
            peak_vram_gb = round(
                float(torch.cuda.max_memory_allocated(input_ids.device)) / (1024**3), 3
            )
            vram_allocated_gb = round(
                float(torch.cuda.memory_allocated(input_ids.device)) / (1024**3), 3
            )
        else:
            peak_vram_gb = None
            vram_allocated_gb = None

        total_latency_s = max(1e-6, time.perf_counter() - t_start)
        num_gen = max(0, int(tokens.shape[1]) - prompt_len)
        tps = round(num_gen / total_latency_s, 2) if num_gen > 0 else 0.0
        acceptance_rate = (
            round(mtp_accepted_tokens / mtp_total_drafts, 4)
            if mtp_active and mtp_total_drafts > 0
            else None
        )

        telemetry: dict[str, Any] = {
            "prompt_tokens": prompt_len,
            "completion_tokens": num_gen,
            "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else round(total_latency_s * 1000.0, 2),
            "total_latency_s": round(total_latency_s, 3),
            "latency_ms": round(total_latency_s * 1000.0, 2),
            "tokens_per_sec": tps,
            "peak_vram_gb": peak_vram_gb,
            "vram_allocated_gb": vram_allocated_gb,
            "mtp_requested": bool(use_mtp),
            "mtp_active": bool(mtp_active),
            "mtp_steps": req_mtp_steps if use_mtp else 0,
            "mtp_accepted_tokens": int(mtp_accepted_tokens),
            "mtp_total_drafts": int(mtp_total_drafts),
            "mtp_acceptance_rate": acceptance_rate,
            "mtp_note": mtp_note,
        }
        return tokens, token_stats, telemetry

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        eos_token_id: int | None = None,
        seed: int | None = None,
        return_token_probs: bool = False,
        top_logprobs: int = 5,
        override_loop_count: int | None = None,
        use_cache: bool = True,
        force_eager: bool = False,
    ) -> tuple[torch.Tensor, list[dict[str, Any]]]:
        """Autoregressive generation with exact float32 logit filtering, KV-cache, and token stats."""
        tokens, token_stats, _ = self.generate_with_telemetry(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            eos_token_id=eos_token_id,
            seed=seed,
            return_token_probs=return_token_probs,
            top_logprobs=top_logprobs,
            override_loop_count=override_loop_count,
            use_cache=use_cache,
            force_eager=force_eager,
            use_mtp=False,
        )
        return tokens, token_stats


__all__ = [
    "DecoderOnlyLM",
    "ModelOutput",
    "chunked_pytorch_linear_cross_entropy",
    "eager_linear_cross_entropy",
]
