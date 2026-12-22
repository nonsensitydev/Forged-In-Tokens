"""Bridges for verified text backbones with nonstandard attention.

Only built-in Transformers code runs. Never load modeling scripts from a repo.
"""

from __future__ import annotations

import itertools
import re
from copy import deepcopy

import torch
from torch import nn

from fit.modeling.blocks import TransformerBlock

HYBRID_TEXT_TYPES = ("qwen3_5", "qwen3_5_text")


def text_config(config):
    text = config.get("text_config") or config
    if not isinstance(text, dict):
        raise TypeError("Invalid text configuration")
    return text


def hybrid_key(key):
    # Text-only repos omit the language_model component.
    key = key.replace("model.language_model.", "model.", 1)
    mapped = {
        "lm_head.weight": "lm_head.weight",
        "model.embed_tokens.weight": "embed_tokens.weight",
        "model.norm.weight": "final_norm.weight",
        "mtp.norm.weight": "mtp_heads.0.final_norm.weight",
        "mtp.fc.weight": "mtp_heads.0.proj.weight",
        "mtp.pre_fc_norm_embedding.weight": "mtp_heads.0.norm_e.weight",
        "mtp.pre_fc_norm_hidden.weight": "mtp_heads.0.norm_h.weight",
    }
    if key.startswith("mtp.layers.0."):
        return "mtp_heads.0.block.decoder." + key.removeprefix("mtp.layers.0.")
    match = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", key)
    return f"layers.{match[1]}.decoder.{match[2]}" if match else mapped.get(key)


class HybridBlock(TransformerBlock):
    """Expose the FIT block interface. A recurrent mixer must reset at document breaks."""

    def __init__(self, decoder, rotary):
        nn.Module.__init__(self)
        self.decoder = decoder
        self.rotary = rotary

    @property
    def mlp(self):
        return self.decoder.mlp

    def _segment(self, h, pos):
        rope = self.rotary(h, pos.unsqueeze(0).expand(3, -1, -1))
        # SDPA is causal in the absence of a custom mask. No KV cache is shared
        # across documents or across different invocations of a looped block.
        return self.decoder(h, position_embeddings=rope, position_ids=pos, attention_mask=None)

    def forward(self, h, pos_emb, *, doc_ids=None, positions=None, **kwargs):
        b, t, _ = h.shape
        if positions is None:
            positions = torch.arange(t, device=h.device).expand(b, t)
        if (
            doc_ids is None
            or not ((doc_ids[:, 1:] != doc_ids[:, :-1]) & (doc_ids[:, 1:] >= 0)).any()
        ):
            return self._segment(h, positions), None
        rows = []
        for x, ids, pos in zip(h, doc_ids, positions, strict=True):
            edges = [0, *((ids[1:] != ids[:-1]).nonzero().flatten() + 1).tolist(), t]
            parts = [
                self._segment(x[None, a:z], pos[None, a:z]) for a, z in itertools.pairwise(edges)
            ]
            rows.append(torch.cat(parts, dim=1))
        return torch.cat(rows), None


class HybridFactory:
    def __init__(self, raw):
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5DecoderLayer,
            Qwen3_5RMSNorm,
            Qwen3_5TextConfig,
            Qwen3_5TextRotaryEmbedding,
        )

        self.config = Qwen3_5TextConfig.from_dict(deepcopy(raw))
        self.config._attn_implementation = "sdpa"
        self.rotary = Qwen3_5TextRotaryEmbedding(self.config)
        self.decoder = Qwen3_5DecoderLayer
        self.norm_type = Qwen3_5RMSNorm

    def norm(self):
        return self.norm_type(self.config.hidden_size, eps=self.config.rms_norm_eps)

    def layer(self, index):
        return HybridBlock(self.decoder(self.config, index), self.rotary)

    def adapt_head(self, head):
        full = deepcopy(self.config)
        full.layer_types = ["full_attention"]
        head.block = HybridBlock(self.decoder(full, 0), self.rotary)
        head.final_norm = self.norm()
        head.norm_e = self.norm()
        head.norm_h = self.norm()
