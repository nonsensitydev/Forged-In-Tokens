"""Optional learned script preference for supervised language adaptation."""

from __future__ import annotations

import regex
import torch
from torch import nn

SCRIPTS = (
    "Han",
    "Hiragana",
    "Katakana",
    "Hangul",
    "Cyrillic",
    "Arabic",
    "Devanagari",
    "Thai",
    "Latin",
)


class ScriptGate(nn.Module):
    """Learn a context-dependent penalty for whole tokens in selected scripts.

    Unlike deleting tokens or editing embeddings, this is reversible. Scores of
    code, mixed-script tokens, incomplete UTF-8 fragments and specials are untouched.
    """

    def __init__(self, width, vocab, scripts):
        super().__init__()
        self.scripts = list(dict.fromkeys(scripts))
        if not self.scripts or any(s not in SCRIPTS for s in self.scripts):
            raise ValueError(f"Choose one or more supported scripts: {SCRIPTS}")
        self.register_buffer("mask", torch.zeros(vocab, dtype=torch.bool))
        self.direction = nn.Parameter(torch.zeros(width))
        self.bias = nn.Parameter(torch.zeros(()))
        self.enabled = True

    @torch.no_grad()
    def select(self, tokenizer):
        pattern = regex.compile(
            r"(?:[" + "".join(r"\p{Script=" + s + "}" for s in self.scripts) + r"]|\p{M})+"
        )
        excluded = set(tokenizer.get_added_tokens_decoder())
        ids = []
        for idx in tokenizer.get_vocab().values():
            if idx in excluded or idx >= self.mask.numel():
                continue
            word = tokenizer.decode([idx], skip_special_tokens=False).strip()
            if pattern.fullmatch(word) and any(ch.isalpha() for ch in word):
                ids.append(idx)
        if not ids:
            raise ValueError(
                "No whole tokens match these scripts. Disable the script preference or choose another tokenizer."
            )
        self.mask.zero_()
        self.mask[ids] = True
        return len(ids)

    def forward(self, hidden, logits):
        if not self.enabled:
            return logits
        strength = torch.sigmoid(
            (hidden.float() * self.direction.float()).sum(-1, keepdim=True) + self.bias.float()
        )
        return logits - (4.0 * strength) * self.mask
