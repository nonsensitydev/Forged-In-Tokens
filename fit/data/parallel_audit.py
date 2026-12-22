"""Paired translation audit. Never infer semantic equivalence from unrelated corpus rows."""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Tokenizer


def paired_tax(tokenizer: Tokenizer, pairs: Path) -> dict:
    """Measure the Thai/English cost ratio on human-supplied parallel sentences."""
    tokenizer = Tokenizer.from_str(tokenizer.to_str())
    tokenizer.encode_special_tokens = True
    totals = {lang: {"tokens": 0, "chars": 0, "utf8_bytes": 0} for lang in ("th", "en")}
    n = 0
    with pairs.open(encoding="utf-8-sig") as file:
        for i, line in enumerate(file, 1):
            row = json.loads(line)
            for lang, tally in totals.items():
                text = row.get(lang) if isinstance(row, dict) else None
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Expected a nonempty {lang} sentence in {pairs} at line {i}")
                tokens = tokenizer.encode(text, add_special_tokens=False).ids
                if not tokens:
                    raise ValueError(f"Tokenizer emitted no {lang} tokens at line {i}")
                tally["chars"] += len(text)
                tally["utf8_bytes"] += len(text.encode())
                tally["tokens"] += len(tokens)
            n += 1
    if not n:
        raise ValueError(f"No sentence pairs in {pairs}")
    languages = {
        lang: {
            **tally,
            "chars_per_token": tally["chars"] / tally["tokens"],
            "bytes_per_token": tally["utf8_bytes"] / tally["tokens"],
            "tokens_per_sentence": tally["tokens"] / n,
        }
        for lang, tally in totals.items()
    }
    return {
        "pairs": n,
        "languages": languages,
        "th_to_en_token_ratio": totals["th"]["tokens"] / totals["en"]["tokens"],
    }
