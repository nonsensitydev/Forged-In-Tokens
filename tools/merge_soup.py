"""Surgical multi-adapter merger (linear delta scaling or TIES-Merging) into HF safetensors."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, safe_open, save_file
from tokenizers import Tokenizer

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_KEEP_RE = re.compile(r"[ก-๙A-Za-z]")


def _pure_cjk_token_ids(model_dir: Path) -> list[int]:
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    ids: list[int] = []
    for tid in range(tok.get_vocab_size()):
        s = tok.decode([tid], skip_special_tokens=True)
        if s and _CJK_RE.search(s) and not _KEEP_RE.search(s):
            ids.append(tid)
    return ids


def _load_adapter_deltas(adapter_dir: Path) -> tuple[float, dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf8"))
    if cfg.get("use_rslora") or cfg.get("use_dora") or cfg.get("fan_in_fan_out"):
        raise ValueError(f"Unsupported LoRA variant in {adapter_dir}")
    factor = float(cfg["lora_alpha"]) / float(cfg["r"])
    sd = load_file(adapter_dir / "adapter_model.safetensors")
    updates: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for k in sd:
        if k.endswith(".lora_A.weight"):
            name = k.removeprefix("base_model.model.").removesuffix(".lora_A.weight") + ".weight"
            updates[name] = (sd[k], sd[k.replace(".lora_A.", ".lora_B.")])
    if not updates or len(updates) * 2 != len(sd):
        raise ValueError(f"Unexpected LoRA keys in {adapter_dir}")
    return factor, updates


def _ties_combine(deltas: list[torch.Tensor], weights: list[float], density: float) -> torch.Tensor:
    trimmed = []
    for d, w in zip(deltas, weights, strict=True):
        t = d * w
        if 0.0 < density < 1.0:
            flat = t.abs().reshape(-1)
            k = max(1, int(flat.numel() * density))
            thresh = torch.kthvalue(flat, max(1, flat.numel() - k + 1)).values
            t = torch.where(t.abs() >= thresh, t, torch.zeros_like(t))
        trimmed.append(t)
    stacked = torch.stack(trimmed, dim=0)
    sign_sum = stacked.sum(dim=0)
    elected_sign = torch.sign(sign_sum)
    agree = (torch.sign(stacked) == elected_sign.unsqueeze(0)) & (stacked != 0)
    kept = torch.where(agree, stacked, torch.zeros_like(stacked))
    denom = agree.sum(dim=0).clamp_min(1).float()
    return kept.sum(dim=0) / denom


def merge_soup(
    base: Path,
    adapter_specs: list[tuple[Path, float]],
    dest: Path,
    *,
    mode: str = "linear",
    ties_density: float = 0.7,
    cjk_scale: float = 1.0,
    default_thinking_off: bool = False,
) -> None:
    loaded = [(_load_adapter_deltas(path), weight, path) for path, weight in adapter_specs]
    all_keys: set[str] = set()
    for (_, upd), _, _ in loaded:
        all_keys.update(upd.keys())

    index = json.loads((base / "model.safetensors.index.json").read_text(encoding="utf8"))
    if not all_keys.issubset(index["weight_map"]):
        missing = sorted(all_keys - set(index["weight_map"]))[:5]
        raise ValueError(f"Missing base keys: {missing}")

    cjk_ids = _pure_cjk_token_ids(base) if cjk_scale != 1.0 else []

    dest.mkdir(parents=True, exist_ok=False)
    for f in base.iterdir():
        if (
            f.is_file()
            and f.name not in ("fit_manifest.json", "README.md")
            and f.suffix != ".safetensors"
        ):
            shutil.copyfile(f, dest / f.name)

    merged_count = 0
    for shard in sorted(set(index["weight_map"].values())):
        with safe_open(base / shard, framework="pt", device="cpu") as source:
            saved = {}
            for key in source.keys():  # noqa: SIM118
                weight = source.get_tensor(key)
                if key in all_keys:
                    base_fp32 = weight.float()
                    deltas = []
                    weights = []
                    for (factor, upd), w, _ in loaded:
                        if key in upd:
                            a, b = upd[key]
                            deltas.append(torch.mm(b.float(), a.float()) * factor)
                            weights.append(w)
                    if mode == "ties" and len(deltas) > 1:
                        delta = _ties_combine(deltas, weights, ties_density)
                    else:
                        delta = sum(d * w for d, w in zip(deltas, weights, strict=True))
                    merged = (base_fp32 + delta).to(weight.dtype)
                    if not torch.isfinite(merged).all():
                        raise ValueError(f"Non-finite merged tensor: {key}")
                    weight = merged
                    merged_count += 1
                if cjk_ids and key == "model.language_model.embed_tokens.weight":
                    emb = weight.float().clone()
                    idx_t = torch.tensor(cjk_ids, dtype=torch.long)
                    emb.index_copy_(0, idx_t, emb.index_select(0, idx_t) * float(cjk_scale))
                    weight = emb.to(weight.dtype)
                saved[key] = weight
            save_file(saved, dest / shard, metadata=source.metadata() or {"format": "pt"})
            del saved

    if default_thinking_off:
        for template in (dest / "chat_template.jinja", dest / "tokenizer_config.json"):
            if template.is_file():
                raw = template.read_text(encoding="utf8")
                template.write_text(
                    raw.replace(
                        "enable_thinking is defined and enable_thinking is false",
                        "enable_thinking is not defined or enable_thinking is false",
                    ),
                    encoding="utf8",
                )
    manifest = {
        "base": str(base),
        "mode": mode,
        "ties_density": ties_density if mode == "ties" else None,
        "cjk_scale": cjk_scale,
        "cjk_tokens_scaled": len(cjk_ids),
        "adapters": [{"path": str(p), "weight": w} for p, w in adapter_specs],
        "merged_modules": merged_count,
    }
    (dest / "merge_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(f"Merged {merged_count} modules ({mode}, cjk_scale={cjk_scale}, cjk_tokens={len(cjk_ids)}) -> {dest}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--adapter", action="append", required=True, help="PATH:WEIGHT (e.g. dir:0.8)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=("linear", "ties"), default="linear")
    p.add_argument("--ties-density", type=float, default=0.7)
    p.add_argument("--cjk-scale", type=float, default=1.0, help="Gentle norm scale (<1.0) for pure-CJK tokens in tied embed_tokens")
    p.add_argument("--default-thinking-off", action="store_true", help="Rewrite chat template so enable_thinking defaults to False")
    args = p.parse_args()

    specs: list[tuple[Path, float]] = []
    for raw in args.adapter:
        path_str, weight_str = raw.rsplit(":", 1)
        specs.append((Path(path_str), float(weight_str)))
    torch.set_num_threads(5)
    merge_soup(
        args.base,
        specs,
        args.output,
        mode=args.mode,
        ties_density=args.ties_density,
        cjk_scale=args.cjk_scale,
        default_thinking_off=args.default_thinking_off,
    )


if __name__ == "__main__":
    main()
