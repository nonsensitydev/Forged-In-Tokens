"""Merge verified FIT PEFT matrices directly into local HF weight shards."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, safe_open, save_file


def merge(base, adapter, dest):
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    if cfg.get("use_rslora") or cfg.get("use_dora") or cfg.get("fan_in_fan_out"):
        raise ValueError("Expected standard linear LoRA")
    factor = cfg["lora_alpha"] / cfg["r"]
    sd = load_file(adapter / "adapter_model.safetensors")
    updates = {}
    for k in sd:
        if k.endswith(".lora_A.weight"):
            name = k.removeprefix("base_model.model.").removesuffix(".lora_A.weight") + ".weight"
            updates[name] = (sd[k], sd[k.replace(".lora_A.", ".lora_B.")])
    if not updates or len(updates) * 2 != len(sd):
        raise ValueError("Unexpected LoRA keys")
    index = json.loads((base / "model.safetensors.index.json").read_text())
    if not set(updates).issubset(index["weight_map"]):
        raise ValueError("Missing base keys")
    dest.mkdir(parents=True, exist_ok=False)
    for f in base.iterdir():
        if (
            f.is_file()
            and f.name not in ("fit_manifest.json", "README.md")
            and f.suffix != ".safetensors"
        ):
            shutil.copyfile(f, dest / f.name)
    for shard in sorted(set(index["weight_map"].values())):
        with safe_open(base / shard, framework="pt", device="cpu") as source:
            saved = {}
            for key in source.keys():  # noqa: SIM118 - safe_open is not iterable.
                weight = source.get_tensor(key)
                if key in updates:
                    a, b = updates.pop(key)
                    weight = torch.addmm(weight.float(), b.float(), a.float(), alpha=factor).to(
                        weight.dtype
                    )
                    if not torch.isfinite(weight).all():
                        raise ValueError(key)
                saved[key] = weight
            save_file(saved, dest / shard, metadata=source.metadata() or {"format": "pt"})
            del saved
    if updates:
        raise ValueError("Unmerged layers")
    # Native non-thinking is the tuned chat mode by default. Explicit thinking
    # remains opt-in; template edits do not change token IDs or model weights.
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
    print("Merged", len(sd) // 2, "modules", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "adapter", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(5)
    merge(args.base, args.adapter, args.output)
