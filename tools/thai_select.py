"""Select an adapter on development examples, then evaluate a locked choice."""

import argparse
import json
from pathlib import Path

import torch

from fit.config.composer import load_config
from fit.posttrain.checkpoints import load_model_for_posttrain
from fit.posttrain.data import load_sft_jsonl
from fit.posttrain.qlora import load_adapter_state_dict, set_adapters_enabled
from fit.posttrain.sft import _tokenize_sft_examples, evaluate_sft_validation
from tools.thai_eval import evaluate


def score(file, split):
    return {
        task: sum(r["pred"] == r["gold"] for r in rows) / len(rows)
        for task in ("exam", "reading")
        if (
            rows := [
                r
                for r in map(json.loads, file.read_text().splitlines())
                if r["split"] == split and r["task"] == task
            ]
        )
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("recipe", type=Path)
    p.add_argument("--locked", type=Path)
    args = p.parse_args()
    proj, src = args.project, args.recipe.parent
    template = json.loads(args.recipe.read_text(encoding="utf8"))["task"]["template"]
    run = json.loads(args.recipe.read_text(encoding="utf8"))["task"]["run_id"]
    split = "test" if args.locked else "dev"
    folder = proj / "results"
    folder.mkdir(exist_ok=True)
    paths = [args.locked] if args.locked else sorted((proj / "checkpoints" / run).glob("step_*"))
    assert paths
    loaded = load_model_for_posttrain(
        proj,
        project_config=load_config(proj / "fit.yaml"),
        checkpoint_path=str(paths[0].resolve()),
        device="cuda:0",
        dtype="bfloat16",
        force_eager=False,
    )
    model = loaded.model.eval()
    examples = load_sft_jsonl(src / ("heldout.jsonl" if args.locked else "dev.jsonl"))
    rendered, skipped = _tokenize_sft_examples(
        examples,
        tokenizer=loaded.tokenizer,
        template=template,
        special_tokens=list(loaded.config.data.tokenizer.special_tokens),
        max_seq_len=1152,
    )
    assert not skipped and not any(r.truncated for r in rendered)
    rendered.sort(key=lambda r: len(r.token_ids))
    results = {}
    for path in [None, *paths]:
        set_adapters_enabled(model, path is not None)
        if path:
            load_adapter_state_dict(
                model,
                torch.load(path / "adapter_weights.pt", map_location="cpu", weights_only=True),
            )
            key = path.name
            file = folder / f"{run}_{key}_{split}.jsonl"
            if not file.exists():
                tmp = file.with_suffix(".partial")
                tmp.unlink(missing_ok=True)
                evaluate(loaded, template, src, tmp, split, 2800)
                tmp.rename(file)
        else:
            key = "base"
            file = folder / "base_reference.jsonl"
        metrics = evaluate_sft_validation(
            model,
            rendered,
            batch_size=3,
            pad_id=rendered[0].special_ids.pad_id,
            device=loaded.device,
        )
        results[key] = dict(**metrics, **score(file, split))
        print(key, results[key], flush=True)
        (folder / f"{run}_{split}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
