"""Deterministic Thai multiple-choice comparison using FIT checkpoints and real chat prompts.

Input files: thai_exam/data/*/*test.jsonl and belebele_thai.jsonl. Score by
constrained next-token choice. Passage-level dev split, identical for all models.
"""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from fit.config.composer import load_config
from fit.posttrain.checkpoints import load_model_for_posttrain
from fit.posttrain.template import render_prompt


def questions(directory):
    def record(task, key, text, choices, gold, group):
        opts = "\n".join(f"{chr(65 + i)}. {v}" for i, v in enumerate(choices))
        msg = f"{text}\n{opts}\nเลือกคำตอบที่ถูกต้องที่สุด ตอบเฉพาะตัวอักษรภาษาอังกฤษตัวเดียว"
        split = (
            "dev"
            if int.from_bytes(hashlib.sha256(group.encode()).digest()[:4], "big") % 5 == 0
            else "test"
        )
        assert 0 <= gold < len(choices)
        return {
            "task": task,
            "key": key,
            "text": msg,
            "n": len(choices),
            "gold": gold,
            "split": split,
        }

    for file in sorted(directory.glob("thai_exam/data/*/*test.jsonl")):
        for i, line in enumerate(file.read_text(encoding="utf-8-sig").splitlines()):
            row = json.loads(line)
            choices = [str(row[k]) for k in "abcde" if row.get(k)]
            yield record(
                "exam",
                f"{file.stem}-{i}",
                row["question"],
                choices,
                "abcde".index(row["answer"]),
                row["question"],
            )
    file = directory / "belebele_thai.jsonl"
    for i, line in enumerate(file.read_text(encoding="utf-8-sig").splitlines()):
        row = json.loads(line)
        passage = row["flores_passage"]
        choices = [row[f"mc_answer{k}"] for k in range(1, 5)]
        yield record(
            "reading",
            f"belebele-{i}",
            passage + "\n\n" + row["question"],
            choices,
            int(row["correct_answer_num"]) - 1,
            passage,
        )


def summary(results):
    stats = defaultdict(list)
    for r in results:
        stats[r["task"], r["split"]].append(r)
    for k, rows in sorted(stats.items()):
        hits = sum(r["gold"] == r["pred"] for r in rows)
        raw = sum(r["gold"] == r["unconstrained"] for r in rows)
        print(
            *k,
            f"{hits}/{len(rows)} ({100 * hits / len(rows):.2f}%), raw {raw}, "
            f"NLL {sum(r['nll'] for r in rows) / len(rows):.4f}",
            flush=True,
        )


@torch.inference_mode()
def evaluate(loaded, template, source, output, split, max_tokens):
    tok, model = loaded.tokenizer, loaded.model.eval()
    labels = [tok.encode(s, add_special_tokens=False).ids for s in "ABCDE"]
    assert all(len(ids) == 1 for ids in labels)
    letters = [ids[0] for ids in labels]
    queue = []
    for q in questions(source):
        if split != "all" and q["split"] != split:
            continue
        content = q.pop("text")
        ids, _, _ = render_prompt([{"role": "user", "content": content}], tok, template)
        queue.append((ids, q))
    queue.sort(key=lambda row: len(row[0]))
    output.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    print("Questions", len(queue), "max length", len(queue[-1][0]), flush=True)
    results = []
    with output.open("x", encoding="utf-8") as f:
        while queue:
            size = min(len(queue), 32, max(1, max_tokens // len(queue[-1][0])))
            rows = [queue.pop() for _ in range(size)]
            ids = [torch.tensor(x) for x, _ in rows]
            idx = torch.tensor([len(x) - 1 for x in ids], device=loaded.device)
            batch = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True).to(loaded.device)
            logits = model(
                batch, compute_loss=False, return_logits=True, logit_positions=idx
            ).logits[:, 0]
            scores = logits[:, letters].float().cpu()
            raw = logits.argmax(-1).tolist()
            for i, (_, row) in enumerate(rows):
                pred = scores[i, : row["n"]]
                assert torch.isfinite(pred).all()
                row.update(
                    pred=int(pred.argmax()),
                    nll=float(-pred.log_softmax(-1)[row["gold"]]),
                    logits=pred.tolist(),
                    unconstrained=letters.index(raw[i]) if raw[i] in letters else -1,
                )
                results.append(row)
                f.write(json.dumps(row) + "\n")
            f.flush()
            if len(results) % 100 < len(rows):
                print(len(results), "done", round(time.monotonic() - start, 2), "s", flush=True)
    summary(results)
    print("Time", round(time.monotonic() - start, 1), "s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("checkpoint_id")
    p.add_argument("recipe", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    p.add_argument("--tokens", type=int, default=2304)
    args = p.parse_args()
    template = json.loads(args.recipe.read_text(encoding="utf-8"))["task"]["template"]
    parent = load_model_for_posttrain(
        args.project,
        project_config=load_config(args.project / "fit.yaml"),
        checkpoint_id=args.checkpoint_id,
        device="cuda:0",
        dtype="bfloat16",
        force_eager=False,
    )
    evaluate(parent, template, args.recipe.parent, args.output, args.split, args.tokens)
