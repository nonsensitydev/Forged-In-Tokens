"""Import a local HF checkpoint and run a portable adapter recipe via Mission Control.

Usage: python -m tools.queue_adapter PROJECT MODEL_DIR RECIPE.json
Recipe paths are relative to the recipe file. An existing project must already
reference the same model. Reusing a run ID is deliberately disallowed.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from fit.config.composer import dump_yaml, load_config
from fit.orchestration.queue import JobQueue
from fit.orchestration.spec import TERMINAL, Submission
from fit.posttrain.pretrained import (
    _build_fit_config_for_hf,
    import_pretrained_hf,
    inspect_hf_model_dir,
)


def prepare(project: Path, model: Path, context: int) -> str:
    cfg_path = project / "fit.yaml"
    if not cfg_path.exists():
        info = inspect_hf_model_dir(model)
        cfg = _build_fit_config_for_hf(info, max_seq_len=context, checkpoint_name=project.name)
        cfg.experiment.device = "cuda:0"
        project.mkdir(parents=True, exist_ok=True)
        with cfg_path.open("x", encoding="utf-8") as f:
            f.write(dump_yaml(cfg))
    cfg = load_config(cfg_path)
    if cfg.data.packing.seq_len < context:
        raise ValueError("Project context too short for this recipe")
    from fit.posttrain.checkpoints import list_project_checkpoints

    for ck in list_project_checkpoints(project, project_config=cfg):
        manifest = project / ck.path / "pretrained_manifest.json"
        if manifest.is_file():
            base = json.loads(manifest.read_text(encoding="utf-8"))
            if Path(base["hf_dir"]).resolve() == model:
                return ck.id
            raise ValueError("Use a separate project for a different base model")
    return import_pretrained_hf(
        project,
        source=str(model),
        source_kind="local_dir",
        name=model.name,
        max_seq_len=context,
    )["checkpoint_id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--database", type=Path, help="Dedicated queue for an isolated worker")
    parser.add_argument("--enqueue-only", action="store_true")
    args = parser.parse_args()
    project = args.project.resolve()
    payload = json.loads(args.recipe.read_text(encoding="utf-8"))
    task = payload["task"]
    if task["kind"] not in {"sft", "dpo"} or task["tuning_method"] not in {"lora", "qlora"}:
        parser.error("Expected a LoRA or QLoRA SFT or DPO task")
    for k in ("dataset_path", "validation_path"):
        if task.get(k):
            task[k] = str((args.recipe.parent / task[k]).resolve(strict=True))
    if task.get("max_seq_len", args.context) > args.context:
        parser.error("Recipe exceeds model context")
    task["parent_checkpoint_id"] = prepare(project, args.model.resolve(strict=True), args.context)
    request = Submission.model_validate(payload)
    if request.provider_id != "local_gpu":
        parser.error("Run on the machine where the model and datasets are staged")
    for existing in (project / "jobs").glob("*/job_spec.json"):
        previous = json.loads(existing.read_text(encoding="utf-8"))
        if previous["task"].get("run_id") == request.task.run_id:
            raise ValueError("Run ID already exists")
    queue = JobQueue(args.database.resolve() if args.database else project.parent / ".fit_queue.db")
    print(json.dumps(queue.preflight(project, request), default=str), flush=True)
    row = queue.enqueue(project, request)
    job = row["id"]
    print(f"Queued {job} in {project}", flush=True)
    if args.enqueue_only:
        return
    prev = None
    while True:
        queue.tick()
        row = queue.store.get(job)
        state = row["state"]
        if state != prev:
            print(time.strftime("%Y-%m-%d %H:%M:%S"), state, row.get("error") or "", flush=True)
            prev = state
        if state in TERMINAL:
            if state != "COMPLETED":
                raise SystemExit(1)
            return
        time.sleep(2 if state == "RUNNING" else 0.3)


if __name__ == "__main__":
    main()
