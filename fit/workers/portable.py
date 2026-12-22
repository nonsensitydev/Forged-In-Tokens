"""Headless bundle adapter. No scheduler database or provider credentials required."""

from __future__ import annotations

import os
import signal
import time
from pathlib import Path

from fit.core.storage_paths import resolve_storage_paths
from fit.orchestration.spec import JobSpec, Telemetry, reject_secrets
from fit.workers.runner import _append_jsonl, _atomic_write_json, execute_job


class Cancellation(InterruptedError):
    """Cooperative stop at a non-training workload's next progress boundary."""


class Reporter:
    """Normalize progress for all stages while preserving the existing Studio event stream."""

    def __init__(self, folder: Path, spec: JobSpec, device: str):
        self.folder = folder
        self.device = device
        self.training = spec.task.kind in {"pretrain", "sft", "dpo"}
        self.sample = Telemetry(job_id=spec.job_id, ts=time.time(), phase="starting")

    def emit(self, **fields):
        data = self.sample.model_dump()
        data.update({key: value for key, value in fields.items() if value is not None})
        data["ts"] = time.time()
        if self.training and self.device.startswith("cuda:"):
            import torch

            if torch.cuda.is_initialized():
                data["vram_gb"] = torch.cuda.memory_allocated(self.device) / 1024**3
        self.sample = Telemetry.model_validate(data)
        _append_jsonl(self.folder / "telemetry.jsonl", self.sample.model_dump())

    def progress(self, progress):
        if not self.training and (self.folder / "cancel.request").exists():
            raise Cancellation("Cancelled at progress boundary")
        details = progress.get("details") or {}
        self.emit(
            phase=progress["phase"],
            progress_pct=progress.get("overall_pct"),
            step=details.get("step"),
            loss=details.get("loss", details.get("train_loss")),
            tok_per_sec=details.get("tok_per_s"),
            eta_sec=progress.get("eta_s"),
        )

    def checkpoint(self, details):
        path = details.get("checkpoint_path")
        if path:
            _atomic_write_json(self.folder / "checkpoint.json", {"checkpoint_uri": Path(path).resolve().as_uri()})
            self.emit(
                step=details.get("step"),
                checkpoint_uri=Path(path).resolve().as_uri(),
                val_bpb=(details.get("val_bpb") or {}).get("val_bpb/overall"),
            )

    def finish(self, status):
        result = status.get("result") or {}
        path = result.get("last_checkpoint") or (result.get("checkpoint") or {}).get("abs_path")
        if path:
            self.checkpoint({"checkpoint_path": path, "val_bpb": result.get("val_bpb")})
        self.emit(
            phase=status["status"], step=result.get("step",result.get("steps_completed")),
            loss=result.get("final_loss"),
            progress_pct=status["progress"].get("overall_pct"),
            eta_sec=0 if status["status"] == "completed" else None,
        )


def worker_args(spec: JobSpec, project: Path, cfg):
    task = spec.task
    params = task.model_dump(mode="json", exclude_none=True, exclude={"kind"})
    kind = task.kind
    if kind in ("prep", "tokenize", "pack"):
        params["until"] = {
            "prep": "clean", "tokenize": "tokenizer_streaming" if task.streaming else "tokenizer",
            "pack": "pack",
        }[kind]
        kind = "prepare"
    elif kind == "pretrain":
        kind = "train"
    elif kind == "sft":
        kind = "posttrain_sft"
        if params["device"] == "auto":
            params["device"] = cfg.experiment.device
    elif kind == "dpo":
        kind = "posttrain_dpo"
        if params["device"] == "auto":
            params["device"] = cfg.experiment.device
    elif kind in ("eval", "export"):
        if not task.checkpoint_path:
            raise ValueError("No input checkpoint was supplied")
        if kind == "eval" and not task.run_id:
            raise ValueError("No evaluation run was supplied")
        if kind == "export":
            base = resolve_storage_paths(project, cfg)["exports_dir"]
            out = Path(params.setdefault("output_dir", str(base / spec.job_id)))
            params.setdefault("output_path", str(out / "MODEL_CARD.md"))
    for key in ("pack_dir", "tokenizer_path", "resume_checkpoint", "checkpoint_path",
                "benchmark_path", "output_dir", "output_path", "llama_cpp_dir"):
        if key in params:
            params[key] = str((project / params[key]).resolve())
    return kind, params


def run_bundle(path: Path, project: Path):
    folder, project = path.resolve().parent, project.resolve()
    # An exclusive claim fences duplicate launches after a scheduler crash between spawn and commit.
    with (folder / "runner.pid").open("x", encoding="ascii") as stream:
        stream.write(str(os.getpid()))
    spec = JobSpec.model_validate_json(path.read_bytes())
    cfg = spec.read_config(folder)
    reject_secrets(spec.model_dump(mode="json"))
    reject_secrets(cfg.model_dump(mode="json"))
    kind, params = worker_args(spec, project, cfg)
    reporter = Reporter(folder, spec, params.get("device", cfg.experiment.device))

    def stop(_signum, _frame):
        (folder / "cancel.request").touch()
        _atomic_write_json(folder / "control.json", {"action": "pause" if kind == "train" else "cancel"})

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        reporter.emit()
        status = execute_job({
            "job_id": spec.job_id, "kind": kind, "params": params,
            "project_dir": str(project), "job_dir": str(folder),
        }, config=cfg, reporter=reporter)
        reporter.finish(status)
        _atomic_write_json(folder / "runner.done", {"status": status["status"]})
        return status
    finally:
        signal.signal(signal.SIGTERM, previous)

