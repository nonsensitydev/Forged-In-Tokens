"""Detached OS-process-group compute worker executing long FIT jobs cleanly."""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from contextlib import closing
from pathlib import Path
from typing import Any

from fit.config.composer import load_config
from fit.core import hardware
from fit.telemetry.storage import TelemetryStorage


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    for attempt in range(6):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.02 * (attempt + 1))


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
        )


class WorkerLogger:
    """Writes structured logs to `worker.log.jsonl` and live `events.jsonl`."""

    def __init__(self, job_id: str, run_id: str | None, log_path: Path, events_path: Path) -> None:
        self.job_id = job_id
        self.run_id = run_id
        self.log_path = log_path
        self.events_path = events_path

    def log(self, level: str, message: str, extra: dict[str, Any] | None = None) -> None:
        ts = time.time()
        entry = {
            "ts": ts,
            "level": level.upper(),
            "job_id": self.job_id,
            "run_id": self.run_id,
            "message": message,
            "extra": extra or {},
        }
        _append_jsonl(self.log_path, entry)
        _append_jsonl(
            self.events_path,
            {
                "channel": "logs",
                "run_id": self.run_id,
                "ts": ts,
                "payload": entry,
            },
        )


class WorkerProgressSink:
    """Throttles progress updates, writes status.json atomically, and emits WS job envelopes."""

    def __init__(
        self,
        status_obj: dict[str, Any],
        status_path: Path,
        events_path: Path,
        logger: WorkerLogger,
        *,
        min_interval_s: float = 0.35,
    ) -> None:
        self.status_obj = status_obj
        self.status_path = status_path
        self.events_path = events_path
        self.logger = logger
        self.min_interval_s = min_interval_s
        self._last_flush_mono: float = 0.0
        self._last_phase: str | None = None

    def __call__(self, payload: dict[str, Any]) -> None:
        clean = {str(k): v for k, v in payload.items() if not str(k).startswith("_")}
        force = bool(payload.get("_force", False))
        phase = str(clean.get("phase") or "")
        now = time.monotonic()

        if phase and phase != self._last_phase:
            label = clean.get("phase_label") or phase
            msg = clean.get("message") or ""
            self.logger.log("INFO", f"[{label}] {msg}".strip())

        if (
            force
            or phase != self._last_phase
            or (now - self._last_flush_mono) >= self.min_interval_s
        ):
            self.status_obj["progress"] = clean
            self.status_obj["updated_at"] = time.time()
            _atomic_write_json(self.status_path, self.status_obj)
            _append_jsonl(
                self.events_path,
                {
                    "channel": "jobs",
                    "run_id": self.status_obj.get("run_id"),
                    "ts": time.time(),
                    "payload": self.status_obj,
                },
            )
            self._last_flush_mono = now
            self._last_phase = phase


def run_job_file(job_file: Path) -> dict[str, Any]:
    job = json.loads(Path(job_file).read_text(encoding="utf-8"))
    return execute_job(job)


def execute_job(job: dict[str, Any], *, config=None, reporter=None) -> dict[str, Any]:
    job_id = str(job["job_id"])
    kind = str(job["kind"])
    project_dir = Path(job["project_dir"]).resolve()
    job_dir = Path(job["job_dir"]).resolve()
    params = dict(job.get("params", {}))
    run_id = params.get("run_id")

    status_path = job_dir / "status.json"
    log_path = job_dir / "worker.log.jsonl"
    events_path = job_dir / "events.jsonl"
    control_path = job_dir / "control.json"
    logger = WorkerLogger(job_id, run_id, log_path, events_path)

    started_ts = time.time()
    status_obj: dict[str, Any] = {
        "job_id": job_id,
        "kind": kind,
        "project_dir": str(project_dir),
        "run_id": run_id,
        "pid": os.getpid(),
        "status": "running",
        "started_at": started_ts,
        "updated_at": started_ts,
        "finished_at": None,
        "progress": {
            "phase": "starting",
            "phase_label": f"Starting {kind}",
            "step_index": 1,
            "step_total": 1,
            "message": f"Started detached {kind} worker (pid={os.getpid()})…",
            "current": None,
            "total": None,
            "unit": "items",
            "phase_pct": None,
            "overall_pct": 0.0,
            "rate": None,
            "elapsed_s": 0.0,
            "phase_elapsed_s": 0.0,
            "eta_s": None,
            "eta_scope": "phase" if kind == "prepare" else "job",
            "indeterminate": True,
            "details": {},
            "updated_at": started_ts,
        },
        "result": None,
        "error": None,
    }
    _atomic_write_json(status_path, status_obj)
    _append_jsonl(
        events_path,
        {"channel": "jobs", "run_id": run_id, "ts": started_ts, "payload": status_obj},
    )
    logger.log("INFO", f"Started detached {kind} worker (pid={os.getpid()})", params)
    progress = WorkerProgressSink(status_obj, status_path, events_path, logger)

    def sink(payload):
        previous = status_obj["progress"]
        progress(payload)
        if reporter and previous is not status_obj["progress"]:
            reporter.progress(status_obj["progress"])

    def log(level, message, extra=None):
        logger.log(level, message, extra)
        if reporter and extra and extra.get("checkpoint_path"):
            reporter.checkpoint(extra)

    cfg = config

    try:
        if not kind.startswith("hybrid_"):
            cfg = config or load_config(project_dir / "fit.yaml")
        if reporter and (job_dir / "cancel.request").exists():
            raise InterruptedError("Cancelled before execution")
        result: Any

        if kind == "hybrid_tokenizer":
            from fit.hybrid.tokenizer import train as hybrid_tok_train

            res = hybrid_tok_train(
                Path(params["root"]),
                Path(params["out"]),
                int(params.get("budget", 128_000_000)),
                control_path=control_path,
                progress_cb=sink,
            )
            result = res
            if res and res.get("cancelled"):
                status_obj["status"] = "cancelled"
        elif kind == "hybrid_prepare":
            from fit.hybrid.prepare import prepare as hybrid_prepare

            res = hybrid_prepare(
                Path(params["root"]),
                Path(params["out"]),
                Path(params["tokenizer"]),
                smoke=bool(params.get("smoke", False)),
                control_path=control_path,
                progress_cb=sink,
            )
            result = res
            if res.get("cancelled"):
                status_obj["status"] = "cancelled"
        elif kind == "hybrid_train":
            from types import SimpleNamespace

            from fit.hybrid.train import recipe_path
            from fit.hybrid.train import run as hybrid_train_run

            args_ns = SimpleNamespace(
                data=Path(params["data"]),
                run=Path(params["run"]),
                config=Path(params.get("config") or recipe_path()),
                phase=str(params.get("phase", "smoke")),
                device=str(params.get("device", "cuda:0")),
                micro=int(params.get("micro", 1)),
                batch=params.get("batch"),
                lr=float(params.get("lr", 3e-4)),
                tokens=params.get("tokens"),
                seed=int(params.get("seed", 470)),
                base=Path(params["base"]) if params.get("base") else None,
                hours=params.get("hours"),
                storage=params.get("storage"),
                save_minutes=float(params.get("save_minutes", 40)),
                checkpointing=str(params.get("checkpointing", "selective")),
                resume=bool(params.get("resume", False)),
                export_only=bool(params.get("export_only", False)),
            )
            hybrid_train_run(args_ns, control_path=control_path, progress_cb=sink)
            result = {"run_dir": str(args_ns.run), "phase": args_ns.phase}
            if control_path.is_file() or (args_ns.run / "STOP").exists():
                status_obj["status"] = "cancelled"
        elif kind == "hybrid_cloud":
            from fit.hybrid.cloud import upload as hybrid_upload

            hybrid_upload(
                Path(params["root"]),
                token=os.environ.get("FIT_CLOUD_TOKEN"),
                expected=params.get("expected"),
            )
            result = {"uploaded": True, "root": str(params["root"])}
        elif kind == "prepare":
            from fit.data.pipeline import prepare

            cfg_dict = cfg.model_dump(mode="python")
            if params.get("parquet"):
                cfg_dict["data"]["sources"] = [
                    {
                        "name": "default",
                        "parquet_glob": str(params["parquet"]),
                        "text_column": str(params.get("text_column", "text")),
                    }
                ]
                cfg_dict["data"]["curriculum"] = []
            until = str(params.get("until", "pack"))
            workers = int(params.get("workers", 1))
            prune_clean = bool(params.get("prune_clean_after_pack", False))
            artifacts = prepare(
                project_dir,
                cfg_dict,
                until=until,
                workers=workers,
                prune_clean_after_pack=prune_clean,
                progress_cb=sink,
            )
            result = {
                stage: {"id": art.id, "path": str(art.path), "stats": art.stats}
                for stage, art in artifacts.items()
            }

        elif kind == "inspect":
            from fit.core.progress import ProgressTracker
            from fit.data.parquet_stream import inspect_sources
            from fit.data.pipeline import resolve_sources

            tracker = ProgressTracker(step_total=1, eta_scope="job")
            sink(
                tracker.start_phase(
                    "scan",
                    "Inspecting Parquet Corpus",
                    unit="bytes",
                    message="Resolving configured .parquet files…",
                )
            )
            if params.get("parquet_glob"):
                src_entry: dict[str, Any] = {
                    "name": "custom_glob",
                    "parquet_glob": str(params["parquet_glob"]),
                    "text_column": str(params.get("text_column") or "text"),
                }
                if params.get("id_column"):
                    src_entry["id_column"] = str(params["id_column"])
                sources = resolve_sources([src_entry], project_dir)
            else:
                sources = resolve_sources([s.model_dump() for s in cfg.data.sources], project_dir)

            def _on_inspect(ev: dict[str, Any]) -> None:
                sink(
                    tracker.update(
                        float(ev.get("current") or 0.0),
                        total=ev.get("total"),
                        unit="bytes",
                        message=str(ev.get("message") or ""),
                        details=ev.get("details"),
                        force=bool(ev.get("_force")),
                    )
                )

            result = inspect_sources(sources, progress_cb=_on_inspect)
            sink(
                tracker.complete(
                    f"Inspected {result.get('total_files', 0)} file(s), "
                    f"{result.get('total_rows', 0):,} rows"
                )
            )

        elif kind == "copy_data":
            from fit.data.importer import execute_local_import

            result = execute_local_import(
                project_dir,
                source_path=str(params["source_path"]),
                source_name=str(params.get("source_name", "")),
                text_column=str(params.get("text_column", "")),
                id_column=str(params.get("id_column", "")),
                mode="copy",
                replace_sources=bool(params.get("replace_sources", False)),
                progress_cb=sink,
            )

        elif kind == "probe":
            from fit.runtime.prober import run_preflight_probe

            result = run_preflight_probe(
                cfg,
                output_dir=project_dir / "probes",
                candidate_micro_batches=params.get("candidate_micro_batches"),
                grad_ckpt_modes=params.get("grad_ckpt_modes"),
                progress_cb=sink,
            )

        elif kind == "train":
            from fit.runtime.trainer import (
                Trainer,
                _find_latest_pack_and_tokenizer,
                _find_latest_tokenizer,
            )

            data_mode = str(params.get("data_mode") or "packed")
            if data_mode == "streaming_parquet":
                if params.get("tokenizer_path"):
                    tok_file = Path(params["tokenizer_path"])
                    val_dir = tok_file.parent
                else:
                    tok_file, val_dir = _find_latest_tokenizer(project_dir)
                pack_dir = Path(params["pack_dir"]) if params.get("pack_dir") else val_dir
                tok_path = (
                    Path(params["tokenizer_path"]) if params.get("tokenizer_path") else tok_file
                )
            else:
                pack_dir = (
                    Path(params["pack_dir"])
                    if params.get("pack_dir")
                    else _find_latest_pack_and_tokenizer(project_dir)[0]
                )
                tok_path = (
                    Path(params["tokenizer_path"])
                    if params.get("tokenizer_path")
                    else _find_latest_pack_and_tokenizer(project_dir)[1]
                )
            resume_ckpt = (
                Path(params["resume_checkpoint"]) if params.get("resume_checkpoint") else None
            )
            trainer = Trainer(
                project_dir,
                cfg,
                pack_dir=pack_dir,
                tokenizer_path=tok_path,
                data_mode=data_mode,
                run_id=run_id,
                resume_checkpoint=resume_ckpt,
                cooldown_branch=params.get("cooldown_branch"),
                max_steps=params.get("max_steps"),
                control_file=control_path,
                events_path=events_path,
                log_fn=log,
                progress_cb=sink,
            )
            result = trainer.train()

        elif kind == "eval":
            import torch
            from tokenizers import Tokenizer

            from fit.modeling.kernels import KernelDispatch
            from fit.modeling.transformer import DecoderOnlyLM
            from fit.runtime.trainer import _find_latest_tokenizer
            from fit.telemetry.eval_suite import evaluate_jsonl_mc_benchmark

            ckpt_dir = Path(params["checkpoint_path"])
            bench_path = Path(params["benchmark_path"])
            bench_name = str(params.get("benchmark_name", bench_path.stem))
            sink(
                {
                    "phase": "eval_load",
                    "phase_label": "Loading Checkpoint",
                    "step_index": 1,
                    "step_total": 1,
                    "message": f"Loading model checkpoint {ckpt_dir.name} and tokenizer…",
                    "current": None,
                    "total": None,
                    "unit": "items",
                    "phase_pct": None,
                    "overall_pct": 0.0,
                    "rate": None,
                    "elapsed_s": round(time.time() - started_ts, 2),
                    "phase_elapsed_s": 0.0,
                    "eta_s": None,
                    "eta_scope": "job",
                    "indeterminate": True,
                    "details": {},
                    "updated_at": time.time(),
                    "_force": True,
                }
            )
            tok_path = Path(params["tokenizer_path"]) if params.get("tokenizer_path") else None
            if (ckpt_dir / "pretrained_manifest.json").is_file() or (
                ckpt_dir / "adapter_config.json"
            ).is_file() or not (ckpt_dir / "model.pt").is_file():
                from fit.posttrain.checkpoints import load_model_for_posttrain

                loaded = load_model_for_posttrain(
                    project_dir,
                    checkpoint_path=ckpt_dir,
                    tokenizer_path=tok_path,
                    device=config.experiment.device if config else "auto",
                )
                model = loaded.model
                tok = loaded.tokenizer
                device = loaded.device
            else:
                if tok_path is None:
                    tok_path = _find_latest_tokenizer(project_dir)[0]
                tok = Tokenizer.from_file(str(tok_path))
                ckpt_cfg_path = ckpt_dir / "config.resolved.yaml"
                eval_cfg = load_config(ckpt_cfg_path) if ckpt_cfg_path.is_file() else cfg
                if config:
                    eval_cfg.experiment.device = config.experiment.device
                device = torch.device(eval_cfg.experiment.device)
                dispatch = KernelDispatch.from_config(eval_cfg, device)
                model = DecoderOnlyLM(eval_cfg, kernel_dispatch=dispatch)
                sd = torch.load(ckpt_dir / "model.pt", map_location=device, weights_only=True)
                model.load_state_dict(sd)
                dispatch.apply_to_model(model)
            with closing(TelemetryStorage(project_dir / "fit.db")) as store:
                result = evaluate_jsonl_mc_benchmark(
                    model,
                    tok,
                    bench_path,
                    benchmark_name=bench_name,
                    step=int(params.get("step", 0)),
                    device=device,
                    storage=store,
                    run_id=run_id,
                    progress_cb=sink,
                )

        elif kind == "surgery":
            from fit.modeling.surgery import cpt_load, depth_upscale, vocab_resize

            op = str(params["op"])
            out_dir = Path(params["output_dir"])
            with closing(TelemetryStorage(project_dir / "fit.db")) as store:
                if op == "dus":
                    result = depth_upscale(
                        Path(params["source_dir"]),
                        out_dir,
                        target_n_layers=int(params["target_n_layers"]),
                        layer_map=params.get("layer_map"),
                        residual_scale=float(params.get("residual_scale", 1.0)),
                        storage=store,
                        project_dir=project_dir,
                        progress_cb=sink,
                    )
                elif op == "vocab_resize":
                    result = vocab_resize(
                        Path(params["source_dir"]),
                        out_dir,
                        new_vocab_size=int(params["new_vocab_size"]),
                        init_method=str(params.get("init_method", "mean")),
                        noise_std=float(params.get("noise_std", 0.0)),
                        storage=store,
                        project_dir=project_dir,
                        progress_cb=sink,
                    )
                elif op == "cpt":
                    result = cpt_load(
                        Path(params["source_path"]),
                        out_dir,
                        storage=store,
                        project_dir=project_dir,
                        progress_cb=sink,
                    )
                else:
                    raise ValueError(f"Unsupported surgery op {op!r}")

        elif kind == "export":
            from fit.core.progress import ProgressTracker
            from fit.export.gguf_export import export_gguf
            from fit.export.hf_export import export_hf
            from fit.export.model_card import generate_model_card
            from fit.runtime.trainer import _find_latest_tokenizer

            op = str(params["op"])
            ckpt_dir = Path(params["checkpoint_path"])
            if op == "hf":
                tok_path = Path(params["tokenizer_path"]) if params.get("tokenizer_path") else _find_latest_tokenizer(project_dir)[0]
                result = export_hf(
                    ckpt_dir,
                    tok_path,
                    Path(params["output_dir"]),
                    architecture=params.get("architecture", "llama"),
                    progress_cb=sink,
                )
            elif op == "gguf":
                if params.get("tokenizer_path"):
                    tok_path: Path | None = Path(params["tokenizer_path"])
                else:
                    try:
                        tok_path = _find_latest_tokenizer(project_dir)[0]
                    except FileNotFoundError:
                        tok_path = None
                result = export_gguf(
                    ckpt_dir,
                    tok_path,
                    Path(params["output_dir"]),
                    quantizations=params.get("quantizations", ["F16", "Q8_0", "Q4_K_M"]),
                    llama_cpp_dir=Path(params["llama_cpp_dir"])
                    if params.get("llama_cpp_dir")
                    else None,
                    progress_cb=sink,
                )
            elif op == "model_card":
                tracker = ProgressTracker(step_total=1, eta_scope="job")
                out_path = Path(params["output_path"])
                sink(
                    tracker.start_phase(
                        "model_card",
                        "Generating Model Card",
                        total=1,
                        unit="steps",
                        message=f"Compiling telemetry & lineage into {out_path.name}…",
                        indeterminate=True,
                    )
                )
                markdown = generate_model_card(project_dir, ckpt_dir, output_path=out_path)
                sink(tracker.complete(f"Generated Model Card at {out_path.name}"))
                result = {"path": str(out_path), "markdown": markdown}
            else:
                raise ValueError(f"Unsupported export op {op!r}")

        elif kind == "posttrain_sft":
            from fit.posttrain.sft import run_sft

            result = run_sft(
                project_dir,
                params,
                project_config=config,
                progress_cb=sink,
                control_file=control_path,
                log_fn=log,
            )

        elif kind == "posttrain_dpo":
            from fit.posttrain.dpo import run_dpo

            result = run_dpo(
                project_dir,
                params,
                project_config=config,
                progress_cb=sink,
                control_file=control_path,
                log_fn=log,
            )

        elif kind == "posttrain_compare":
            from fit.posttrain.chat import compare_checkpoints

            result = compare_checkpoints(
                project_dir,
                checkpoints=list(params.get("checkpoints") or []),
                prompts=list(params.get("prompts") or []),
                template=params.get("template"),
                use_checkpoint_template=bool(params.get("use_checkpoint_template", True)),
                system_prompt=params.get("system_prompt"),
                generation=params.get("generation"),
                persist=bool(params.get("persist", True)),
                progress_cb=sink,
                control_file=control_path,
            )

        elif kind == "posttrain_import_hf":
            from fit.posttrain.pretrained import import_pretrained_hf

            result = import_pretrained_hf(
                project_dir,
                source=str(params["source"]),
                source_kind=params.get("source_kind", "hf_hub"),
                name=params.get("name"),
                max_seq_len=int(params.get("max_seq_len", 2048)),
                progress_cb=sink,
            )

        elif kind == "posttrain_qat":
            from fit.posttrain.qat import run_qat

            result = run_qat(
                project_dir,
                params,
                progress_cb=sink,
                control_file=control_path,
                log_fn=log,
            )

        elif kind == "posttrain_prune":
            from fit.posttrain.pruning import run_prune

            result = run_prune(
                project_dir,
                params,
                progress_cb=sink,
                control_file=control_path,
                log_fn=log,
            )

        elif kind == "posttrain_arch_adapt":
            from fit.posttrain.arch_adapt import run_arch_adapt

            result = run_arch_adapt(
                project_dir,
                params,
                progress_cb=sink,
                control_file=control_path,
                log_fn=log,
            )

        else:
            raise ValueError(f"Unsupported detached worker job kind {kind!r}")

        final_state = (
            result.get("status", "completed")
            if isinstance(result, dict)
            and kind
            in (
                "train",
                "posttrain_sft",
                "posttrain_dpo",
                "posttrain_compare",
                "posttrain_qat",
                "posttrain_prune",
                "posttrain_arch_adapt",
            )
            else "completed"
        )
        now_ts = time.time()
        prev_prog = dict(status_obj.get("progress") or {})
        if final_state == "paused":
            prev_prog.update(
                {
                    "phase": "paused",
                    "phase_label": "Paused",
                    "message": "Training paused cleanly at checkpoint",
                    "eta_s": None,
                    "indeterminate": False,
                    "updated_at": now_ts,
                }
            )
        elif final_state == "cancelled":
            prev_prog.update(
                {
                    "phase": "cancelled",
                    "phase_label": "Cancelled",
                    "message": prev_prog.get("message") or "Cancelled cleanly by user",
                    "eta_s": 0.0,
                    "indeterminate": False,
                    "elapsed_s": round(max(0.0, now_ts - started_ts), 2),
                    "updated_at": now_ts,
                }
            )
        else:
            prev_prog.update(
                {
                    "phase": "completed",
                    "phase_label": "Completed",
                    "phase_pct": 100.0,
                    "overall_pct": 100.0,
                    "eta_s": 0.0,
                    "indeterminate": False,
                    "elapsed_s": round(max(0.0, now_ts - started_ts), 2),
                    "updated_at": now_ts,
                    "message": prev_prog.get("message") or f"Completed {kind}",
                }
            )
        status_obj.update(
            status=final_state,
            updated_at=now_ts,
            finished_at=now_ts,
            progress=prev_prog,
            result=result,
        )
        _atomic_write_json(status_path, status_obj)
        _append_jsonl(
            events_path,
            {"channel": "jobs", "run_id": run_id, "ts": now_ts, "payload": status_obj},
        )
        logger.log("INFO", f"Completed {kind} worker with status={final_state}")
        return status_obj

    except Exception as exc:  # noqa: BLE001
        if reporter and isinstance(exc, InterruptedError):
            now_ts = time.time()
            status_obj.update(status="cancelled", updated_at=now_ts, finished_at=now_ts)
            status_obj["progress"].update(phase="cancelled", phase_label="Cancelled", message=str(exc))
            _atomic_write_json(status_path, status_obj)
            _append_jsonl(events_path, {"channel":"jobs","run_id":run_id,"ts":now_ts,"payload":status_obj})
            logger.log("INFO", str(exc))
            return status_obj
        tb = traceback.format_exc()
        hw_diag = hardware.probe(
            cfg.experiment.device if cfg else "cpu",
            live=True,
        )
        err_payload = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": tb,
            "hardware": hw_diag,
        }
        now_ts = time.time()
        prev_prog = dict(status_obj.get("progress") or {})
        prev_prog.update(
            {
                "phase": "failed",
                "phase_label": "Failed",
                "message": str(exc),
                "eta_s": None,
                "indeterminate": False,
                "elapsed_s": round(max(0.0, now_ts - started_ts), 2),
                "updated_at": now_ts,
            }
        )
        status_obj.update(
            status="failed",
            updated_at=now_ts,
            finished_at=now_ts,
            progress=prev_prog,
            error=err_payload,
        )
        _atomic_write_json(status_path, status_obj)
        _append_jsonl(
            events_path,
            {"channel": "jobs", "run_id": run_id, "ts": now_ts, "payload": status_obj},
        )
        logger.log("ERROR", f"Worker failed ({type(exc).__name__}): {exc}", err_payload)
        return status_obj


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="FIT detached worker runner")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--job-file", type=Path, help="Legacy detached job JSON")
    mode.add_argument("--job-spec", type=Path, help="Portable job_spec.json with sibling fit.yaml")
    parser.add_argument("--project-dir", type=Path, default=Path.cwd(), help="Mounted FIT workspace")
    args = parser.parse_args(argv)
    if args.job_spec:
        from fit.workers.portable import run_bundle

        res = run_bundle(args.job_spec, args.project_dir)
    else:
        res = run_job_file(args.job_file)
    if res.get("status") == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
