"""Crash-resumable deterministic Trainer with atomic checkpoints, watchdogs, and Tier 0-3 telemetry."""

from __future__ import annotations

import json
import math
import os
import random
import signal
import time
import uuid
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tokenizers import Tokenizer

from fit.config.composer import dump_yaml
from fit.config.schema import FitConfig
from fit.core import hardware, lineage
from fit.core.progress import ProgressCallback, _finite_float, _sanitize_value
from fit.core.storage_paths import resolve_storage_paths
from fit.data.holdout import (
    VALIDATION_BINDING_FILENAME,
    CompositeHoldoutFilter,
    HoldoutFilter,
    VerifiedValidationBinding,
    resolve_checkpoint_holdout_filter,
    verify_validation_binding,
)
from fit.data.packer import (
    compute_document_ids,
    compute_document_ids_from_index,
    open_shard_memmap,
    read_shard_index,
)
from fit.modeling.calculator import estimate_flops_per_token
from fit.modeling.kernels import KernelDispatch
from fit.modeling.transformer import DecoderOnlyLM
from fit.optim.normuon import apply_qk_clip
from fit.optim.router import build_optimizer
from fit.optim.schedules import BaseSchedule, WSDSchedule, build_schedule
from fit.runtime.flight_recorder import FlightRecorder
from fit.telemetry.collector import (
    TelemetryCollector,
    capture_layer_weights_cpu,
    compute_component_grad_norms,
    compute_layer_grad_norms_and_weight_rms,
)
from fit.telemetry.eval_suite import evaluate_probe_prompts, evaluate_val_splits
from fit.telemetry.storage import TelemetryStorage


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _capture_rng_state(device: torch.device) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if device.type == "cuda":
        state["torch_cuda"] = torch.cuda.get_rng_state(device)
    return state


def _restore_rng_state(state: dict[str, Any], device: torch.device) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if device.type == "cuda" and "torch_cuda" in state:
        torch.cuda.set_rng_state(state["torch_cuda"], device=device)


class PackedShardLoader:
    """Deterministic resumable sequential dataloader over `shard_*.bin` + `.idx` files."""

    def __init__(
        self,
        pack_dir: Path,
        *,
        seq_len: int,
        dtype_name: str = "uint16",
        doc_boundary_mask: bool = True,
        bos_id: int = 0,
        eos_id: int = 1,
        pad_id: int = 2,
    ) -> None:
        self.pack_dir = Path(pack_dir)
        self.seq_len = int(seq_len)
        self.dtype_name = str(dtype_name)
        self.doc_boundary_mask = bool(doc_boundary_mask)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.pad_id = int(pad_id)

        self.shards = sorted(self.pack_dir.glob("shard_*.bin"))
        if not self.shards:
            raise FileNotFoundError(f"No packed training shards (shard_*.bin) in {self.pack_dir}")

        self.epoch = 0
        self.shard_idx = 0
        self.seq_idx = 0

        self._cur_mmap: np.ndarray | None = None
        self._cur_recs: list[dict[str, Any]] | None = None
        self._load_shard(self.shard_idx)

    def _load_shard(self, shard_idx: int) -> None:
        shard_path = self.shards[shard_idx]
        self._cur_mmap = open_shard_memmap(shard_path, seq_len=self.seq_len, dtype=self.dtype_name)
        idx_path = shard_path.with_suffix(".idx")
        if idx_path.exists():
            _, recs, _ = read_shard_index(idx_path)
            self._cur_recs = recs
        else:
            self._cur_recs = None

    def state_dict(self) -> dict[str, int]:
        return {
            "epoch": self.epoch,
            "shard_idx": self.shard_idx,
            "seq_idx": self.seq_idx,
        }

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.epoch = int(state["epoch"])
        self.shard_idx = int(state["shard_idx"]) % len(self.shards)
        self._load_shard(self.shard_idx)
        assert self._cur_mmap is not None
        self.seq_idx = min(int(state["seq_idx"]), int(self._cur_mmap.shape[0]))
        if self.seq_idx >= int(self._cur_mmap.shape[0]):
            self._advance_shard()

    def _advance_shard(self) -> None:
        self.seq_idx = 0
        self.shard_idx += 1
        if self.shard_idx >= len(self.shards):
            self.shard_idx = 0
            self.epoch += 1
        self._load_shard(self.shard_idx)

    def next_micro_batch(self, micro_batch_size: int, device: torch.device) -> dict[str, Any]:
        rows: list[np.ndarray] = []
        doc_rows: list[np.ndarray] = []
        coords: list[dict[str, Any]] = []

        for _ in range(max(1, int(micro_batch_size))):
            assert self._cur_mmap is not None
            if self.seq_idx >= int(self._cur_mmap.shape[0]):
                self._advance_shard()
                assert self._cur_mmap is not None

            shard_path = self.shards[self.shard_idx]
            row = np.asarray(self._cur_mmap[self.seq_idx], dtype=np.int64)
            docs_meta: list[dict[str, Any]] = []
            if self._cur_recs is not None and self.seq_idx < len(self._cur_recs):
                rec = self._cur_recs[self.seq_idx]
                docs_meta = list(rec.get("docs", []))
                doc_ids_row = np.asarray(
                    compute_document_ids_from_index(rec, self.seq_len), dtype=np.int64
                )
            else:
                doc_ids_row = np.asarray(
                    compute_document_ids(
                        row, bos_id=self.bos_id, pad_id=self.pad_id, eos_id=self.eos_id
                    ),
                    dtype=np.int64,
                )

            rows.append(row)
            doc_rows.append(doc_ids_row)
            coords.append(
                {
                    "shard": shard_path.name,
                    "seq_idx": self.seq_idx,
                    "epoch": self.epoch,
                    "docs": docs_meta,
                }
            )
            self.seq_idx += 1

        batch_np = np.stack(rows, axis=0)
        doc_np = np.stack(doc_rows, axis=0)

        input_ids = torch.from_numpy(batch_np[:, :-1]).to(device=device, dtype=torch.long)
        targets = torch.from_numpy(batch_np[:, 1:]).to(device=device, dtype=torch.long)
        in_docs = torch.from_numpy(doc_np[:, :-1]).to(device=device, dtype=torch.long)
        tgt_docs = torch.from_numpy(doc_np[:, 1:]).to(device=device, dtype=torch.long)

        if self.doc_boundary_mask:
            valid = (tgt_docs >= 0) & (in_docs == tgt_docs) & (targets != self.pad_id)
        else:
            valid = targets != self.pad_id
        masked_targets = torch.where(valid, targets, torch.full_like(targets, -100))

        return {
            "input_ids": input_ids,
            "targets": masked_targets,
            "doc_ids": in_docs if self.doc_boundary_mask else None,
            "coords": coords,
        }


class Trainer:
    """Crash-resumable pretraining loop with atomic checkpointing and Tier 0-3 telemetry."""

    def __init__(
        self,
        project_dir: Path,
        config: FitConfig | dict[str, Any],
        *,
        pack_dir: Path | None = None,
        tokenizer_path: Path,
        data_mode: str = "packed",
        run_id: str | None = None,
        resume_checkpoint: Path | None = None,
        cooldown_branch: dict[str, Any] | None = None,
        max_steps: int | None = None,
        control_file: Path | None = None,
        events_path: Path | None = None,
        log_fn: Callable[[str, str, dict[str, Any] | None], None] | None = None,
        progress_cb: ProgressCallback | None = None,
        install_signal_handlers: bool = True,
    ) -> None:
        self.project_dir = Path(project_dir).resolve()
        self.cfg = (
            config if isinstance(config, FitConfig) else FitConfig.model_validate(dict(config))
        )
        self.pack_dir = Path(pack_dir).resolve() if pack_dir is not None else None
        self.data_mode = str(
            data_mode or ("packed" if self.pack_dir is not None else "streaming_parquet")
        )
        self.tokenizer_path = Path(tokenizer_path).resolve()
        self.run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"
        self.max_steps = max_steps
        self.control_file = Path(control_file) if control_file is not None else None
        self.events_path = Path(events_path) if events_path is not None else None
        self._log_fn = log_fn
        self._progress_cb = progress_cb
        self._progress_state: dict[str, Any] = {}
        self._cooldown_branch = cooldown_branch

        self.device = torch.device(self.cfg.experiment.device)
        if self.device.type == "cuda":
            hw = hardware.probe(self.cfg.experiment.device, live=False)
            if not hw.get("available"):
                raise RuntimeError(
                    f"Device {self.cfg.experiment.device!r} is unavailable: {hw.get('error', 'unknown')}"
                )

        # Deterministic seed initialization
        seed = int(self.cfg.experiment.seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        specials = self.cfg.data.tokenizer.special_tokens
        self.bos_id = int(self.tokenizer.token_to_id(specials[0]) or 0)
        self.eos_id = int(self.tokenizer.token_to_id(specials[1]) or 1)
        self.pad_id = int(self.tokenizer.token_to_id(specials[2]) or 2)

        self.dispatch = KernelDispatch.from_config(self.cfg, self.device)
        self.model = DecoderOnlyLM(self.cfg, kernel_dispatch=self.dispatch)
        self.dispatch.apply_to_model(self.model)

        self.optimizer = build_optimizer(self.model, self.cfg)
        self.schedule: BaseSchedule = build_schedule(self.cfg)
        self._validation_binding: VerifiedValidationBinding | None = None
        self._active_holdout_filters: list[HoldoutFilter] = []
        self.loader: Any = None

        try:
            if self.data_mode == "streaming_parquet":
                from fit.data.pipeline import resolve_sources
                from fit.runtime.streaming_loader import StreamingParquetLoader

                val_dir = self.pack_dir
                if val_dir is None:
                    tok_dir = self.tokenizer_path.parent
                    if (
                        any(tok_dir.glob("val_*.bin"))
                        or (tok_dir / VALIDATION_BINDING_FILENAME).is_file()
                    ):
                        val_dir = tok_dir
                        self.pack_dir = val_dir

                cleaners_dump = [c.model_dump(mode="python") for c in self.cfg.data.cleaners]
                eval_splits_configured = bool(self.cfg.telemetry_and_watchdog.eval_val_splits)

                if val_dir is not None:
                    self._validation_binding = verify_validation_binding(
                        val_dir,
                        tokenizer_path=self.tokenizer_path,
                        cleaners=cleaners_dump,
                        language_preset=self.cfg.presets.language,
                        require_binding=True,
                        require_cleaner_match=True,
                        data_mode="streaming_parquet",
                    )
                elif eval_splits_configured:
                    raise ValueError(
                        "Direct Parquet streaming training requires a bound validation and holdout "
                        f"exclusion artifact ({VALIDATION_BINDING_FILENAME} + holdout_filter.bin) "
                        "when telemetry_and_watchdog.eval_val_splits is configured. No bound "
                        "validation directory was found; run prepare(until='tokenizer_streaming') "
                        "(or prepare(until='pack')) to build leak-free tokenizer, validation "
                        "shards, and exclusion filter, or set eval_val_splits=[] to train without "
                        "validation."
                    )

                filter_paths: list[Path] = []
                if self._validation_binding is not None:
                    filter_paths.append(self._validation_binding.filter_path)
                if self.cfg.experiment.parent_checkpoint:
                    parent_ckpt = Path(str(self.cfg.experiment.parent_checkpoint))
                    if not parent_ckpt.is_absolute():
                        parent_ckpt = (self.project_dir / parent_ckpt).resolve()
                    parent_filter_path, _ = resolve_checkpoint_holdout_filter(
                        parent_ckpt, project_dir=self.project_dir
                    )
                    if parent_filter_path is not None and parent_filter_path not in filter_paths:
                        filter_paths.append(parent_filter_path)

                for fpath in filter_paths:
                    self._active_holdout_filters.append(HoldoutFilter(fpath))

                active_filter: HoldoutFilter | CompositeHoldoutFilter | None
                if len(self._active_holdout_filters) == 1:
                    active_filter = self._active_holdout_filters[0]
                elif len(self._active_holdout_filters) > 1:
                    active_filter = CompositeHoldoutFilter(
                        self._active_holdout_filters, owns_filters=False
                    )
                else:
                    active_filter = None

                resolved_sources = resolve_sources(
                    [s.model_dump() for s in self.cfg.data.sources], self.project_dir
                )
                self.loader = StreamingParquetLoader(
                    resolved_sources,
                    tokenizer=self.tokenizer,
                    cleaners=cleaners_dump,
                    language_preset=self.cfg.presets.language,
                    seq_len=int(self.cfg.data.packing.seq_len),
                    doc_boundary_mask=bool(self.cfg.data.packing.doc_boundary_mask),
                    bos_id=self.bos_id,
                    eos_id=self.eos_id,
                    pad_id=self.pad_id,
                    seed=int(self.cfg.experiment.seed),
                    holdout_filter=active_filter,
                    validation_binding_sha256=(
                        self._validation_binding.binding_sha256
                        if self._validation_binding is not None
                        else None
                    ),
                    holdout_filter_sha256=(
                        self._validation_binding.filter_sha256
                        if self._validation_binding is not None
                        else (
                            active_filter.sha256
                            if isinstance(active_filter, HoldoutFilter)
                            else None
                        )
                    ),
                )
                if self.loader.skipped_cleaners:
                    self._log(
                        "INFO",
                        f"Streaming Parquet mode active (skipped stateful cleaners: {', '.join(self.loader.skipped_cleaners)})",
                        None,
                    )
                if self._validation_binding is not None:
                    self._log(
                        "INFO",
                        (
                            f"Durable holdout exclusion active ({len(self._active_holdout_filters)} filter(s), "
                            f"{sum(f.cleaned_count for f in self._active_holdout_filters):,} cleaned + "
                            f"{sum(f.raw_count for f in self._active_holdout_filters):,} raw canonical digests)"
                        ),
                        {"val_dir": str(self._validation_binding.val_dir)},
                    )
            else:
                if self.pack_dir is None:
                    raise FileNotFoundError(
                        f"No packed shard artifacts found in {self.project_dir}; run prepare first"
                    )
                self._validation_binding = verify_validation_binding(
                    self.pack_dir,
                    tokenizer_path=self.tokenizer_path,
                    require_binding=False,
                    require_cleaner_match=False,
                    data_mode="packed",
                )
                self.loader = PackedShardLoader(
                    self.pack_dir,
                    seq_len=int(self.cfg.data.packing.seq_len),
                    dtype_name=str(self.cfg.data.packing.dtype),
                    doc_boundary_mask=bool(self.cfg.data.packing.doc_boundary_mask),
                    bos_id=self.bos_id,
                    eos_id=self.eos_id,
                    pad_id=self.pad_id,
                )

            # Batch sizing
            seq_len = int(self.cfg.data.packing.seq_len)
            target_tokens = int(self.cfg.optimizer.batch.target_tokens_per_step)
            mbs_cfg = self.cfg.optimizer.batch.micro_batch_size
            if mbs_cfg == "auto":
                self.micro_batch_size = min(4, max(1, target_tokens // seq_len))
            else:
                self.micro_batch_size = int(mbs_cfg)
            self.grad_accum_steps = max(1, target_tokens // (self.micro_batch_size * seq_len))
            self.tokens_per_step = self.micro_batch_size * seq_len * self.grad_accum_steps

            tw = self.cfg.telemetry_and_watchdog
            self.verbosity = int(self.cfg.experiment.verbosity)
            self.flight_recorder = FlightRecorder(
                max_steps=int(tw.flight_recorder_steps),
                spike_sigma_threshold=float(tw.spike_sigma_threshold),
                max_consecutive_nans=int(tw.max_consecutive_nans),
            )

            self.step = 0
            self.tokens_seen = 0
            self.elapsed_prior_s = 0.0
            self.grad_clip_events = 0
            self.parent_checkpoint_id: str | None = None
            self.last_checkpoint_dir: Path | None = None
            self.last_checkpoint_id: str | None = None

            self._pause_requested = False
            self._milestone_requested = False
            self._eager_probe_requested = False
            self._profiler_steps_remaining = 0

            if resume_checkpoint is not None:
                self._load_checkpoint(
                    Path(resume_checkpoint),
                    branch_cooldown=cooldown_branch,
                )
        except Exception:
            self._close_resources()
            raise

        storage_paths = resolve_storage_paths(self.project_dir, self.cfg)
        self.checkpoints_dir = Path(storage_paths["checkpoints_dir"]) / self.run_id
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir = self.project_dir / "runs" / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_jsonl_path = self.run_dir / "metrics.jsonl"

        self.storage = TelemetryStorage(
            self.project_dir / "fit.db", metrics_jsonl_path=self.metrics_jsonl_path
        )
        self.project_id = lineage.register_project(
            self.storage.conn, self.project_dir, self.cfg.model_dump(mode="python")
        )
        self.collector = TelemetryCollector(
            self.storage, self.run_id, self.cfg, events_path=self.events_path
        )

        env_info = hardware.environment(self.cfg.experiment.device)
        env_info["active_kernels"] = self.dispatch.active_kernels()
        env_info["kernel_dispatch"] = self.dispatch.report()
        env_info["optimizer_routing"] = self.optimizer.routing_summary

        mode = "cooldown_branch" if cooldown_branch else self.cfg.experiment.mode
        existing_run = self.storage.get_run(self.run_id)
        if existing_run is None:
            self.storage.create_run(
                run_id=self.run_id,
                project_id=self.project_id,
                name=self.cfg.experiment.run_name,
                mode=mode,
                model_preset=self.cfg.presets.model,
                language_preset=self.cfg.presets.language,
                status="running",
                parent_checkpoint_id=self.parent_checkpoint_id,
                device=self.cfg.experiment.device,
                pid=os.getpid(),
                config_yaml=dump_yaml(self.cfg),
                env=env_info,
                git_diff="",
            )
        else:
            self.storage.update_run_status(self.run_id, "running", pid=os.getpid())

        self._prev_sigint = None
        self._prev_sigterm = None
        if install_signal_handlers:
            try:
                self._prev_sigint = signal.getsignal(signal.SIGINT)
                signal.signal(signal.SIGINT, self._handle_signal)
                if hasattr(signal, "SIGTERM"):
                    self._prev_sigterm = signal.getsignal(signal.SIGTERM)
                    signal.signal(signal.SIGTERM, self._handle_signal)
            except ValueError:
                # Signal handlers can only be registered on the main thread
                pass

    def _handle_signal(self, signum: int, _frame: Any) -> None:
        self._pause_requested = True
        self._log("WARN", f"Received OS signal {signum}; pausing after current step", None)

    def _restore_signal_handlers(self) -> None:
        try:
            if self._prev_sigint is not None:
                signal.signal(signal.SIGINT, self._prev_sigint)
            if self._prev_sigterm is not None and hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, self._prev_sigterm)
        except ValueError:
            pass

    def _close_resources(self) -> None:
        if self.loader is not None and hasattr(self.loader, "close"):
            self.loader.close()
        for hf in self._active_holdout_filters:
            hf.close()
        self._active_holdout_filters.clear()

    def _log(self, level: str, message: str, extra: dict[str, Any] | None = None) -> None:
        if self._log_fn is not None:
            self._log_fn(level, message, extra)

    def _emit_progress(
        self,
        *,
        phase: str,
        phase_label: str,
        message: str,
        current: float | None = None,
        total: float | None = None,
        unit: str = "steps",
        phase_pct: float | None = None,
        overall_pct: float | None = None,
        rate: float | None = None,
        elapsed_s: float | None = None,
        phase_elapsed_s: float | None = None,
        eta_s: float | None = None,
        indeterminate: bool = False,
        details: dict[str, Any] | None = None,
        force: bool = False,
    ) -> None:
        if self._progress_cb is None:
            return
        prev = self._progress_state
        payload: dict[str, Any] = {
            "phase": phase,
            "phase_label": phase_label,
            "step_index": 1,
            "step_total": 1,
            "message": message,
            "current": _finite_float(
                current if current is not None else prev.get("current"), digits=3
            ),
            "total": _finite_float(total if total is not None else prev.get("total"), digits=3),
            "unit": unit,
            "phase_pct": _finite_float(
                phase_pct if phase_pct is not None else prev.get("phase_pct"), digits=2
            ),
            "overall_pct": _finite_float(
                overall_pct if overall_pct is not None else prev.get("overall_pct"), digits=2
            ),
            "rate": _finite_float(rate if rate is not None else prev.get("rate"), digits=4),
            "elapsed_s": _finite_float(
                elapsed_s if elapsed_s is not None else prev.get("elapsed_s"), digits=2
            ),
            "phase_elapsed_s": _finite_float(
                phase_elapsed_s if phase_elapsed_s is not None else prev.get("phase_elapsed_s"),
                digits=2,
            ),
            "eta_s": _finite_float(eta_s if eta_s is not None else prev.get("eta_s"), digits=2),
            "eta_scope": "job",
            "indeterminate": bool(indeterminate),
            "details": _sanitize_value(
                details if details is not None else (prev.get("details") or {})
            ),
            "updated_at": time.time(),
        }
        if force:
            payload["_force"] = True
        self._progress_state = payload
        self._progress_cb(payload)

    def _poll_control_file(self) -> None:
        if self.control_file is None or not self.control_file.exists():
            return
        try:
            raw = self.control_file.read_text(encoding="utf-8")
            cmd = json.loads(raw)
        except (OSError, json.JSONDecodeError):
            return
        action = str(cmd.get("action", "")).strip()
        try:
            self.control_file.unlink(missing_ok=True)
        except OSError:
            pass

        if action == "pause":
            self._pause_requested = True
            self._log("INFO", "Control action received: pause", cmd)
        elif action == "save_milestone":
            self._milestone_requested = True
            self._log("INFO", "Control action received: save_milestone", cmd)
        elif action == "trigger_eager_probe":
            self._eager_probe_requested = True
            self._log("INFO", "Control action received: trigger_eager_probe", cmd)
        elif action == "capture_profiler_trace":
            self._profiler_steps_remaining = max(1, int(cmd.get("steps", 5)))
            self._log("INFO", "Control action received: capture_profiler_trace", cmd)
        elif action == "update_verbosity":
            v = int(cmd.get("verbosity", self.verbosity))
            if v in (0, 1, 2, 3):
                self.verbosity = v
                self._log("INFO", f"Updated verbosity to v{v}", {"verbosity": v})

    def _check_thermal_watchdog(self) -> None:
        if self.device.type != "cuda":
            return
        tw = self.cfg.telemetry_and_watchdog
        probe = hardware.probe(self.cfg.experiment.device, live=True)
        temp = probe.get("temperature_c")
        if temp is None or float(temp) < float(tw.thermal_pause_c):
            return
        self._log(
            "WARN",
            f"Thermal watchdog triggered ({temp}C >= {tw.thermal_pause_c}C); pausing until <= {tw.thermal_resume_c}C",
            {"temperature_c": temp},
        )
        self.storage.update_run_status(self.run_id, "thermal_paused", pid=os.getpid())
        while not self._pause_requested:
            self._poll_control_file()
            time.sleep(1.0)
            probe = hardware.probe(self.cfg.experiment.device, live=True)
            cur_t = probe.get("temperature_c")
            self._emit_progress(
                phase="thermal_pause",
                phase_label="Thermal Watchdog Pause",
                message=(
                    f"GPU {cur_t}°C >= {tw.thermal_pause_c}°C — cooling to <= {tw.thermal_resume_c}°C…"
                ),
                force=True,
            )
            if cur_t is None or float(cur_t) <= float(tw.thermal_resume_c):
                break
        self.storage.update_run_status(self.run_id, "running", pid=os.getpid())

    def _save_checkpoint(
        self,
        *,
        is_milestone: bool = False,
        val_bpb: dict[str, float] | None = None,
    ) -> tuple[str, Path]:
        ckpt_id = f"ckpt_{self.run_id}_s{self.step:08d}"
        target_dir = self.checkpoints_dir / f"step_{self.step:08d}"
        tmp_dir = self.checkpoints_dir / f".tmp_{self.step:08d}_{os.getpid()}"
        if tmp_dir.exists():
            import shutil

            shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        torch.save(self.model.state_dict(), tmp_dir / "model.pt")
        torch.save(self.optimizer.state_dict(), tmp_dir / "optimizer.pt")
        torch.save(_capture_rng_state(self.device), tmp_dir / "rng_state.pt")
        (tmp_dir / "config.resolved.yaml").write_text(dump_yaml(self.cfg), encoding="utf-8")

        state = {
            "checkpoint_id": ckpt_id,
            "run_id": self.run_id,
            "parent_id": self.parent_checkpoint_id,
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "wall_time_s": self.elapsed_prior_s,
            "phase": self.schedule.phase(self.tokens_seen),
            "grad_clip_events": self.grad_clip_events,
            "loader_state": self.loader.state_dict(),
            "validation_binding": (
                self._validation_binding.to_checkpoint_dict(self.project_dir)
                if self._validation_binding is not None
                else None
            ),
            "cooldown_branch": self._cooldown_branch,
            "val_bpb": val_bpb or {},
        }
        (tmp_dir / "trainer_state.json").write_text(
            json.dumps(state, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )

        if target_dir.exists():
            import shutil

            shutil.rmtree(target_dir, ignore_errors=True)
        tmp_dir.rename(target_dir)

        disk_bytes = _dir_size_bytes(target_dir)
        self.storage.record_checkpoint(
            checkpoint_id=ckpt_id,
            run_id=self.run_id,
            step=self.step,
            tokens_seen=self.tokens_seen,
            phase=state["phase"],
            path=target_dir.relative_to(self.project_dir).as_posix()
            if target_dir.is_relative_to(self.project_dir)
            else str(target_dir),
            parent_id=self.last_checkpoint_id or self.parent_checkpoint_id,
            val_bpb=val_bpb or {},
            disk_bytes=disk_bytes,
            is_milestone=is_milestone,
        )
        self.last_checkpoint_dir = target_dir
        self.last_checkpoint_id = ckpt_id
        self._prune_rolling_checkpoints()
        self._log(
            "INFO",
            f"Saved atomic checkpoint {ckpt_id} at step {self.step}",
            {"path": str(target_dir), "checkpoint_path": str(target_dir), "step": self.step, "val_bpb": val_bpb},
        )
        return ckpt_id, target_dir

    def _prune_rolling_checkpoints(self) -> None:
        keep = int(self.cfg.telemetry_and_watchdog.keep_rolling_checkpoints)
        rows = self.storage.list_checkpoints(self.run_id)
        rolling = [r for r in rows if not int(r.get("is_milestone", 0))]
        if len(rolling) <= keep:
            return
        import shutil

        for old in rolling[: len(rolling) - keep]:
            p = Path(old["path"])
            if not p.is_absolute():
                p = self.project_dir / p
            if p.exists() and p != self.last_checkpoint_dir:
                shutil.rmtree(p, ignore_errors=True)
                self.storage.conn.execute("DELETE FROM checkpoints WHERE id = ?", (old["id"],))
        self.storage.conn.commit()

    def _load_checkpoint(
        self,
        ckpt_dir: Path,
        *,
        branch_cooldown: dict[str, Any] | None = None,
    ) -> None:
        state_path = ckpt_dir / "trainer_state.json"
        if not state_path.exists():
            raise FileNotFoundError(f"Checkpoint missing trainer_state.json: {ckpt_dir}")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        ckpt_binding = state.get("validation_binding")
        ckpt_loader_state = state.get("loader_state") or {}

        if self.data_mode == "streaming_parquet":
            if (
                ckpt_loader_state.get("mode") == "streaming_parquet"
                and ckpt_binding is None
                and (
                    self._validation_binding is not None
                    or bool(self.cfg.telemetry_and_watchdog.eval_val_splits)
                )
            ):
                raise ValueError(
                    f"Cannot resume unsafe legacy streaming_parquet checkpoint {ckpt_dir}: "
                    "this checkpoint predates durable holdout exclusion, so its weights may "
                    "already have been trained on held-out validation documents. Continuing with "
                    "validation would produce misleading val_bpb. Rebuild leak-free artifacts via "
                    "prepare(until='tokenizer_streaming') and start a fresh run (or set "
                    "telemetry_and_watchdog.eval_val_splits=[] to continue without validation)."
                )
            if isinstance(ckpt_binding, dict) and self._validation_binding is not None:
                if (
                    ckpt_binding.get("tokenizer_sha256")
                    != self._validation_binding.tokenizer_sha256
                ):
                    raise ValueError(
                        f"Cannot resume checkpoint {ckpt_dir}: checkpoint tokenizer SHA-256 "
                        f"({str(ckpt_binding.get('tokenizer_sha256'))[:12]}) does not match active "
                        f"tokenizer ({self._validation_binding.tokenizer_sha256[:12]})."
                    )
                if (
                    ckpt_binding.get("holdout_filter_sha256")
                    != self._validation_binding.filter_sha256
                ):
                    raise ValueError(
                        f"Cannot resume streaming checkpoint {ckpt_dir}: checkpoint holdout filter "
                        f"({str(ckpt_binding.get('holdout_filter_sha256'))[:12]}) does not match "
                        f"active holdout filter ({self._validation_binding.filter_sha256[:12]}). "
                        "Resuming against a different holdout set can leak prior training data "
                        "into validation."
                    )
                if (
                    ckpt_binding.get("binding_sha256") is not None
                    and ckpt_binding.get("binding_sha256")
                    != self._validation_binding.binding_sha256
                ):
                    raise ValueError(
                        f"Cannot resume streaming checkpoint {ckpt_dir}: validation binding changed "
                        f"({str(ckpt_binding.get('binding_sha256'))[:12]} != "
                        f"{self._validation_binding.binding_sha256[:12]}). Resume with the original "
                        "bound validation artifact or start a fresh run."
                    )
                if (
                    ckpt_binding.get("cleaner_fingerprint") is not None
                    and ckpt_binding.get("cleaner_fingerprint")
                    != self._validation_binding.cleaner_fingerprint
                ):
                    raise ValueError(
                        f"Cannot resume streaming checkpoint {ckpt_dir}: cleaner pipeline changed "
                        "since checkpoint creation. Restore matching cleaners or rebuild validation."
                    )
        elif (
            isinstance(ckpt_binding, dict)
            and self._validation_binding is not None
            and ckpt_binding.get("tokenizer_sha256") != self._validation_binding.tokenizer_sha256
        ):
            raise ValueError(
                f"Cannot resume packed checkpoint {ckpt_dir}: checkpoint tokenizer SHA-256 "
                f"({str(ckpt_binding.get('tokenizer_sha256'))[:12]}) does not match active "
                f"tokenizer ({self._validation_binding.tokenizer_sha256[:12]})."
            )

        model_sd = torch.load(ckpt_dir / "model.pt", map_location=self.device, weights_only=True)
        self.model.load_state_dict(model_sd)
        self.dispatch.apply_to_model(self.model)

        opt_path = ckpt_dir / "optimizer.pt"
        if opt_path.exists():
            opt_sd = torch.load(opt_path, map_location="cpu", weights_only=False)
            self.optimizer.load_state_dict(opt_sd)

        rng_path = ckpt_dir / "rng_state.pt"
        if rng_path.exists():
            rng_sd = torch.load(rng_path, map_location="cpu", weights_only=False)
            _restore_rng_state(rng_sd, self.device)

        if "loader_state" in state:
            self.loader.load_state_dict(state["loader_state"])

        self.step = int(state.get("step", 0))
        self.tokens_seen = int(state.get("tokens_seen", 0))
        self.elapsed_prior_s = float(state.get("wall_time_s", 0.0))
        self.grad_clip_events = int(state.get("grad_clip_events", 0))
        self.parent_checkpoint_id = state.get("checkpoint_id")
        self.last_checkpoint_dir = ckpt_dir
        self.last_checkpoint_id = state.get("checkpoint_id")

        if branch_cooldown is not None:
            cd_tokens = int(branch_cooldown["cooldown_tokens"])
            decay_shape = str(branch_cooldown.get("decay_shape", "cosine"))
            min_lr_ratio = branch_cooldown.get("min_lr_ratio")
            if isinstance(self.schedule, WSDSchedule):
                self.schedule = self.schedule.branch_cooldown(
                    from_tokens=self.tokens_seen,
                    cooldown_tokens=cd_tokens,
                    decay_shape=decay_shape,  # type: ignore[arg-type]
                    min_lr_ratio=min_lr_ratio,
                )
            else:
                self.schedule = WSDSchedule(
                    total_tokens=self.tokens_seen + cd_tokens,
                    warmup_tokens=0,
                    decay_fraction=1.0,
                    min_lr_ratio=float(
                        min_lr_ratio
                        if min_lr_ratio is not None
                        else self.cfg.optimizer.schedule.min_lr_ratio
                    ),
                    decay_shape=decay_shape,  # type: ignore[arg-type]
                    branch_start_tokens=self.tokens_seen,
                )

    def _run_profiler_window(self, steps: int = 5) -> str | None:
        traces_dir = self.run_dir / "traces"
        traces_dir.mkdir(parents=True, exist_ok=True)
        trace_path = traces_dir / f"trace_step_{self.step:08d}.json"
        activities = [torch.profiler.ProfilerActivity.CPU]
        if self.device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=activities, record_shapes=True) as prof:
            for _ in range(steps):
                mb = self.loader.next_micro_batch(self.micro_batch_size, self.device)
                out = self.model(mb["input_ids"], targets=mb["targets"], doc_ids=mb["doc_ids"])
                if out.loss is not None:
                    out.loss.backward()
                self.optimizer.zero_grad(set_to_none=True)
                prof.step()
        prof.export_chrome_trace(str(trace_path))
        self._log(
            "INFO", f"Exported Chrome profiler trace to {trace_path}", {"trace": str(trace_path)}
        )
        return str(trace_path)

    def train(self) -> dict[str, Any]:
        """Run training until token budget, `max_steps`, pause signal, or unrecoverable NaN."""
        tw = self.cfg.telemetry_and_watchdog
        total_tokens = int(self.schedule.total_tokens)
        flops_per_tok = float(estimate_flops_per_token(self.cfg)["exact_flops_per_tok"])
        peak_tflops = (
            189.6
            if (
                self.device.type == "cuda"
                and self.cfg.precision_and_kernels.compute_dtype == "bfloat16"
            )
            else (23.7 if self.device.type == "cuda" else 0.5)
        )
        qk_clip_cfg = self.cfg.optimizer.matrix_2d.qk_clip
        grad_clip_norm = float(self.cfg.optimizer.batch.grad_clip_norm)

        session_start = time.perf_counter()
        steps_executed = 0
        next_ckpt_tokens = ((self.tokens_seen // int(tw.checkpoint_every_tokens)) + 1) * int(
            tw.checkpoint_every_tokens
        )
        final_status = "completed"
        last_val_bpb: dict[str, float] = {}

        tokens_remaining_steps = math.ceil(
            max(0, total_tokens - self.tokens_seen) / max(1, self.tokens_per_step)
        )
        session_target_steps = (
            min(int(self.max_steps), tokens_remaining_steps)
            if self.max_steps is not None
            else tokens_remaining_steps
        )
        effective_target_steps = self.step + max(0, session_target_steps)
        effective_target_tokens = min(
            total_tokens,
            self.tokens_seen + max(0, session_target_steps) * self.tokens_per_step,
        )
        ema_step_s: float | None = None
        init_pct = (
            min(100.0, (100.0 * self.step) / effective_target_steps)
            if effective_target_steps > 0
            else 100.0
        )
        self._emit_progress(
            phase="train",
            phase_label="Initializing Training",
            message=(
                f"Starting training loop ({effective_target_steps:,} target steps, "
                f"{effective_target_tokens:,} target tokens)…"
            ),
            current=self.step,
            total=effective_target_steps,
            phase_pct=init_pct,
            overall_pct=init_pct,
            elapsed_s=self.elapsed_prior_s,
            phase_elapsed_s=0.0,
            eta_s=None,
            details={
                "step": self.step,
                "target_steps": effective_target_steps,
                "tokens_seen": self.tokens_seen,
                "target_tokens": effective_target_tokens,
                "schedule_phase": self.schedule.phase(self.tokens_seen),
            },
            force=True,
        )

        try:
            self.model.train()
            while self.tokens_seen < total_tokens:
                if self.max_steps is not None and steps_executed >= self.max_steps:
                    break
                self._poll_control_file()
                if self._pause_requested:
                    final_status = "paused"
                    break
                self._check_thermal_watchdog()
                if self._pause_requested:
                    final_status = "paused"
                    break

                if self._profiler_steps_remaining > 0:
                    n_prof = self._profiler_steps_remaining
                    self._profiler_steps_remaining = 0
                    self._emit_progress(
                        phase="profiler",
                        phase_label="Profiling Trace",
                        message=f"Step {self.step}: Capturing {n_prof}-step PyTorch profiler trace…",
                        force=True,
                    )
                    self._run_profiler_window(n_prof)

                next_step = self.step + 1
                lr_mult = self.schedule.lr_multiplier(self.tokens_seen)
                self.optimizer.set_lr_multiplier(lr_mult)
                self.optimizer.zero_grad(set_to_none=True)

                t_step_start = time.perf_counter()
                data_wait_ms = 0.0
                forward_ms = 0.0
                backward_ms = 0.0
                micro_batches_cache: list[dict[str, Any]] = []
                loss_sum = 0.0
                z_loss_sum = 0.0
                primary_sum = 0.0
                mtp_loss_sum = 0.0
                has_mtp_loss = False
                log_z_sum = 0.0
                layer_max_logits: list[torch.Tensor] = []

                track_qk = bool(qk_clip_cfg.enabled)

                for _micro_idx in range(self.grad_accum_steps):
                    t_d0 = time.perf_counter()
                    mb = self.loader.next_micro_batch(self.micro_batch_size, self.device)
                    data_wait_ms += (time.perf_counter() - t_d0) * 1000.0
                    micro_batches_cache.append(mb)

                    t_f0 = time.perf_counter()
                    out = self.model(
                        mb["input_ids"],
                        targets=mb["targets"],
                        doc_ids=mb["doc_ids"],
                        track_max_logits=track_qk,
                    )
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    forward_ms += (time.perf_counter() - t_f0) * 1000.0

                    assert out.loss is not None
                    loss_val = float(out.loss.item())
                    loss_sum += loss_val
                    primary_sum += (
                        float(out.ce_loss.detach().item()) if out.ce_loss is not None else loss_val
                    )
                    z_loss_sum += float(out.z_loss.item()) if out.z_loss is not None else 0.0
                    if out.mtp_loss is not None:
                        mtp_loss_sum += float(out.mtp_loss.item())
                        has_mtp_loss = True
                    log_z_sum += float(out.log_z_mean.item()) if out.log_z_mean is not None else 0.0

                    if track_qk and out.attn_max_logits:
                        if not layer_max_logits:
                            layer_max_logits = [t.clone() for t in out.attn_max_logits]
                        else:
                            layer_max_logits = [
                                torch.maximum(a, b)
                                for a, b in zip(layer_max_logits, out.attn_max_logits, strict=True)
                            ]

                    t_b0 = time.perf_counter()
                    scaled_loss = out.loss / float(self.grad_accum_steps)
                    scaled_loss.backward()
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    backward_ms += (time.perf_counter() - t_b0) * 1000.0

                mean_loss = loss_sum / float(self.grad_accum_steps)
                mean_z_loss = z_loss_sum / float(self.grad_accum_steps)
                mean_mtp_loss = (
                    mtp_loss_sum / float(self.grad_accum_steps) if has_mtp_loss else None
                )
                mean_log_z = log_z_sum / float(self.grad_accum_steps)

                layer_g_norms, _ = compute_layer_grad_norms_and_weight_rms(self.model)
                anomaly_kind, ema_loss, z_score = self.flight_recorder.check_and_update(
                    mean_loss, layer_g_norms
                )

                if anomaly_kind is not None:
                    self._log(
                        "ERROR" if anomaly_kind == "nan_or_inf" else "WARN",
                        f"Flight Recorder triggered {anomaly_kind} at step {next_step} (loss={mean_loss})",
                        {"step": next_step, "kind": anomaly_kind, "z_score": z_score},
                    )
                    action = "logged_incident"
                    if self.last_checkpoint_dir is not None and anomaly_kind == "nan_or_inf":
                        action = "rollback_to_last_checkpoint"
                    self.flight_recorder.capture_incident(
                        storage=self.storage,
                        run_id=self.run_id,
                        step=next_step,
                        tokens_seen=self.tokens_seen + self.tokens_per_step,
                        kind=anomaly_kind,
                        severity="critical" if anomaly_kind == "nan_or_inf" else "warning",
                        loss_value=mean_loss,
                        ema_loss=ema_loss,
                        z_score=z_score,
                        model=self.model,
                        tokenizer=self.tokenizer,
                        micro_batches=micro_batches_cache,
                        layer_grad_norms=layer_g_norms,
                        action_taken=action,
                        events_path=self.events_path,
                    )
                    if anomaly_kind == "nan_or_inf":
                        self.optimizer.zero_grad(set_to_none=True)
                        if self.last_checkpoint_dir is not None:
                            self._load_checkpoint(self.last_checkpoint_dir)
                        if (
                            self.flight_recorder.consecutive_nans
                            >= self.flight_recorder.max_consecutive_nans
                        ):
                            final_status = "failed"
                            break
                        continue

                need_t1 = self.verbosity >= 1 and (next_step % int(tw.log_t1_every_steps) == 0)
                pre_norms = compute_component_grad_norms(self.model) if need_t1 else None

                if grad_clip_norm > 0.0:
                    total_norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), grad_clip_norm
                        ).item()
                    )
                    if total_norm > grad_clip_norm:
                        self.grad_clip_events += 1
                post_norms = compute_component_grad_norms(self.model) if need_t1 else None

                pre_weights = capture_layer_weights_cpu(self.model) if need_t1 else None

                t_opt0 = time.perf_counter()
                self.optimizer.step()
                qk_clip_count = 0
                if track_qk and layer_max_logits:
                    qk_res = apply_qk_clip(
                        self.model,
                        layer_max_logits,
                        tau=float(qk_clip_cfg.tau),
                        alpha=float(qk_clip_cfg.alpha),
                    )
                    qk_clip_count = int(qk_res["clip_count"])
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                optimizer_ms = (time.perf_counter() - t_opt0) * 1000.0

                self.step = next_step
                steps_executed += 1
                self.tokens_seen += self.tokens_per_step
                wall_time_s = self.elapsed_prior_s + (time.perf_counter() - session_start)
                step_total_ms = (time.perf_counter() - t_step_start) * 1000.0
                sync_ms = max(
                    0.0, step_total_ms - data_wait_ms - forward_ms - backward_ms - optimizer_ms
                )

                tok_per_s = self.tokens_per_step / max(step_total_ms / 1000.0, 1e-6)
                mfu_pct = min(
                    100.0, ((tok_per_s * flops_per_tok) / 1e12) / max(peak_tflops, 1e-6) * 100.0
                )

                step_s = max(step_total_ms / 1000.0, 1e-6)
                ema_step_s = step_s if ema_step_s is None else (0.35 * step_s + 0.65 * ema_step_s)
                pct = (
                    min(100.0, max(0.0, (100.0 * self.step) / effective_target_steps))
                    if effective_target_steps > 0
                    else 100.0
                )
                rem_steps = max(0, effective_target_steps - self.step)
                eta_s = rem_steps * ema_step_s
                ckpt_rem_steps = max(
                    0.0, (next_ckpt_tokens - self.tokens_seen) / max(1, self.tokens_per_step)
                )
                eta_next_ckpt_s = ckpt_rem_steps * ema_step_s
                loss_disp = f"{mean_loss:.4f}" if math.isfinite(mean_loss) else "nan"
                sched_phase = self.schedule.phase(self.tokens_seen)
                self._emit_progress(
                    phase="train",
                    phase_label=f"Training ({sched_phase})",
                    message=(
                        f"Step {self.step:,} / {effective_target_steps:,} • "
                        f"{self.tokens_seen:,} / {effective_target_tokens:,} tok • "
                        f"loss {loss_disp} • {tok_per_s:,.0f} tok/s"
                    ),
                    current=self.step,
                    total=effective_target_steps,
                    unit="steps",
                    phase_pct=pct,
                    overall_pct=pct,
                    rate=1.0 / max(ema_step_s, 1e-6),
                    elapsed_s=wall_time_s,
                    phase_elapsed_s=time.perf_counter() - session_start,
                    eta_s=eta_s,
                    details={
                        "step": self.step,
                        "target_steps": effective_target_steps,
                        "tokens_seen": self.tokens_seen,
                        "target_tokens": effective_target_tokens,
                        "tok_per_s": _finite_float(tok_per_s, digits=2),
                        "mfu_pct": _finite_float(mfu_pct, digits=2),
                        "loss": _finite_float(mean_loss, digits=5),
                        "schedule_phase": sched_phase,
                        "eta_next_ckpt_s": _finite_float(eta_next_ckpt_s, digits=1),
                    },
                    force=(steps_executed == 1 or self.step >= effective_target_steps),
                )

                coords_flat = [c for mb in micro_batches_cache for c in mb["coords"]]
                self.flight_recorder.record_step(
                    step=self.step,
                    tokens_seen=self.tokens_seen,
                    loss=mean_loss,
                    batch_manifest=coords_flat,
                    layer_grad_norms=layer_g_norms,
                )

                # Tier 0 telemetry
                if self.step % int(tw.log_t0_every_steps) == 0:
                    t0_metrics: dict[str, float] = {
                        "train_loss": mean_loss,
                        "next_token_loss": primary_sum / self.grad_accum_steps,
                        "z_loss": mean_z_loss,
                        **({"mtp_loss": mean_mtp_loss} if mean_mtp_loss is not None else {}),
                        "tok_per_s": tok_per_s,
                        "mfu_pct": mfu_pct,
                        "step_time_ms/total": step_total_ms,
                        "step_time_ms/data_wait": data_wait_ms,
                        "step_time_ms/forward": forward_ms,
                        "step_time_ms/backward": backward_ms,
                        "step_time_ms/optimizer": optimizer_ms,
                        "step_time_ms/sync": sync_ms,
                        **self.optimizer.get_lrs(),
                    }
                    if self.device.type == "cuda":
                        t0_metrics["vram_alloc_mb"] = torch.cuda.memory_allocated(self.device) / (
                            1024**2
                        )
                        t0_metrics["vram_reserved_mb"] = torch.cuda.memory_reserved(self.device) / (
                            1024**2
                        )
                        hw_live = hardware.probe(self.cfg.experiment.device, live=True)
                        if hw_live.get("temperature_c") is not None:
                            t0_metrics["gpu_temp_c"] = float(hw_live["temperature_c"])
                        if hw_live.get("power_w") is not None:
                            t0_metrics["gpu_power_w"] = float(hw_live["power_w"])

                    self.collector.log_tier0(
                        step=self.step,
                        tokens_seen=self.tokens_seen,
                        wall_time_s=wall_time_s,
                        metrics=t0_metrics,
                    )

                # Tier 1 telemetry
                if need_t1 and pre_norms is not None:
                    clip_rate_pct = 100.0 * self.grad_clip_events / max(self.step, 1)
                    self.collector.log_tier1(
                        step=self.step,
                        tokens_seen=self.tokens_seen,
                        wall_time_s=wall_time_s,
                        model=self.model,
                        optimizer_telemetry=self.optimizer.get_telemetry(),
                        pre_clip_norms=pre_norms,
                        post_clip_norms=post_norms,
                        pre_step_weights=pre_weights,
                        clip_rate_pct=clip_rate_pct,
                        log_z=mean_log_z,
                        fp8_overflow_pct=0.0,
                        qk_clip_count=qk_clip_count,
                    )

                # Tier 2 eager mechanistic probe
                if (
                    self.verbosity >= 2 and self.step % int(tw.eager_probe_t2_every_steps) == 0
                ) or self._eager_probe_requested:
                    self._eager_probe_requested = False
                    probe_mb = micro_batches_cache[0]
                    self.collector.run_eager_probe_tier2(
                        step=self.step,
                        tokens_seen=self.tokens_seen,
                        model=self.model,
                        batch_ids=probe_mb["input_ids"][:1],
                        doc_ids=probe_mb["doc_ids"][:1]
                        if probe_mb["doc_ids"] is not None
                        else None,
                    )

                # Multi-split validation BPB
                if (
                    self.step % int(tw.val_eval_every_steps) == 0
                    and self.pack_dir is not None
                    and any(self.pack_dir.glob("val_*.bin"))
                ):
                    self._emit_progress(
                        phase="val_eval",
                        phase_label="Validation Evaluation",
                        message=(
                            f"Step {self.step}: Evaluating validation BPB "
                            f"({', '.join(tw.eval_val_splits)})…"
                        ),
                        force=True,
                    )
                    try:
                        val_res = evaluate_val_splits(
                            self.model,
                            self.pack_dir,
                            self.tokenizer,
                            self.cfg,
                            self.device,
                            step=self.step,
                            tokens_seen=self.tokens_seen,
                            wall_time_s=wall_time_s,
                            storage=self.storage,
                            run_id=self.run_id,
                            max_batches_per_split=4,
                            batch_size=self.micro_batch_size,
                        )
                        last_val_bpb = val_res["scalars"]
                    except (FileNotFoundError, RuntimeError, ValueError) as exc:
                        self._log("WARN", f"Skipped validation eval: {exc}")

                # Qualitative probe generations
                if self.step % int(tw.samples_every_steps) == 0 and tw.probe_prompts:
                    self._emit_progress(
                        phase="probes",
                        phase_label="Qualitative Probes",
                        message=(
                            f"Step {self.step}: Generating {len(tw.probe_prompts)} "
                            "qualitative probe sample(s)…"
                        ),
                        force=True,
                    )
                    evaluate_probe_prompts(
                        self.model,
                        self.tokenizer,
                        [p.model_dump() for p in tw.probe_prompts],
                        step=self.step,
                        device=self.device,
                        storage=self.storage,
                        run_id=self.run_id,
                        max_new_tokens=32,
                        seed=int(self.cfg.experiment.seed),
                        bos_id=self.bos_id,
                        eos_id=self.eos_id,
                    )

                # Periodic / milestone atomic checkpoint
                if self._milestone_requested or self.tokens_seen >= next_ckpt_tokens:
                    is_ms = self._milestone_requested
                    self._milestone_requested = False
                    self.elapsed_prior_s = wall_time_s
                    session_start = time.perf_counter()
                    self._emit_progress(
                        phase="checkpoint",
                        phase_label="Saving Checkpoint",
                        message=f"Step {self.step}: Writing atomic checkpoint to disk…",
                        force=True,
                    )
                    self._save_checkpoint(is_milestone=is_ms, val_bpb=last_val_bpb)
                    while self.tokens_seen >= next_ckpt_tokens:
                        next_ckpt_tokens += int(tw.checkpoint_every_tokens)

            # Finalize run state + save final checkpoint cleanly (unless failed on NaNs)
            self.elapsed_prior_s = self.elapsed_prior_s + (time.perf_counter() - session_start)
            if final_status != "failed" and self.step > 0:
                if (
                    not last_val_bpb
                    and self.pack_dir is not None
                    and any(self.pack_dir.glob("val_*.bin"))
                ):
                    try:
                        self._emit_progress(
                            phase="val_eval",
                            phase_label="Final Validation Evaluation",
                            message=f"Step {self.step}: Evaluating final validation BPB…",
                            force=True,
                        )
                        val_res = evaluate_val_splits(
                            self.model,
                            self.pack_dir,
                            self.tokenizer,
                            self.cfg,
                            self.device,
                            step=self.step,
                            tokens_seen=self.tokens_seen,
                            wall_time_s=self.elapsed_prior_s,
                            storage=self.storage,
                            run_id=self.run_id,
                            max_batches_per_split=2,
                            batch_size=self.micro_batch_size,
                        )
                        last_val_bpb = val_res["scalars"]
                    except (FileNotFoundError, RuntimeError, ValueError) as exc:
                        self._log("WARN", f"Skipped final validation eval: {exc}")
                self._emit_progress(
                    phase="checkpoint",
                    phase_label="Saving Final Checkpoint",
                    message=f"Step {self.step}: Writing final atomic checkpoint…",
                    force=True,
                )
                self._save_checkpoint(
                    is_milestone=(final_status == "completed"),
                    val_bpb=last_val_bpb,
                )

            finished_at = (
                None
                if final_status == "paused"
                else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            )
            self.storage.update_run_status(
                self.run_id, final_status, pid=os.getpid(), finished_at=finished_at
            )
            out_summary: dict[str, Any] = {
                "run_id": self.run_id,
                "status": final_status,
                "step": self.step,
                "tokens_seen": self.tokens_seen,
                "last_checkpoint": str(self.last_checkpoint_dir)
                if self.last_checkpoint_dir
                else None,
                "last_checkpoint_id": self.last_checkpoint_id,
                "val_bpb": last_val_bpb,
            }
            if hasattr(self.loader, "holdout_excluded_total"):
                out_summary["holdout_excluded_docs"] = int(self.loader.holdout_excluded_total)
            return out_summary
        except Exception:
            self.storage.update_run_status(
                self.run_id,
                "failed",
                pid=os.getpid(),
                finished_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )
            raise
        finally:
            self._restore_signal_handlers()
            self._close_resources()
            self.storage.close()


def _find_latest_tokenizer(project_dir: Path) -> tuple[Path, Path | None]:
    """Return `(tokenizer_json_path, bound_val_or_pack_dir)` preferring bound artifacts."""
    with closing(TelemetryStorage(project_dir / "fit.db")) as store:
        pid = lineage.register_project(
            store.conn, project_dir, {"project": {"name": project_dir.name}, "presets": {}}
        )
        packs = store.list_artifacts(pid, kind="pack")
        toks = store.list_artifacts(pid, kind="tokenizer")
    if not toks:
        raise FileNotFoundError(f"No tokenizer artifacts found in {project_dir}; run prepare first")
    latest_tok = toks[-1]
    tok_id = str(latest_tok["id"])
    tok_path = Path(latest_tok["path"])
    if not tok_path.is_absolute():
        tok_path = project_dir / tok_path
    tok_dir = tok_path if tok_path.is_dir() else tok_path.parent
    tok_file = tok_dir / "tokenizer.json"

    # Prefer validation shards co-located with the latest tokenizer (tokenizer_streaming).
    if any(tok_dir.glob("val_*.bin")) or (tok_dir / VALIDATION_BINDING_FILENAME).is_file():
        return tok_file, tok_dir

    # Otherwise prefer the latest pack explicitly bound to this tokenizer.
    tok_sha = lineage.sha256(tok_file) if tok_file.is_file() else None
    fallback_pack: Path | None = None
    for pack in reversed(packs):
        pack_path = Path(pack["path"])
        if not pack_path.is_absolute():
            pack_path = project_dir / pack_path
        if not any(pack_path.glob("val_*.bin")):
            continue
        if fallback_pack is None:
            fallback_pack = pack_path
        try:
            parent_ids = json.loads(pack.get("parent_ids_json") or "[]")
        except (TypeError, json.JSONDecodeError):
            parent_ids = []
        if tok_id in parent_ids:
            return tok_file, pack_path
        binding_file = pack_path / VALIDATION_BINDING_FILENAME
        if tok_sha is not None and binding_file.is_file():
            try:
                spec = json.loads(binding_file.read_text(encoding="utf-8"))
                if spec.get("tokenizer_sha256") == tok_sha:
                    return tok_file, pack_path
            except (OSError, json.JSONDecodeError):
                pass
    return tok_file, fallback_pack


def _find_latest_pack_and_tokenizer(project_dir: Path) -> tuple[Path, Path]:
    with closing(TelemetryStorage(project_dir / "fit.db")) as store:
        pid = lineage.register_project(
            store.conn, project_dir, {"project": {"name": project_dir.name}, "presets": {}}
        )
        packs = store.list_artifacts(pid, kind="pack")
        toks = store.list_artifacts(pid, kind="tokenizer")
    if not packs:
        raise FileNotFoundError(
            f"No packed shard artifacts found in {project_dir}; run prepare first"
        )
    if not toks:
        raise FileNotFoundError(f"No tokenizer artifacts found in {project_dir}; run prepare first")
    latest_pack = packs[-1]
    pack_path = Path(latest_pack["path"])
    if not pack_path.is_absolute():
        pack_path = project_dir / pack_path

    # Pair the pack with the exact parent tokenizer recorded in its lineage if available.
    try:
        parent_ids = set(json.loads(latest_pack.get("parent_ids_json") or "[]"))
    except (TypeError, json.JSONDecodeError):
        parent_ids = set()
    chosen_tok = next((t for t in reversed(toks) if str(t["id"]) in parent_ids), toks[-1])
    tok_path = Path(chosen_tok["path"])
    if not tok_path.is_absolute():
        tok_path = project_dir / tok_path
    tok_file = tok_path / "tokenizer.json" if tok_path.is_dir() else tok_path
    return pack_path, tok_file


__all__ = [
    "PackedShardLoader",
    "Trainer",
    "_find_latest_pack_and_tokenizer",
    "_find_latest_tokenizer",
]
