"""Google Colab ComputeProvider adapter: google-colab-cli integration + .ipynb launcher fallback."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from typing import Any

from fit.modeling.calculator import analyze_config
from fit.orchestration.providers import Estimate, Execution, Poll, StorageProvider
from fit.orchestration.spec import State, Telemetry
from fit.workers.runner import _atomic_write_json

COLAB_SHAPES: list[dict[str, Any]] = [
    {"id": "T4", "label": "NVIDIA T4", "vram_gb": 16, "cu_per_hour": 1.17, "kind": "gpu"},
    {"id": "L4", "label": "NVIDIA L4", "vram_gb": 24, "cu_per_hour": 2.97, "kind": "gpu"},
    {"id": "G4", "label": "NVIDIA G4", "vram_gb": 24, "cu_per_hour": 3.20, "kind": "gpu"},
    {"id": "A100", "label": "NVIDIA A100 (40/80GB)", "vram_gb": 40, "cu_per_hour": 5.37, "kind": "gpu"},
    {"id": "H100", "label": "NVIDIA H100 (80GB)", "vram_gb": 80, "cu_per_hour": 14.20, "kind": "gpu"},
    {"id": "v5e1", "label": "Google TPU v5e-1", "vram_gb": 16, "cu_per_hour": 1.98, "kind": "tpu"},
    {"id": "v6e1", "label": "Google TPU v6e-1", "vram_gb": 32, "cu_per_hour": 3.50, "kind": "tpu"},
]


def _shape_meta(shape_id: str) -> dict[str, Any]:
    for item in COLAB_SHAPES:
        if item["id"].lower() == (shape_id or "").lower():
            return item
    return COLAB_SHAPES[0]


def build_colab_notebook(
    *,
    job_id: str,
    storage_uri: str,
    runtime_shape: str,
    mount_drive: bool = True,
) -> dict[str, Any]:
    """Generate a minimal self-bootstrapping Jupyter notebook for Colab Launcher Mode."""
    drive_cell = (
        ["from google.colab import drive\n", "drive.mount('/content/drive')\n"]
        if mount_drive
        else ["# Google Drive mount disabled for this job.\n"]
    )
    run_cmd = (
        f"!python -m fit.workers.runner --job-spec /content/fit_job/{job_id}/job_spec.json "
        f"--project-dir /content/fit_job/{job_id}\n"
    )
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "accelerator": "TPU" if runtime_shape.startswith("v") else "GPU",
            "colab": {"name": f"FIT_{job_id}.ipynb", "provenance": []},
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# Forged In Tokens — Job `{job_id}`\n",
                    f"- **Target Runtime:** `{runtime_shape}`\n",
                    f"- **Storage URI:** `{storage_uri}`\n",
                    "Run all cells below. Telemetry and checkpoints sync back to storage automatically.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": drive_cell,
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import os, pathlib\n",
                    f"JOB_ID = {job_id!r}\n",
                    f"STORAGE_URI = {storage_uri!r}\n",
                    "work = pathlib.Path(f'/content/fit_job/{JOB_ID}')\n",
                    "work.mkdir(parents=True, exist_ok=True)\n",
                    "print('Prepared workspace:', work, 'Storage:', STORAGE_URI)\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Ensure FIT runner is available, pull job bundle & artifacts from STORAGE_URI, and run:\n",
                    run_cmd,
                ],
            },
        ],
    }


class GoogleColabProvider:
    """Google Colab compute adapter using google-colab-cli when available, else launcher notebook mode."""

    provider_id = "google_colab"

    def __init__(
        self,
        *,
        cli_runner: Any | None = None,
        which_fn: Any | None = None,
        record_instance: Any | None = None,
        mark_verified: Any | None = None,
    ) -> None:
        self._cli_runner = cli_runner or subprocess.run
        self._which = which_fn or shutil.which
        self._record_instance = record_instance
        self._mark_verified = mark_verified

    def is_available(self) -> bool:
        # Always available: uses google-colab-cli if installed, or Launcher Mode otherwise.
        return True

    def cli_path(self) -> str | None:
        return self._which("colab")

    def _run_cli(self, args: list[str], timeout: int = 30) -> subprocess.CompletedProcess[str]:
        binary = self.cli_path()
        if not binary:
            raise FileNotFoundError("google-colab-cli ('colab') is not installed.")
        return self._cli_runner(
            [binary, *args],
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )

    def validate_auth(self) -> None:
        if not self.cli_path():
            return  # Launcher fallback mode does not require local CLI auth.
        proc = self._run_cli(["usage"])
        if proc.returncode != 0:
            raise RuntimeError(f"Colab CLI auth check failed: {(proc.stderr or proc.stdout).strip()}")

    def get_quota_or_balance(self) -> dict[str, Any]:
        binary = self.cli_path()
        if not binary:
            return {
                "metered": True,
                "unit": "CU",
                "mode": "launcher",
                "cli_installed": False,
                "balance": None,
                "burn_rate": None,
            }
        try:
            proc = self._run_cli(["usage"])
            if proc.returncode != 0:
                return {
                    "metered": True,
                    "unit": "CU",
                    "mode": "launcher",
                    "cli_installed": True,
                    "authenticated": False,
                    "balance": None,
                    "error": (proc.stderr or proc.stdout).strip(),
                }
            text = (proc.stdout or "").strip()
            bal_m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(?:compute\s*units|CU)", text, re.IGNORECASE)
            rate_m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(?:CU/h|per\s*hour)", text, re.IGNORECASE)
            return {
                "metered": True,
                "unit": "CU",
                "mode": "cli",
                "cli_installed": True,
                "authenticated": True,
                "balance": float(bal_m.group(1)) if bal_m else None,
                "burn_rate": float(rate_m.group(1)) if rate_m else None,
                "raw": text[:400],
            }
        except Exception as exc:  # noqa: BLE001
            return {"metered": True, "unit": "CU", "mode": "launcher", "cli_installed": True, "error": str(exc)}

    def list_hardware_options(self) -> list[dict[str, Any]]:
        return list(COLAB_SHAPES)

    def estimate_cost(self, execution: Execution) -> Estimate:
        shape = _shape_meta(str(execution.target_options.get("runtime_shape") or "T4"))
        vram_req = None
        est_hours = 0.25
        if (execution.folder / "fit.yaml").is_file():
            cfg = execution.spec.read_config(execution.folder)
            vram_req = round(float(analyze_config(cfg, gpu_vram_gb=float(shape["vram_gb"]))["vram"]["total_gb"]), 2)
            if execution.spec.task.kind == "pretrain":
                est_hours = round(max(0.1, int(cfg.optimizer.schedule.total_tokens) / 10_000 / 3600), 2)
        warnings: list[str] = []
        if not self.cli_path():
            warnings.append("google-colab-cli not installed — job will use Colab Launcher Mode (.ipynb download).")
        if vram_req is not None and vram_req > shape["vram_gb"]:
            warnings.append(f"Estimated VRAM ({vram_req} GB) exceeds {shape['id']} ({shape['vram_gb']} GB).")
        return Estimate(
            transfer_bytes=0,
            vram_fits=(vram_req <= shape["vram_gb"]) if vram_req is not None else None,
            hourly_rate=float(shape["cu_per_hour"]),
            unit="CU",
            total=round(float(shape["cu_per_hour"]) * est_hours, 2),
            vram_required_gb=vram_req,
            estimated_duration_hours=est_hours,
            warnings=warnings,
        )

    def provision(self, execution: Execution) -> dict[str, Any]:
        shape_id = str(execution.target_options.get("runtime_shape") or "T4")
        shape = _shape_meta(shape_id)
        mount_drive = bool(execution.target_options.get("mount_drive", True))
        if self.cli_path():
            proc = self._run_cli(["new", "--accelerator", shape["id"], "--name", f"fit-{execution.spec.job_id}"])
            if proc.returncode == 0:
                session_id = f"fit-{execution.spec.job_id}"
                if mount_drive:
                    self._run_cli(["drivemount", "--name", session_id])
                if callable(self._record_instance):
                    self._record_instance(self.provider_id, session_id, execution.spec.job_id, "running")
                return {
                    **execution.handle,
                    "mode": "cli",
                    "session_id": session_id,
                    "runtime_shape": shape["id"],
                    "hourly_rate": float(shape["cu_per_hour"]),
                    "unit": "CU",
                    "mount_drive": mount_drive,
                }
        return {
            **execution.handle,
            "mode": "launcher",
            "session_id": f"colab-launcher-{execution.spec.job_id}",
            "runtime_shape": shape["id"],
            "hourly_rate": float(shape["cu_per_hour"]),
            "unit": "CU",
            "mount_drive": mount_drive,
        }

    def sync_in(self, execution: Execution, storage: StorageProvider) -> None:
        storage.sync_in(execution)
        storage_uri = getattr(storage, "uri", "file:.")
        notebook = build_colab_notebook(
            job_id=execution.spec.job_id,
            storage_uri=storage_uri,
            runtime_shape=str(execution.handle.get("runtime_shape") or "T4"),
            mount_drive=bool(execution.handle.get("mount_drive", True)),
        )
        nb_path = execution.folder / "colab_launcher.ipynb"
        _atomic_write_json(nb_path, notebook)

    def start_job(self, execution: Execution) -> dict[str, Any]:
        mode = execution.handle.get("mode", "launcher")
        nb_path = execution.folder / "colab_launcher.ipynb"
        bootstrap_cmd = (
            f"colab run --name {execution.handle.get('session_id')} "
            f"--job-spec {execution.spec.job_id}/job_spec.json"
        )
        if mode == "cli" and self.cli_path():
            self._run_cli(
                [
                    "run",
                    "--name",
                    str(execution.handle["session_id"]),
                    "--detach",
                    f"python -m fit.workers.runner --job-spec {execution.spec.job_id}/job_spec.json --project-dir .",
                ]
            )
        return {
            **execution.handle,
            "notebook_path": str(nb_path),
            "bootstrap_command": bootstrap_cmd,
        }

    def poll_telemetry(self, execution: Execution, cursor: int) -> Poll:
        folder = execution.folder
        tel_path = folder / "telemetry.jsonl"
        rows: list[Telemetry] = []
        if tel_path.is_file():
            with tel_path.open("rb") as fh:
                fh.seek(cursor)
                for _ in range(200):
                    line = fh.readline()
                    if not line.endswith(b"\n"):
                        break
                    rows.append(Telemetry.model_validate_json(line))
                    cursor = fh.tell()
        if (folder / "runner.done").is_file():
            status_path = folder / "status.json"
            if status_path.is_file():
                st = json.loads(status_path.read_text(encoding="utf-8"))
                outcome = {
                    "completed": State.COMPLETED,
                    "failed": State.FAILED,
                    "cancelled": State.CANCELLED,
                    "paused": State.PREEMPTED,
                }.get(st.get("status"), State.FAILED)
                return Poll(outcome, rows, cursor, (st.get("error") or {}).get("message"))
            return Poll(State.COMPLETED, rows, cursor)
        if (folder / "cancel.request").is_file():
            return Poll(State.CANCELLED, rows, cursor, "Cancelled by user.")
        return Poll(None, rows, cursor)

    def stream_logs(self, execution: Execution, cursor: int) -> tuple[list[dict[str, Any]], int]:
        log_path = execution.folder / "worker.log.jsonl"
        if not log_path.is_file():
            if execution.handle.get("mode") == "launcher":
                msg = (
                    "Colab Launcher Mode: download colab_launcher.ipynb and run it in Google Colab "
                    "to execute this job."
                )
                return ([{"ts": time.time(), "level": "INFO", "message": msg}], 1) if cursor == 0 else ([], cursor)
            return [], cursor
        rows: list[dict[str, Any]] = []
        with log_path.open("rb") as fh:
            fh.seek(cursor)
            for _ in range(200):
                line = fh.readline()
                if not line.endswith(b"\n"):
                    break
                rows.append(json.loads(line))
                cursor = fh.tell()
        return rows, cursor

    def sync_out(self, execution: Execution, storage: StorageProvider) -> str | None:
        return storage.sync_out(execution)

    def request_cancel(self, execution: Execution, *, force: bool = False) -> None:
        (execution.folder / "cancel.request").touch()
        if execution.handle.get("mode") == "cli" and self.cli_path() and force:
            self._run_cli(["stop", "--name", str(execution.handle.get("session_id", ""))])

    def cancel_and_teardown(self, execution: Execution, outcome: State, *, force: bool = False) -> None:
        session_id = execution.handle.get("session_id")
        if execution.handle.get("mode") == "cli" and self.cli_path() and session_id:
            if outcome == State.FAILED and execution.limits.keep_alive_on_failure and not force:
                return
            self._run_cli(["stop", "--name", str(session_id)])
            if callable(self._mark_verified):
                self._mark_verified(self.provider_id, str(session_id), "stopped")
