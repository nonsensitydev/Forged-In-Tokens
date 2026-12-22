"""Detached OS-process-group worker supervisor, control-file IPC, and log/event tailer."""

from __future__ import annotations

import json
import os
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

from fit.workers.process import is_pid_alive, launch, terminate_pid


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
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


class WorkerSupervisor:
    """Spawns and monitors detached FIT compute workers across project jobs."""

    def __init__(self, *, max_logs: int = 2000) -> None:
        self._event_offsets: dict[str, int] = {}
        self._log_offsets: dict[str, int] = {}
        self.logs: deque[dict[str, Any]] = deque(maxlen=max_logs)

    def launch_job(
        self,
        project_dir: Path,
        kind: str,
        params: dict[str, Any],
        *,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        proj = Path(project_dir).resolve()
        jid = job_id or f"job_{kind}_{uuid.uuid4().hex[:10]}"
        job_dir = proj / "jobs" / jid
        job_dir.mkdir(parents=True, exist_ok=True)

        job_spec = {
            "job_id": jid,
            "kind": kind,
            "project_dir": str(proj),
            "job_dir": str(job_dir),
            "params": params,
        }
        job_file = job_dir / "job.json"
        _write_json_atomic(job_file, job_spec)

        now_ts = time.time()
        initial_status = {
            "job_id": jid,
            "kind": kind,
            "project_dir": str(proj),
            "run_id": params.get("run_id"),
            "pid": None,
            "status": "starting",
            "started_at": now_ts,
            "updated_at": now_ts,
            "finished_at": None,
            "progress": {
                "phase": "starting",
                "phase_label": f"Starting {kind}",
                "step_index": 1,
                "step_total": 1,
                "message": f"Spawning detached {kind} worker…",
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
                "updated_at": now_ts,
            },
            "result": None,
            "error": None,
        }
        _write_json_atomic(job_dir / "status.json", initial_status)

        proc = launch(proj, job_dir, "--job-file", str(job_file))

        initial_status["pid"] = proc.pid
        # Only update pid in status.json if worker hasn't already written running/completed
        status_path = job_dir / "status.json"
        try:
            cur = json.loads(status_path.read_text(encoding="utf-8"))
            if cur.get("status") == "starting":
                cur["pid"] = proc.pid
                _write_json_atomic(status_path, cur)
                return cur
            return cur
        except (OSError, json.JSONDecodeError):
            return initial_status

    def list_jobs(self, project_dir: Path | None) -> list[dict[str, Any]]:
        if project_dir is None:
            return []
        jobs_root = Path(project_dir).resolve() / "jobs"
        if not jobs_root.is_dir():
            return []
        jobs: list[dict[str, Any]] = []
        for status_file in sorted(jobs_root.glob("*/status.json")):
            try:
                data = json.loads(status_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            pid = data.get("pid")
            status = data.get("status")
            alive = is_pid_alive(pid)
            data["alive"] = alive
            if status in ("running", "thermal_paused") and pid and not alive:
                # Re-read once in case worker just finished writing final status
                try:
                    refreshed = json.loads(status_file.read_text(encoding="utf-8"))
                    if refreshed.get("status") in ("running", "thermal_paused"):
                        refreshed["status"] = "crashed"
                        refreshed["alive"] = False
                    data = refreshed
                except (OSError, json.JSONDecodeError):
                    data["status"] = "crashed"
            jobs.append(data)
        jobs.sort(key=lambda item: float(item.get("started_at") or 0.0), reverse=True)
        return jobs

    def send_control(
        self,
        project_dir: Path,
        run_id: str,
        action: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        jobs = self.list_jobs(project_dir)
        target_job = None
        for job in jobs:
            if (
                job.get("kind") in ("train", "posttrain_sft", "posttrain_dpo")
                and job.get("run_id") == run_id
                and job.get("alive")
            ):
                target_job = job
                break
        if target_job is None:
            for job in jobs:
                if (
                    job.get("kind") in ("train", "posttrain_sft", "posttrain_dpo")
                    and job.get("run_id") == run_id
                ):
                    target_job = job
                    break
        if target_job is None:
            raise FileNotFoundError(f"No training job found for run_id={run_id!r}")

        job_dir = Path(project_dir).resolve() / "jobs" / str(target_job["job_id"])
        cmd = {"action": action, "ts": time.time(), **(payload or {})}
        _write_json_atomic(job_dir / "control.json", cmd)
        return {"delivered": True, "job_id": target_job["job_id"], "command": cmd}

    @staticmethod
    def _kill_pid(pid: int) -> None:
        terminate_pid(pid)

    def terminate_job(self, project_dir: Path, run_id: str) -> bool:
        """Force-stop a specific worker job ONLY when explicitly requested (e.g. test cleanup)."""
        for job in self.list_jobs(project_dir):
            if job.get("run_id") == run_id and job.get("alive") and job.get("pid"):
                self._kill_pid(int(job["pid"]))
                return True
        return False

    def cancel_job(self, project_dir: Path, job_id: str, *, force: bool = False) -> dict[str, Any]:
        """Cancel a running job (graceful checkpoint pause for training unless force=True)."""
        jobs_root = (Path(project_dir).resolve() / "jobs").resolve()
        if not job_id or "/" in job_id or "\\" in job_id or job_id in (".", ".."):
            raise ValueError(f"Invalid job_id {job_id!r}")
        job_dir = (jobs_root / job_id).resolve()
        if job_dir.parent != jobs_root or not (job_dir / "status.json").is_file():
            raise FileNotFoundError(f"Job {job_id!r} not found")

        status_path = job_dir / "status.json"
        data = json.loads(status_path.read_text(encoding="utf-8"))
        cur_status = str(data.get("status", ""))
        if cur_status in ("completed", "failed", "cancelled", "crashed", "paused"):
            data["alive"] = is_pid_alive(data.get("pid"))
            return {"cancelled": False, "graceful_pause": False, "status": cur_status, "job": data}

        pid = data.get("pid")
        alive = is_pid_alive(pid)
        if data.get("kind") == "train" and not force and data.get("run_id") and alive:
            self.send_control(project_dir, str(data["run_id"]), "pause")
            data["alive"] = True
            return {
                "cancelled": True,
                "graceful_pause": True,
                "status": "pausing",
                "job": data,
            }

        if (
            data.get("kind")
            in (
                "posttrain_sft",
                "posttrain_dpo",
                "posttrain_compare",
                "hybrid_tokenizer",
                "hybrid_prepare",
                "hybrid_train",
                "hybrid_cloud",
            )
            and not force
            and alive
        ):
            cmd = {"action": "cancel", "ts": time.time()}
            _write_json_atomic(job_dir / "control.json", cmd)
            data["alive"] = True
            return {
                "cancelled": True,
                "graceful_pause": data.get("kind") == "hybrid_train",
                "graceful_cancel": True,
                "status": "cancelling",
                "job": data,
            }

        if alive and pid:
            self._kill_pid(int(pid))

        now_ts = time.time()
        started_ts = float(data.get("started_at") or now_ts)
        prev_prog = dict(data.get("progress") or {})
        prev_prog.update(
            {
                "phase": "cancelled",
                "phase_label": "Cancelled",
                "message": "Cancelled by user",
                "eta_s": 0.0,
                "indeterminate": False,
                "elapsed_s": round(max(0.0, now_ts - started_ts), 2),
                "updated_at": now_ts,
            }
        )
        data.update(
            status="cancelled",
            alive=False,
            updated_at=now_ts,
            finished_at=now_ts,
            progress=prev_prog,
        )
        _write_json_atomic(status_path, data)
        events_path = job_dir / "events.jsonl"
        events_path.parent.mkdir(parents=True, exist_ok=True)
        with events_path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "channel": "jobs",
                        "run_id": data.get("run_id"),
                        "ts": now_ts,
                        "payload": data,
                    },
                    ensure_ascii=False,
                    allow_nan=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
        return {
            "cancelled": True,
            "graceful_pause": False,
            "status": "cancelled",
            "job": data,
        }

    def terminate_all_jobs(self, project_dir: Path) -> int:
        """Terminate all running worker processes under a project directory and prune tailer offsets."""
        resolved = str(Path(project_dir).resolve())
        terminated = 0
        for job in self.list_jobs(project_dir):
            if job.get("alive") and job.get("pid"):
                self._kill_pid(int(job["pid"]))
                terminated += 1
        for key in list(self._event_offsets):
            if key.startswith(resolved):
                self._event_offsets.pop(key, None)
        for key in list(self._log_offsets):
            if key.startswith(resolved):
                self._log_offsets.pop(key, None)
        return terminated

    def prune_jobs(
        self,
        project_dir: Path,
        statuses: tuple[str, ...] = ("cancelled", "failed"),
    ) -> int:
        """Delete old terminal worker job directories under a project."""
        import shutil

        jobs_root = Path(project_dir).resolve() / "jobs"
        if not jobs_root.is_dir():
            return 0
        wanted = {s.lower() for s in statuses} & {"completed", "failed", "cancelled", "paused"}
        removed = 0
        for child in list(jobs_root.iterdir()):
            if not child.is_dir():
                continue
            status_path = child / "status.json"
            if not status_path.is_file():
                continue
            try:
                data = json.loads(status_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            st = str(data.get("status") or "").lower()
            pid = data.get("pid")
            if st in wanted and not (pid and is_pid_alive(int(pid))):
                shutil.rmtree(child, ignore_errors=True)
                if not child.exists():
                    removed += 1
        return removed

    def _read_new_jsonl(self, path: Path, offsets: dict[str, int]) -> list[dict[str, Any]]:
        if not path.is_file():
            return []
        key = str(path)
        pos = offsets.get(key, 0)
        items: list[dict[str, Any]] = []
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            if size < pos:
                pos = 0
            if size == pos:
                return []
            fh.seek(pos)
            chunk = fh.read()
        last_nl = chunk.rfind(b"\n")
        if last_nl < 0:
            return []
        complete = chunk[: last_nl + 1]
        offsets[key] = pos + len(complete)
        for line in complete.decode("utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if stripped:
                try:
                    items.append(json.loads(stripped))
                except json.JSONDecodeError:
                    continue
        return items

    def poll_new_events(self, project_dir: Path | None) -> list[dict[str, Any]]:
        if project_dir is None:
            return []
        jobs_root = Path(project_dir).resolve() / "jobs"
        if not jobs_root.is_dir():
            return []
        envelopes: list[dict[str, Any]] = []
        for job_dir in sorted(jobs_root.iterdir()):
            if not job_dir.is_dir():
                continue
            for evt in self._read_new_jsonl(job_dir / "events.jsonl", self._event_offsets):
                envelopes.append(evt)
                if evt.get("channel") == "logs" and isinstance(evt.get("payload"), dict):
                    self.logs.append(evt["payload"])
            # Also keep log buffer synchronized if worker wrote logs before events
            for log_entry in self._read_new_jsonl(job_dir / "worker.log.jsonl", self._log_offsets):
                if not any(
                    existing.get("ts") == log_entry.get("ts")
                    and existing.get("message") == log_entry.get("message")
                    for existing in list(self.logs)[-20:]
                ):
                    self.logs.append(log_entry)
        return envelopes

    def get_logs(
        self, project_dir: Path | None, *, run_id: str | None = None, limit: int = 500
    ) -> list[dict[str, Any]]:
        self.poll_new_events(project_dir)
        entries = list(self.logs)
        if project_dir is not None and not entries:
            jobs_root = Path(project_dir).resolve() / "jobs"
            if jobs_root.is_dir():
                for log_file in sorted(jobs_root.glob("*/worker.log.jsonl")):
                    for line in log_file.read_text(encoding="utf-8", errors="replace").splitlines():
                        if line.strip():
                            try:
                                entries.append(json.loads(line))
                            except json.JSONDecodeError:
                                continue
        if run_id is not None:
            entries = [e for e in entries if e.get("run_id") == run_id]
        return entries[-max(1, limit) :]


__all__ = ["WorkerSupervisor", "is_pid_alive"]
