"""Zero-copy storage and detached local CPU/CUDA execution."""

from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname

from fit.core import hardware
from fit.orchestration.providers import Estimate, Execution, Poll, StorageProvider
from fit.orchestration.spec import JobSpec, State, Telemetry
from fit.workers.process import is_pid_alive, launch, terminate_pid
from fit.workers.runner import _atomic_write_json


def _read_lines(path: Path, cursor: int):
    """Never advance past a partial JSONL frame. Bound work per scheduler tick."""
    rows = []
    if path.exists():
        with path.open("rb") as stream:
            stream.seek(cursor)
            for _ in range(500):
                line = stream.readline()
                if not line.endswith(b"\n"):
                    break
                rows.append(json.loads(line))
                cursor = stream.tell()
    return rows, cursor


class LocalStorage:
    def validate_auth(self):
        pass

    def resolve(self, uri: str) -> Path:
        parts = urlsplit(uri)
        if parts.scheme != "file" or parts.netloc not in ("", "localhost"):
            raise ValueError("Local storage requires a local file URI")
        return Path(url2pathname(parts.path)).resolve()

    def bind_inputs(self, execution: Execution, parent: Execution | None, checkpoint_uri: str | None) -> JobSpec:
        """Pin the producer's actual outputs, even if another job has finished more recently."""
        project = execution.project
        task = execution.spec.task
        values = task.model_dump(mode="json", exclude_none=True)
        cfg = execution.spec.read_config(execution.folder)

        def ref(path):
            path = Path(path).resolve()
            return path.relative_to(project).as_posix() if path.is_relative_to(project) else str(path)

        if task.kind == "pretrain":
            if parent and parent.spec.task.kind in ("pack", "tokenize"):
                result = json.loads((parent.folder / "status.json").read_bytes())["result"]
                values.setdefault("tokenizer_path", ref(Path(result["tokenizer"]["path"]) / "tokenizer.json"))
                if task.data_mode == "packed" and "pack" not in result:
                    raise ValueError("Packed pretraining requires a pack job")
                if "pack" in result:
                    values.setdefault("pack_dir", ref(result["pack"]["path"]))
            if task.data_mode == "packed" and not (values.get("pack_dir") and values.get("tokenizer_path")):
                from fit.runtime.trainer import _find_latest_pack_and_tokenizer
                packed, tok = _find_latest_pack_and_tokenizer(project)
                values.setdefault("pack_dir", ref(packed))
                values.setdefault("tokenizer_path", ref(tok))
            elif task.data_mode == "streaming_parquet" and not values.get("tokenizer_path"):
                from fit.runtime.trainer import _find_latest_tokenizer
                tok, val = _find_latest_tokenizer(project)
                values["tokenizer_path"] = ref(tok)
                if val:
                    values.setdefault("pack_dir", ref(val))

        if task.kind in ("eval","export","sft","dpo"):
            from fit.posttrain.checkpoints import resolve_checkpoint, resolve_project_tokenizer

            key = "parent_checkpoint_path" if task.kind in ("sft", "dpo") else "checkpoint_path"
            if checkpoint_uri and not values.get("parent_checkpoint_id"):
                values.setdefault(key, ref(self.resolve(checkpoint_uri)))
            if not values.get(key) and task.kind not in ("sft", "dpo"):
                raise ValueError("The dependency did not produce a checkpoint")
            if task.kind in ("sft", "dpo") and parent and not (values.get(key) or task.parent_checkpoint_id):
                raise ValueError(f"The dependency did not produce a {task.kind.upper()} parent")
            if task.kind in ("sft", "dpo"):
                checkpoint = resolve_checkpoint(project, checkpoint_id=task.parent_checkpoint_id, checkpoint_path=values.get(key), project_config=cfg)
                values[key] = ref(checkpoint.path)
            directory = project / values[key]
            if task.kind == "eval":
                meta = directory / "trainer_state.json"
                state = json.loads(meta.read_bytes()) if meta.is_file() else {}
                if state.get("run_id"):
                    values.setdefault("run_id", state["run_id"])
                    if values["run_id"] != state["run_id"]:
                        raise ValueError("Evaluation run does not own this checkpoint")
                values.setdefault("step", state.get("step", 0))
            if values.get("op") != "model_card":
                values["tokenizer_path"] = ref(resolve_project_tokenizer(
                    project, checkpoint_dir=directory, tokenizer_path=values.get("tokenizer_path"), project_config=cfg))
        return JobSpec.model_validate({**execution.spec.model_dump(), "task": values})

    def sync_in(self, execution: Execution):
        folder = execution.folder
        if JobSpec.model_validate_json((folder / "job_spec.json").read_bytes()) != execution.spec:
            raise ValueError("Job bundle differs from the queued specification")
        execution.spec.read_config(folder)

    def sync_out(self, execution: Execution) -> str | None:
        marker = execution.folder / "checkpoint.json"
        if marker.is_file():
            uri = json.loads(marker.read_bytes())["checkpoint_uri"]
            if self.resolve(uri).is_dir():
                return uri
        return None

    def estimate_transfer_bytes(self, execution: Execution) -> int:
        return 0

    def verify_manifest(self, directory: Path) -> dict:
        from fit.orchestration.storage_sync import build_artifact_manifest

        return build_artifact_manifest(directory)


class LocalProvider:
    def __init__(self):
        self.children = {}

    def validate_auth(self):
        pass

    def get_quota_or_balance(self):
        return {"metered": False}

    def list_hardware_options(self):
        devices = [hardware.probe("cpu")]
        for index in range(64):
            gpu = hardware.probe(f"cuda:{index}", live=True)
            if not gpu["available"]:
                break
            devices.append(gpu)
        return devices

    def estimate_cost(self, execution: Execution):
        return Estimate(transfer_bytes=0, vram_fits=None, hourly_rate=0, unit="USD", total=0)

    def provision(self, execution: Execution):
        cfg = execution.spec.read_config(execution.folder)
        task = execution.spec.task
        device = cfg.experiment.device if task.kind in ("eval", "sft", "dpo", "pretrain") else "cpu"
        if task.kind in ("sft", "dpo") and task.device != "auto":
            device = task.device
        probe = hardware.probe(device)
        if not probe["available"]:
            raise RuntimeError(f"{device} is unavailable. {probe.get('error', '')}")
        return {"device": device}

    def sync_in(self, execution: Execution, storage: StorageProvider):
        storage.sync_in(execution)

    def start_job(self, execution: Execution):
        folder = execution.folder
        marker = folder / "runner.pid"
        if marker.is_file():
            pid = int(marker.read_text(encoding="ascii"))
        else:
            process = launch(execution.project, folder, "--job-spec", str(folder / "job_spec.json"),
                             "--project-dir", str(execution.project))
            self.children[execution.spec.job_id] = process
            pid = process.pid
        return {**execution.handle, "pid": pid}

    def _alive(self, execution):
        proc = self.children.get(execution.spec.job_id)
        if proc is not None:
            return proc.poll() is None
        return is_pid_alive(execution.handle.get("pid"))

    def poll_telemetry(self, execution: Execution, cursor: int):
        folder = execution.folder
        # Check liveness first so a final checkpoint written during polling cannot be missed.
        alive = self._alive(execution)
        rows, cursor = _read_lines(folder / "telemetry.jsonl", cursor)
        samples = [Telemetry.model_validate(sample) for sample in rows]
        if alive or len(rows) == 500:
            return Poll(None, samples, cursor)
        if not (folder / "runner.done").is_file():
            state = State.PREEMPTED if (folder / "status.json").exists() else State.FAILED
            return Poll(state, samples, cursor, "Worker exited without a final report. See stdout.log.")
        status = json.loads((folder / "status.json").read_bytes())
        outcome = {
            "completed": State.COMPLETED, "failed": State.FAILED,
            "cancelled": State.CANCELLED, "paused": State.PREEMPTED,
        }.get(status["status"], State.FAILED)
        return Poll(outcome, samples, cursor, (status.get("error") or {}).get("message"))

    def stream_logs(self, execution: Execution, cursor: int):
        return _read_lines(execution.folder / "worker.log.jsonl", cursor)

    def sync_out(self, execution: Execution, storage: StorageProvider):
        return storage.sync_out(execution)

    def request_cancel(self, execution: Execution, *, force: bool = False):
        marker = execution.folder / "cancel.request"
        if not marker.exists():
            action = "pause" if execution.spec.task.kind == "pretrain" else "cancel"
            _atomic_write_json(execution.folder / "control.json", {"action": action, "ts": time.time()})
            marker.touch()
        if force:
            pid = execution.handle.get("pid")
            if not pid:
                proc = self.children.get(execution.spec.job_id)
                pid = proc.pid if proc is not None else None
            if not pid:
                pid_file = execution.folder / "runner.pid"
                if pid_file.is_file():
                    try:
                        pid = int(pid_file.read_text(encoding="ascii").strip())
                    except (OSError, ValueError):
                        pid = None
            if pid and is_pid_alive(int(pid)):
                terminate_pid(int(pid))

    def cancel_and_teardown(self, execution: Execution, outcome: State, *, force: bool = False):
        if self._alive(execution):
            self.request_cancel(execution, force=force)
            if force:
                for _ in range(20):
                    if not self._alive(execution):
                        break
                    time.sleep(0.05)
            if self._alive(execution):
                raise RuntimeError("Waiting for the worker to finish before releasing its slot")
        self.children.pop(execution.spec.job_id, None)

