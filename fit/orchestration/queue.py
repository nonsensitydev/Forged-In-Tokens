"""Durable scheduling across local and cloud providers with safety guardrails and orphan sweeps."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import uuid
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from fit.config.composer import dump_yaml, load_config
from fit.modeling.calculator import analyze_config
from fit.orchestration.colab import GoogleColabProvider
from fit.orchestration.local import LocalProvider, LocalStorage
from fit.orchestration.providers import ComputeProvider, Execution, StorageProvider
from fit.orchestration.secrets import SecretsStore
from fit.orchestration.spec import (
    TERMINAL,
    JobSpec,
    Limits,
    State,
    Submission,
    freeze,
    reject_secrets,
)
from fit.orchestration.ssh_provider import GenericSSHProvider
from fit.orchestration.storage_sync import build_storage_provider
from fit.orchestration.store import QueueStore
from fit.orchestration.vast import VastAIProvider
from fit.workers.runner import _atomic_write_json

logger = logging.getLogger(__name__)


def _execution(row: dict[str, Any]) -> Execution:
    return Execution(
        Path(row["project"]),
        JobSpec.model_validate_json(row["spec"]),
        Limits.model_validate_json(row["limits_json"]),
        json.loads(row["handle"]),
        dict(row.get("target_options") or {}),
    )


class JobQueue:
    def __init__(self, database: Path, *, nodes: Any | None = None):
        self.database = Path(database).resolve()
        self.store = QueueStore(self.database)
        self.secrets = SecretsStore(self.database.parent)
        self.nodes = nodes
        self.providers: dict[str, ComputeProvider] = {
            "local_gpu": LocalProvider(),
            "vast_ai": VastAIProvider(
                self.secrets,
                get_config=lambda: self.store.get_provider_config("vast_ai"),
                record_instance=self.store.upsert_remote_instance,
                mark_verified=self.store.mark_remote_instance_verified,
            ),
            "google_colab": GoogleColabProvider(
                record_instance=self.store.upsert_remote_instance,
                mark_verified=self.store.mark_remote_instance_verified,
            ),
            "generic_ssh": GenericSSHProvider(nodes=nodes),
        }
        self.storage: dict[str, StorageProvider] = {"local": LocalStorage()}
        self._tick_lock = threading.Lock()
        self.reload_storage_targets()

    def reload_storage_targets(self) -> None:
        self.storage = {"local": LocalStorage()}
        for row in self.store.list_storage_targets():
            if row["id"] == "local":
                continue
            try:
                self.storage[row["id"]] = build_storage_provider(row, self.secrets)
            except Exception as exc:  # noqa: BLE001 - keep queue bootable if a target row is invalid
                logger.debug("Skipping invalid storage target %s: %s", row.get("id"), exc)
                continue

    def _provider_available(self, provider_id: str) -> bool:
        if provider_id == "auto":
            return True
        prov = self.providers.get(provider_id)
        if prov is None:
            return False
        checker = getattr(prov, "is_available", None)
        if callable(checker):
            return bool(checker())
        return True

    def _resolve_auto_provider(self, project: Path, task: Any, limits: Limits, target_options: dict[str, Any], cfg: Any) -> str:
        """Select the best available compute provider based on VRAM fit, preferences, and config."""
        prefer_cloud = bool(target_options.get("prefer_cloud", False))
        req_vram = 0.0
        try:
            req_vram = float(analyze_config(cfg, gpu_vram_gb=24.0)["vram"]["total_gb"])
        except Exception as exc:  # noqa: BLE001
            logger.debug("VRAM estimate skipped during auto-provider lookup: %s", exc)

        if not prefer_cloud:
            try:
                local_hw = self.providers["local_gpu"].list_hardware_options()
                gpu_devs = [d for d in local_hw if str(d.get("device", "")).startswith("cuda:") and d.get("available")]
                if gpu_devs:
                    max_local_vram = max(float(d.get("total_bytes") or 0) / 1024**3 for d in gpu_devs)
                    if req_vram <= 0 or max_local_vram >= req_vram * 0.9:
                        return "local_gpu"
                elif task.kind in ("prep", "tokenize", "pack", "export"):
                    return "local_gpu"
            except Exception:  # noqa: BLE001
                if task.kind in ("prep", "tokenize", "pack", "export"):
                    return "local_gpu"

        if self._provider_available("vast_ai"):
            return "vast_ai"
        if self._provider_available("generic_ssh"):
            return "generic_ssh"
        return "google_colab" if prefer_cloud else "local_gpu"

    def preflight(self, project: Path, request: Submission, *, config=None) -> dict:
        project = project.resolve()
        if request.storage_id not in self.storage:
            raise ValueError("Compute or storage target is unavailable")
        if request.provider_id != "auto" and not self._provider_available(request.provider_id):
            raise ValueError("Compute or storage target is unavailable")
        if request.depends_on:
            parent = self.store.get(request.depends_on)
            if parent["project"] != str(project):
                raise ValueError("Dependencies must belong to the same project")
            if parent["state"] in TERMINAL and parent["state"] != State.COMPLETED:
                raise ValueError("Dependency did not complete successfully")
        cfg = config or load_config(project / "fit.yaml")
        task = request.task
        if task.kind == "pretrain" and task.run_name:
            cfg = cfg.model_copy(deep=True)
            cfg.experiment.run_name = task.run_name
        reject_secrets(cfg.model_dump(mode="json"))
        reject_secrets(task.model_dump(mode="json"))
        reject_secrets(request.target_options)

        resolved_provider = (
            self._resolve_auto_provider(project, task, request.limits, request.target_options, cfg)
            if request.provider_id == "auto"
            else request.provider_id
        )
        raw = dump_yaml(cfg).encode("utf-8")
        spec = JobSpec(
            version=1,
            job_id="job_preflight",
            config_sha256=hashlib.sha256(raw).hexdigest(),
            task=task,
        )
        execution = Execution(
            project=project,
            spec=spec,
            limits=request.limits,
            handle={},
            target_options=request.target_options,
        )
        estimate = self.providers[resolved_provider].estimate_cost(execution)
        storage = self.storage[request.storage_id]
        transfer_bytes = estimate.transfer_bytes
        if hasattr(storage, "estimate_transfer_bytes"):
            try:
                s_bytes = int(storage.estimate_transfer_bytes(execution))
                transfer_bytes = max(transfer_bytes, s_bytes)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Transfer byte estimate skipped: %s", exc)
        est_dict = asdict(estimate)
        est_dict["transfer_bytes"] = transfer_bytes
        warnings = list(est_dict.get("warnings") or [])
        if (
            request.limits.max_budget_usd
            and est_dict.get("unit") == "USD"
            and est_dict.get("total")
            and est_dict["total"] > request.limits.max_budget_usd
        ):
            warnings.append(
                f"Estimated cost (${est_dict['total']:.2f}) exceeds max_budget_usd (${request.limits.max_budget_usd:.2f})."
            )
        if (
            request.limits.max_compute_units
            and est_dict.get("unit") == "CU"
            and est_dict.get("total")
            and est_dict["total"] > request.limits.max_compute_units
        ):
            warnings.append(
                f"Estimated usage ({est_dict['total']:.2f} CU) exceeds max_compute_units ({request.limits.max_compute_units:.2f} CU)."
            )
        est_dict["warnings"] = warnings
        return {
            "provider_id": request.provider_id,
            "resolved_provider_id": resolved_provider,
            "storage_id": request.storage_id,
            "estimate": est_dict,
            "limits": request.limits.model_dump(mode="json"),
        }

    def cancel(self, job_id: str, *, force: bool = False) -> dict:
        row = self.store.cancel(job_id, force=force)
        if force and row["state"] not in TERMINAL:
            self.providers[row["provider_id"]].request_cancel(_execution(row), force=True)
        return self.store.get(job_id)

    def reassign_job(
        self,
        job_id: str,
        *,
        provider_id: str | None = None,
        storage_id: str | None = None,
        limits: Limits | None = None,
        target_options: dict[str, Any] | None = None,
    ) -> dict:
        row = self.store.get(job_id)
        next_provider = provider_id
        if provider_id == "auto":
            execution = _execution(row)
            cfg = execution.spec.read_config(execution.folder)
            next_provider = self._resolve_auto_provider(
                execution.project,
                execution.spec.task,
                limits or execution.limits,
                target_options if target_options is not None else execution.target_options,
                cfg,
            )
        if next_provider is not None and not self._provider_available(next_provider):
            raise ValueError("Compute provider is unavailable or not configured")
        if storage_id is not None and storage_id not in self.storage:
            raise ValueError("Storage target is unavailable")
        if target_options is not None:
            reject_secrets(target_options)
        return self.store.reassign_job(
            job_id,
            provider_id=next_provider,
            storage_id=storage_id,
            limits_json=limits.model_dump_json() if limits is not None else None,
            target_options=target_options,
        )

    def terminate_project_jobs(self, project: Path) -> int:
        target = project.resolve()
        active = [r for r in self.store.list_jobs(target) if r["state"] not in TERMINAL]
        for row in active:
            self.cancel(row["id"], force=True)
        for _ in range(25):
            if not any(r["state"] not in TERMINAL for r in self.store.list_jobs(target)):
                break
            self.tick()
            time.sleep(0.05)
        return len(active)

    def enqueue(self, project: Path, request: Submission, *, config=None, resumed_from=None):
        project = project.resolve()
        if request.storage_id not in self.storage:
            raise ValueError("Compute or storage target is unavailable")
        if request.provider_id != "auto" and not self._provider_available(request.provider_id):
            raise ValueError("Compute or storage target is unavailable")
        if request.depends_on:
            parent = self.store.get(request.depends_on)
            if parent["project"] != str(project):
                raise ValueError("Dependencies must belong to the same project")
            if parent["state"] in TERMINAL and parent["state"] != State.COMPLETED:
                raise ValueError("Dependency did not complete successfully")
        cfg = config or load_config(project / "fit.yaml")
        resolved_provider = (
            self._resolve_auto_provider(project, request.task, request.limits, request.target_options, cfg)
            if request.provider_id == "auto"
            else request.provider_id
        )
        if not self._provider_available(resolved_provider):
            raise ValueError("Compute or storage target is unavailable")
        reject_secrets(request.target_options)

        job_id = "job_" + uuid.uuid4().hex
        folder = project / "jobs" / job_id
        spec = freeze(project, folder, request.task, cfg)
        now = time.time()
        try:
            with self.store.write() as db:
                db.execute(
                    """INSERT INTO jobs(id,project,kind,spec,limits_json,provider_id,storage_id,
                    depends_on,resumed_from,state,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        job_id,
                        str(project),
                        request.task.kind,
                        spec.model_dump_json(),
                        request.limits.model_dump_json(),
                        resolved_provider,
                        request.storage_id,
                        request.depends_on,
                        resumed_from,
                        State.QUEUED,
                        now,
                        now,
                    ),
                )
                if request.target_options:
                    self.store.set_job_options(db, job_id, request.target_options)
                self.store.event(
                    db,
                    job_id,
                    "state",
                    {"state": State.QUEUED, "requested_provider": request.provider_id, "provider_id": resolved_provider},
                )
        except Exception:
            (folder / "job_spec.json").unlink(missing_ok=True)
            (folder / "fit.yaml").unlink(missing_ok=True)
            folder.rmdir()
            raise
        return self.store.get(job_id)

    def resume(self, job_id: str, *, provider_id: str | None = None, limits: Limits | None = None):
        row = self.store.get(job_id)
        execution = _execution(row)
        if row["state"] not in (State.PREEMPTED, State.CANCELLED, State.FAILED) or not row["checkpoint_uri"]:
            raise ValueError("An interrupted job with a durable checkpoint is required")
        task = execution.spec.task
        if task.kind != "pretrain":
            raise ValueError("Only pretraining checkpoints support exact optimizer and data-loader resume")
        path = self.storage[row["storage_id"]].resolve(row["checkpoint_uri"])
        if not (path / "trainer_state.json").is_file():
            raise ValueError("Checkpoint is no longer available")
        ref = path.relative_to(execution.project).as_posix() if path.is_relative_to(execution.project) else str(path)
        task = task.model_copy(update={"resume_checkpoint": ref, "run_id": "run_" + uuid.uuid4().hex[:12]})
        request = Submission(
            task=task,
            provider_id=provider_id or row["provider_id"],
            storage_id=row["storage_id"],
            limits=limits or execution.limits,
            target_options=execution.target_options,
        )
        return self.enqueue(
            execution.project,
            request,
            config=execution.spec.read_config(execution.folder),
            resumed_from=job_id,
        )

    def logs(self, job_id: str, cursor: int = 0):
        row = self.store.get(job_id)
        try:
            execution = _execution(row)
        except Exception:  # noqa: BLE001
            # Legacy or minimal terminal job rows without a full JobSpec bundle.
            return [], cursor
        provider = self.providers.get(row["provider_id"])
        if provider is None:
            return [], cursor
        return provider.stream_logs(execution, cursor)

    def test_provider(self, provider_id: str) -> dict[str, Any]:
        if provider_id not in self.providers:
            raise ValueError(f"Unknown provider {provider_id!r}")
        prov = self.providers[provider_id]
        prov.validate_auth()
        quota = prov.get_quota_or_balance()
        active_instances = (
            prov.list_active_instances() if hasattr(prov, "list_active_instances") else []
        )
        return {"connected": True, "provider_id": provider_id, "quota": quota, "active_instances": active_instances}

    def test_storage(self, storage_id: str) -> dict[str, Any]:
        if storage_id not in self.storage:
            raise ValueError(f"Unknown storage target {storage_id!r}")
        self.storage[storage_id].validate_auth()
        return {"connected": True, "storage_id": storage_id}

    def detect_orphans(self) -> list[dict[str, Any]]:
        """Compare live remote cloud instances against active SQLite queue jobs."""
        active_jobs = {r["id"]: r for r in self.store.list_jobs() if r["state"] not in TERMINAL}
        active_instance_ids: set[tuple[str, str]] = set()
        for row in active_jobs.values():
            handle = json.loads(row["handle"] or "{}")
            inst_id = handle.get("instance_id") or handle.get("session_id")
            if inst_id is not None:
                active_instance_ids.add((row["provider_id"], str(inst_id)))

        orphans: list[dict[str, Any]] = []
        for pid, prov in self.providers.items():
            lister = getattr(prov, "list_active_instances", None)
            if not callable(lister):
                continue
            try:
                live_instances = lister()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Orphan probe failed for %s: %s", pid, exc)
                continue
            for inst in live_instances or []:
                iid = str(inst.get("id") or inst.get("instance_id") or "")
                if not iid:
                    continue
                if (pid, iid) not in active_instance_ids:
                    orphans.append(
                        {
                            "provider_id": pid,
                            "instance_id": iid,
                            "label": inst.get("label") or "",
                            "gpu_name": inst.get("gpu_name") or "",
                            "status": inst.get("status") or "running",
                            "dph_total": float(inst.get("dph_total") or 0.0),
                        }
                    )
        return orphans

    def sweep_orphans(self, provider_id: str | None = None) -> dict[str, Any]:
        orphans = self.detect_orphans()
        if provider_id:
            orphans = [o for o in orphans if o["provider_id"] == provider_id]
        destroyed: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        for item in orphans:
            pid = item["provider_id"]
            iid = item["instance_id"]
            prov = self.providers.get(pid)
            try:
                if pid == "vast_ai" and hasattr(prov, "client"):
                    prov.client().destroy_instance(int(iid))
                    self.store.mark_remote_instance_verified(pid, iid, "destroyed")
                elif pid == "google_colab" and hasattr(prov, "_run_cli"):
                    prov._run_cli(["stop", "--name", iid])
                    self.store.mark_remote_instance_verified(pid, iid, "stopped")
                destroyed.append(item)
            except Exception as exc:  # noqa: BLE001
                errors.append({**item, "error": str(exc)})
        return {"destroyed": destroyed, "errors": errors, "remaining": self.detect_orphans()}

    def _emit_sync_event(self, job_id: str, payload: dict[str, Any]) -> None:
        with self.store.write() as db:
            self.store.event(db, job_id, "sync_progress", payload)

    def _get_storage_with_sync(self, storage_id: str, job_id: str) -> StorageProvider:
        target = self.storage[storage_id]
        if hasattr(target, "emit_sync"):
            # Bind a per-job callback without mutating the shared instance across threads.
            row = next((r for r in self.store.list_storage_targets() if r["id"] == storage_id), None)
            if row and row["id"] != "local":
                return build_storage_provider(
                    row, self.secrets, emit_sync=lambda p: self._emit_sync_event(job_id, p)
                )
        return target

    def tick(self):
        with self._tick_lock:
            self.store.admit()
            for job_id in self.store.active_ids():
                row = self.store.claim(job_id)
                if row:
                    self._advance(row)

    def _advance(self, row):
        job_id = row["id"]
        state = State(row["state"])
        changes: dict[str, Any] = {"lease": None, "lease_until": None}
        next_state = None
        samples = []
        try:
            compute = self.providers[row["provider_id"]]
            storage = self._get_storage_with_sync(row["storage_id"], job_id)
            execution = _execution(row)
            cancel = row["cancel_requested_at"] is not None
            if cancel and state in (State.PROVISIONING, State.SYNCING_IN):
                next_state = State.TEARDOWN
                changes["outcome"] = State.CANCELLED
            elif state == State.PROVISIONING:
                compute.validate_auth()
                storage.validate_auth()
                changes["handle"] = json.dumps(compute.provision(execution))
                next_state = State.SYNCING_IN
            elif state == State.SYNCING_IN:
                parent = self.store.get(row["depends_on"]) if row["depends_on"] else None
                spec = storage.bind_inputs(
                    execution,
                    _execution(parent) if parent else None,
                    parent["checkpoint_uri"] if parent else None,
                )
                path = execution.folder / "job_spec.json"
                disk = JobSpec.model_validate_json(path.read_bytes())
                if disk != execution.spec and disk != spec:
                    raise ValueError("Job specification changed after enqueue")
                if disk != spec:
                    _atomic_write_json(path, spec.model_dump(mode="json"))
                execution = replace(execution, spec=spec)
                changes["spec"] = spec.model_dump_json()
                compute.sync_in(execution, storage)
                changes.update(handle=json.dumps(compute.start_job(execution)), last_progress_at=time.time())
                next_state = State.RUNNING
            elif state == State.RUNNING:
                report = compute.poll_telemetry(execution, row["cursor"])
                samples = report.samples
                if samples:
                    changes.update(telemetry=samples[-1].model_dump_json(), cursor=report.cursor)
                    previous = json.loads(row["telemetry"] or "{}")
                    if any(
                        s.step != previous.get("step")
                        or (s.step is None and s.progress_pct != previous.get("progress_pct"))
                        for s in samples
                    ):
                        changes["last_progress_at"] = time.time()
                if report.outcome:
                    next_state = State.SYNCING_OUT
                    changes["outcome"] = State.CANCELLED if cancel else report.outcome
                    if report.error and not cancel:
                        changes["error"] = report.error
                else:
                    now = time.time()
                    elapsed_s = max(0.0, now - float(row["started_at"] or now))
                    runtime = execution.limits.max_runtime_minutes
                    idle = execution.limits.idle_timeout_minutes
                    max_usd = execution.limits.max_budget_usd
                    max_cu = execution.limits.max_compute_units
                    last = changes.get("last_progress_at", row["last_progress_at"]) or now
                    rate = float(execution.handle.get("hourly_rate") or 0.0)
                    unit = str(execution.handle.get("unit") or "USD")
                    spent = (elapsed_s / 3600.0) * rate if rate > 0 else 0.0

                    reason = None
                    if runtime and elapsed_s >= runtime * 60:
                        reason = "Runtime limit reached"
                    elif idle and now - last >= idle * 60:
                        reason = "Idle limit reached"
                    elif max_usd and unit == "USD" and spent >= max_usd:
                        reason = "Budget limit reached"
                    elif max_cu and unit == "CU" and spent >= max_cu:
                        reason = "Compute unit limit reached"
                    if reason and not cancel:
                        changes.update(cancel_requested_at=now, error=reason)
                    if cancel or reason:
                        compute.request_cancel(execution)
            elif state == State.SYNCING_OUT:
                changes["checkpoint_uri"] = compute.sync_out(execution, storage)
                next_state = State.TEARDOWN
            elif state == State.TEARDOWN:
                outcome = State(row["outcome"])
                compute.cancel_and_teardown(execution, outcome)
                next_state = outcome
        except Exception as exc:  # noqa: BLE001
            changes["error"] = str(exc) or type(exc).__name__
            if state == State.TEARDOWN:
                changes["lease_until"] = time.time() + 5
            elif state == State.RUNNING:
                changes.update(cancel_requested_at=time.time(), outcome=State.FAILED)
            else:
                next_state = State.TEARDOWN
                changes["outcome"] = State.FAILED

        with self.store.write() as db:
            current = self.store.row(db, job_id)
            if current["lease"] != row["lease"]:
                return
            if next_state == State.SYNCING_OUT and current["cancel_requested_at"]:
                changes["outcome"] = current["outcome"] or State.CANCELLED
            for sample in samples:
                self.store.event(db, job_id, "telemetry", sample.model_dump())
            if changes.get("error") and changes["error"] != row["error"]:
                self.store.event(db, job_id, "error", {"message": changes["error"]})
            if next_state:
                self.store.transition(db, job_id, next_state, **changes)
            else:
                self.store.update(db, job_id, **changes)
