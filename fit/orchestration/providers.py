"""Ports used by the scheduler. Adapters own authentication and external resources."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from fit.orchestration.spec import JobSpec, Limits, State, Telemetry


@dataclass(frozen=True)
class Execution:
    project: Path
    spec: JobSpec
    limits: Limits
    handle: dict[str, Any]
    target_options: dict[str, Any] = field(default_factory=dict)

    @property
    def folder(self) -> Path:
        return self.project / "jobs" / self.spec.job_id


@dataclass(frozen=True)
class Estimate:
    transfer_bytes: int
    vram_fits: bool | None
    hourly_rate: float
    unit: str
    total: float | None
    vram_required_gb: float | None = None
    estimated_duration_hours: float | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Poll:
    """None means the worker still owns the compute slot."""

    outcome: State | None
    samples: list[Telemetry]
    cursor: int
    error: str | None = None


class StorageProvider(Protocol):
    def bind_inputs(self, execution: Execution, parent: Execution | None, checkpoint_uri: str | None) -> JobSpec: ...
    def validate_auth(self) -> None: ...
    def sync_in(self, execution: Execution) -> None: ...
    def sync_out(self, execution: Execution) -> str | None:
        """Return the last durable checkpoint URI, if any."""
        ...

    def resolve(self, uri: str) -> Path: ...


class ComputeProvider(Protocol):
    """Calls must be idempotent per job ID, including after an interrupted dispatch."""

    def validate_auth(self) -> None: ...
    def get_quota_or_balance(self) -> dict: ...
    def list_hardware_options(self) -> list[dict]: ...
    def estimate_cost(self, execution: Execution) -> Estimate: ...
    def provision(self, execution: Execution) -> dict: ...
    def sync_in(self, execution: Execution, storage: StorageProvider) -> None: ...
    def start_job(self, execution: Execution) -> dict: ...
    def poll_telemetry(self, execution: Execution, cursor: int) -> Poll: ...
    def stream_logs(self, execution: Execution, cursor: int) -> tuple[list[dict], int]: ...
    def sync_out(self, execution: Execution, storage: StorageProvider) -> str | None: ...
    def request_cancel(self, execution: Execution, *, force: bool = False) -> None: ...
    def cancel_and_teardown(self, execution: Execution, outcome: State, *, force: bool = False) -> None: ...

