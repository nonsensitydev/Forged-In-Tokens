"""Versioned, provider-independent input and output contracts for fit-runner."""

from __future__ import annotations

import hashlib
import re
import uuid
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from fit.config.composer import dump_yaml, load_config
from fit.config.schema import FitConfig
from fit.posttrain.dpo import DPOConfig
from fit.posttrain.sft import SFTConfig


class State(StrEnum):
    QUEUED = "QUEUED"
    PROVISIONING = "PROVISIONING"
    SYNCING_IN = "SYNCING_IN"
    RUNNING = "RUNNING"
    SYNCING_OUT = "SYNCING_OUT"
    TEARDOWN = "TEARDOWN"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    PREEMPTED = "PREEMPTED"


TERMINAL = {State.COMPLETED, State.FAILED, State.CANCELLED, State.PREEMPTED}
TRANSITIONS = {
    State.QUEUED: {State.PROVISIONING, State.CANCELLED},
    State.PROVISIONING: {State.SYNCING_IN, State.TEARDOWN},
    State.SYNCING_IN: {State.RUNNING, State.TEARDOWN},
    State.RUNNING: {State.SYNCING_OUT},
    State.SYNCING_OUT: {State.TEARDOWN},
    State.TEARDOWN: TERMINAL,
}


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,95}$")]
NonEmpty = Annotated[str, Field(min_length=1)]


class Preparation(Contract):
    kind: Literal["prep", "tokenize", "pack"]
    parquet: NonEmpty | None = None
    text_column: NonEmpty = "text"
    workers: int = Field(default=1, ge=1)
    streaming: bool = False
    prune_clean_after_pack: bool = False

    @model_validator(mode="after")
    def check_modes(self):
        if self.streaming and self.kind != "tokenize":
            raise ValueError("Streaming validation applies to tokenize only")
        if self.prune_clean_after_pack and self.kind != "pack":
            raise ValueError("Pruning requires a completed pack")
        return self


class Pretrain(Contract):
    kind: Literal["pretrain"]
    run_id: Identifier = Field(default_factory=lambda: "run_" + uuid.uuid4().hex[:12])
    run_name: NonEmpty | None = None
    max_steps: int | None = Field(default=None, ge=1)
    data_mode: Literal["packed", "streaming_parquet"] = "packed"
    pack_dir: NonEmpty | None = None
    tokenizer_path: NonEmpty | None = None
    resume_checkpoint: NonEmpty | None = None


class SFT(SFTConfig):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    kind: Literal["sft"]
    dataset_path: NonEmpty
    run_id: Identifier = Field(default_factory=lambda: "sft_" + uuid.uuid4().hex[:12])
    device: str = Field(default="auto", pattern=r"^(auto|cpu|cuda:\d+)$")


class DPO(DPOConfig):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    kind: Literal["dpo"]
    dataset_path: NonEmpty
    run_id: Identifier = Field(default_factory=lambda: "dpo_" + uuid.uuid4().hex[:12])
    device: str = Field(default="auto", pattern=r"^(auto|cpu|cuda:\d+)$")


class Evaluation(Contract):
    kind: Literal["eval"]
    run_id: Identifier | None = None
    checkpoint_path: NonEmpty | None = None
    tokenizer_path: NonEmpty | None = None
    benchmark_path: NonEmpty
    benchmark_name: NonEmpty | None = None
    step: int | None = Field(default=None, ge=0)


class Export(Contract):
    kind: Literal["export"]
    op: Literal["hf", "gguf", "model_card"]
    checkpoint_path: NonEmpty | None = None
    tokenizer_path: NonEmpty | None = None
    output_dir: NonEmpty | None = None
    output_path: NonEmpty | None = None
    architecture: str = "llama"
    quantizations: list[str] | None = None
    llama_cpp_dir: NonEmpty | None = None


Task = Annotated[Preparation | Pretrain | SFT | DPO | Evaluation | Export, Field(discriminator="kind")]


class Limits(Contract):
    max_runtime_minutes: float | None = Field(default=None, gt=0)
    idle_timeout_minutes: float | None = Field(default=None, gt=0)
    max_budget_usd: float | None = Field(default=None, gt=0)
    max_compute_units: float | None = Field(default=None, gt=0)
    keep_alive_on_failure: bool = False


class Submission(Contract):
    task: Task
    provider_id: Identifier = "local_gpu"
    storage_id: Identifier = "local"
    depends_on: Identifier | None = None
    limits: Limits = Field(default_factory=Limits)
    target_options: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_inputs(self):
        task = self.task
        if isinstance(task, (Evaluation, Export)) and not (task.checkpoint_path or self.depends_on):
            raise ValueError("Specify a checkpoint or a producer job")
        if isinstance(task, Evaluation) and not (task.run_id or self.depends_on):
            raise ValueError("Evaluation needs a run ID or a producer job")
        if self.target_options:
            reject_secrets(self.target_options)
        return self


class JobSpec(Contract):
    """Only execution inputs travel with the snapshot. Scheduling stays in SQLite."""

    version: Literal[1]
    job_id: Identifier
    config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    task: Task

    def read_config(self, folder: Path) -> FitConfig:
        raw = (folder / "fit.yaml").read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.config_sha256:
            raise ValueError("Frozen fit.yaml failed SHA-256 verification")
        import yaml

        return FitConfig.model_validate(yaml.safe_load(raw.decode("utf-8")))


class Telemetry(Contract):
    job_id: Identifier
    ts: float
    phase: str
    progress_pct: float | None = None
    step: int | None = None
    loss: float | None = None
    val_bpb: float | None = None
    tok_per_sec: float | None = None
    vram_gb: float | None = None
    eta_sec: float | None = None
    checkpoint_uri: str | None = None


def reject_secrets(value: object) -> None:
    """Reject credential fields, authenticated URLs and signed storage links in bundles."""
    if isinstance(value, dict):
        for key, item in value.items():
            if re.search(r"(^|_)(api_key|access_key|secret|secret_key|password|token|private_key|authorization)$", str(key), re.IGNORECASE) and item:
                raise ValueError("Store credentials outside job bundles")
            reject_secrets(item)
    elif isinstance(value, list):
        for item in value:
            reject_secrets(item)
    elif isinstance(value, str) and re.search(r"://[^/ ]+@|[?&](?:[^&=]*signature|token|access_token|api_key)=|-----BEGIN .*PRIVATE KEY-----", value, re.IGNORECASE):
        raise ValueError("Credential-bearing values cannot be included in job bundles")


def freeze(project: Path, folder: Path, task: Task, config: FitConfig | None = None) -> JobSpec:
    cfg = config or load_config(project / "fit.yaml")
    if isinstance(task, Pretrain) and task.run_name:
        cfg = cfg.model_copy(deep=True)
        cfg.experiment.run_name = task.run_name
    reject_secrets(cfg.model_dump(mode="json"))
    reject_secrets(task.model_dump(mode="json"))
    raw = dump_yaml(cfg).encode("utf-8")
    spec = JobSpec(version=1, job_id=folder.name, config_sha256=hashlib.sha256(raw).hexdigest(), task=task)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "fit.yaml").write_bytes(raw)
    (folder / "job_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    return spec

