"""Training run lifecycle API: start, pause, resume, branch WSD cooldown, control, and jobs."""

from __future__ import annotations

import json
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any, Literal

import yaml
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from fit.config.composer import deep_merge, load_config
from fit.config.schema import FitConfig
from fit.runtime.trainer import _find_latest_pack_and_tokenizer, _find_latest_tokenizer
from fit.telemetry import storage

router = APIRouter(prefix="/api", tags=["runs"])


class StartRunRequest(BaseModel):
    run_id: str | None = None
    run_name: str | None = None
    max_steps: int | None = None
    resume_checkpoint: str | None = None
    data_mode: Literal["auto", "packed", "streaming_parquet"] = "auto"
    overrides: dict[str, Any] | None = None


class ResumeRunRequest(BaseModel):
    checkpoint_id: str | None = None
    checkpoint_path: str | None = None
    max_steps: int | None = None


class BranchCooldownRequest(BaseModel):
    checkpoint_id: str | None = None
    checkpoint_path: str | None = None
    cooldown_tokens: int
    decay_shape: str = "cosine"
    min_lr_ratio: float | None = None
    max_steps: int | None = None
    run_name: str | None = None


class ControlRunRequest(BaseModel):
    action: str
    verbosity: int | None = None
    steps: int | None = None


class CancelJobRequest(BaseModel):
    force: bool = False


class PruneJobsRequest(BaseModel):
    statuses: list[str] = ["cancelled", "failed"]


def _resolve_checkpoint_path(
    proj: Path, run_id: str, ckpt_id: str | None, ckpt_path: str | None
) -> Path:
    if ckpt_path:
        p = Path(ckpt_path)
        return p if p.is_absolute() else (proj / p).resolve()
    with closing(storage.connect(proj / "fit.db")) as db:
        if ckpt_id:
            row = db.execute("SELECT path FROM checkpoints WHERE id = ?", (ckpt_id,)).fetchone()
        else:
            row = db.execute(
                "SELECT path FROM checkpoints WHERE run_id = ? ORDER BY step DESC LIMIT 1",
                (run_id,),
            ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"No checkpoint found for run {run_id!r}")
    p = Path(row["path"])
    return p if p.is_absolute() else (proj / p).resolve()


@router.get("/runs")
def list_runs(request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    proj = state.require_project()
    db_path = proj / "fit.db"
    if not db_path.is_file():
        return {"runs": []}

    jobs = state.supervisor.list_jobs(proj)
    job_by_run = {j.get("run_id"): j for j in jobs if j.get("kind") == "train" and j.get("run_id")}

    runs_out: list[dict[str, Any]] = []
    with closing(storage.TelemetryStorage(db_path)) as store:
        rows = store.conn.execute("SELECT * FROM runs ORDER BY started_at DESC").fetchall()
        for row in rows:
            item = dict(row)
            rid = item["id"]
            job = job_by_run.get(rid)
            if job and job.get("alive") and item["status"] in ("running", "thermal_paused"):
                item["alive"] = True
            elif item["status"] == "running" and (job is None or not job.get("alive")):
                item["alive"] = False
            else:
                item["alive"] = bool(job.get("alive")) if job else False

            latest_metrics: dict[str, float] = {}
            latest_step = 0
            latest_tokens = 0
            for key in (
                "train_loss",
                "val_bpb/overall",
                "val_bpb/th",
                "val_bpb/en",
                "val_bpb/code_switch",
                "tok_per_s",
                "mfu_pct",
            ):
                pts = store.query_scalar_metrics(rid, key, max_points=5)
                if pts:
                    last = pts[-1]
                    latest_metrics[key] = last.value
                    latest_step = max(latest_step, last.step)
                    latest_tokens = max(latest_tokens, last.tokens_seen)

            item["env"] = json.loads(item.pop("env_json", "{}") or "{}")
            item["latest_step"] = latest_step
            item["latest_tokens"] = latest_tokens
            item["latest_metrics"] = latest_metrics
            item["job_id"] = job.get("job_id") if job else None
            item["progress"] = job.get("progress") if job else None
            runs_out.append(item)

    return {"runs": runs_out}


def _resolve_train_data_inputs(
    proj: Path, cfg: FitConfig, requested_mode: str = "auto"
) -> tuple[str, Path | None, Path]:
    if requested_mode == "packed":
        pack_dir, tok_path = _find_latest_pack_and_tokenizer(proj)
        return "packed", pack_dir, tok_path
    if requested_mode == "streaming_parquet":
        if not cfg.data.sources:
            raise HTTPException(
                status_code=400,
                detail="Streaming Parquet mode requires at least one configured source in Data & Parquet Lab.",
            )
        tok_path, val_dir = _find_latest_tokenizer(proj)
        return "streaming_parquet", val_dir, tok_path
    # Auto: prefer pre-packed shards if present, otherwise stream straight from external .parquet files.
    try:
        pack_dir, tok_path = _find_latest_pack_and_tokenizer(proj)
        return "packed", pack_dir, tok_path
    except FileNotFoundError:
        if not cfg.data.sources:
            raise HTTPException(
                status_code=400,
                detail="No packed shards or configured Parquet sources found. Complete Step 1–3 in Data & Parquet Lab first.",
            ) from None
        try:
            tok_path, val_dir = _find_latest_tokenizer(proj)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=400,
                detail="No trained tokenizer found yet. Run Prepare (Direct Streaming or Pack) in Data & Parquet Lab first.",
            ) from exc
        return "streaming_parquet", val_dir, tok_path


def _checkpoint_loader_mode(ckpt_path: Path) -> str:
    state_file = ckpt_path / "trainer_state.json"
    if state_file.is_file():
        try:
            state = json.loads(state_file.read_text(encoding="utf-8"))
            mode = (state.get("loader_state") or {}).get("mode")
            if mode == "streaming_parquet":
                return "streaming_parquet"
        except (OSError, ValueError):
            pass
    return "packed"


@router.post("/runs/start")
def start_run(req: StartRunRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    proj = state.require_project()
    cfg_path = proj / "fit.yaml"

    if req.overrides or req.run_name:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if req.overrides:
            raw = deep_merge(raw, req.overrides)
        if req.run_name:
            raw.setdefault("experiment", {})["run_name"] = req.run_name
        cfg = FitConfig.model_validate(raw)
        cfg_path.write_text(
            yaml.safe_dump(
                cfg.model_dump(mode="json"), allow_unicode=True, sort_keys=False, width=120
            ),
            encoding="utf-8",
            newline="\n",
        )
    else:
        cfg = load_config(cfg_path)

    data_mode, pack_dir, tok_path = _resolve_train_data_inputs(proj, cfg, req.data_mode)
    run_id = req.run_id or f"run_{uuid.uuid4().hex[:10]}"
    params: dict[str, Any] = {
        "run_id": run_id,
        "data_mode": data_mode,
        "pack_dir": str(pack_dir) if pack_dir is not None else None,
        "tokenizer_path": str(tok_path),
        "max_steps": req.max_steps,
        "resume_checkpoint": req.resume_checkpoint,
    }
    job = state.supervisor.launch_job(proj, "train", params)
    return {
        "run_id": run_id,
        "data_mode": data_mode,
        "job": job,
        "device": cfg.experiment.device,
    }


@router.post("/runs/{run_id}/pause")
def pause_run(run_id: str, request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    proj = state.require_project()
    return state.supervisor.send_control(proj, run_id, "pause")


@router.post("/runs/{run_id}/resume")
def resume_run(run_id: str, req: ResumeRunRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    proj = state.require_project()
    ckpt_path = _resolve_checkpoint_path(proj, run_id, req.checkpoint_id, req.checkpoint_path)
    cfg = load_config(proj / "fit.yaml")
    ckpt_mode = _checkpoint_loader_mode(ckpt_path)
    data_mode, pack_dir, tok_path = _resolve_train_data_inputs(proj, cfg, ckpt_mode)
    job = state.supervisor.launch_job(
        proj,
        "train",
        {
            "run_id": run_id,
            "data_mode": data_mode,
            "pack_dir": str(pack_dir) if pack_dir is not None else None,
            "tokenizer_path": str(tok_path),
            "resume_checkpoint": str(ckpt_path),
            "max_steps": req.max_steps,
        },
    )
    return {
        "run_id": run_id,
        "data_mode": data_mode,
        "resumed_from": str(ckpt_path),
        "job": job,
    }


@router.post("/runs/{run_id}/branch-cooldown")
def branch_cooldown_run(
    run_id: str, req: BranchCooldownRequest, request: Request
) -> dict[str, Any]:
    state = request.app.state.fit
    proj = state.require_project()
    ckpt_path = _resolve_checkpoint_path(proj, run_id, req.checkpoint_id, req.checkpoint_path)
    cfg = load_config(proj / "fit.yaml")
    ckpt_mode = _checkpoint_loader_mode(ckpt_path)
    data_mode, pack_dir, tok_path = _resolve_train_data_inputs(proj, cfg, ckpt_mode)
    branch_run_id = f"run_cd_{uuid.uuid4().hex[:8]}"
    job = state.supervisor.launch_job(
        proj,
        "train",
        {
            "run_id": branch_run_id,
            "data_mode": data_mode,
            "pack_dir": str(pack_dir) if pack_dir is not None else None,
            "tokenizer_path": str(tok_path),
            "resume_checkpoint": str(ckpt_path),
            "max_steps": req.max_steps,
            "cooldown_branch": {
                "parent_run_id": run_id,
                "cooldown_tokens": int(req.cooldown_tokens),
                "decay_shape": req.decay_shape,
                "min_lr_ratio": req.min_lr_ratio,
            },
        },
    )
    return {
        "run_id": branch_run_id,
        "data_mode": data_mode,
        "parent_run_id": run_id,
        "from_checkpoint": str(ckpt_path),
        "job": job,
    }


@router.post("/runs/{run_id}/control")
def control_run(run_id: str, req: ControlRunRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    proj = state.require_project()
    payload: dict[str, Any] = {}
    if req.verbosity is not None:
        payload["verbosity"] = int(req.verbosity)
    if req.steps is not None:
        payload["steps"] = int(req.steps)
    return state.supervisor.send_control(proj, run_id, req.action, payload)


@router.get("/runs/{run_id}/logs")
def get_run_logs(run_id: str, request: Request, limit: int = 500) -> dict[str, Any]:
    state = request.app.state.fit
    proj = state.require_project()
    return {"run_id": run_id, "logs": state.supervisor.get_logs(proj, run_id=run_id, limit=limit)}


@router.get("/jobs")
def list_jobs(request: Request, limit: int = 200) -> dict[str, Any]:
    state = request.app.state.fit
    proj = state.active_project
    return {
        "jobs": state.supervisor.list_jobs(proj),
        "logs": state.supervisor.get_logs(proj, limit=limit),
    }


@router.post("/jobs/{job_id}/cancel")
def cancel_job(
    job_id: str,
    request: Request,
    req: CancelJobRequest | None = None,
) -> dict[str, Any]:
    state = request.app.state.fit
    proj = state.require_project()
    force = bool(req.force) if req is not None else False
    return state.supervisor.cancel_job(proj, job_id, force=force)


@router.post("/jobs/prune")
def prune_jobs(req: PruneJobsRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    proj = state.require_project()
    removed = state.supervisor.prune_jobs(proj, tuple(req.statuses))
    return {"removed": removed, "statuses": [s.lower() for s in req.statuses]}
