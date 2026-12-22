"""Hybrid Training plan, OS-agnostic paths, and detached WorkerSupervisor job wrappers."""

import json
import time
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from fit.hybrid.paths import default_corpus_root, default_hybrid_root
from fit.hybrid.prepare import atomic
from fit.hybrid.storage import address, verify
from fit.server.hybrid_activity import activity_rows

router = APIRouter(prefix="/api/hybrid", tags=["hybrid"])


def root() -> Path:
    return default_hybrid_root()


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stack: Literal["xla", "jax"] = "xla"
    provider: Literal["gs", "hf", "sb"] = "gs"
    location: str = Field(default="", max_length=160)
    hours: float = Field(default=4, ge=0.1, le=45)


class LaunchHybridJobRequest(BaseModel):
    step: Literal["tokenizer", "prepare", "train", "cloud_upload"]
    corpus_root: str | None = None
    out_dir: str | None = None
    tokenizer_path: str | None = None
    data_dir: str | None = None
    run_dir: str | None = None
    phase: Literal["smoke", "bulk", "cooldown"] = "smoke"
    smoke: bool = True
    device: str = "cuda:0"
    budget: int = 128_000_000
    resume: bool = False


class CancelHybridJobRequest(BaseModel):
    force: bool = False


@router.put("/plan")
def save_plan(plan: Plan):
    if plan.location:
        try:
            address(f"{plan.provider}://{plan.location}")
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    folder = root()
    folder.mkdir(parents=True, exist_ok=True)
    atomic(folder / "cloud.json", plan.model_dump())
    return plan


@router.get("/activity")
def activity():
    return {"jobs": activity_rows(root())}


@router.get("/jobs")
def list_hybrid_jobs(request: Request) -> dict[str, Any]:
    folder = root()
    if not folder.is_dir():
        return {"root": str(folder), "default_corpus": str(default_corpus_root()), "jobs": []}
    jobs = request.app.state.fit.supervisor.list_jobs(folder)
    hybrid_jobs = [j for j in jobs if str(j.get("kind", "")).startswith("hybrid_")]
    return {
        "root": str(folder),
        "default_corpus": str(default_corpus_root()),
        "jobs": hybrid_jobs,
    }


@router.post("/jobs/launch")
def launch_hybrid_job(req: LaunchHybridJobRequest, request: Request) -> dict[str, Any]:
    folder = root()
    folder.mkdir(parents=True, exist_ok=True)
    corpus = Path(req.corpus_root).expanduser().resolve() if req.corpus_root else default_corpus_root()
    if req.step == "tokenizer":
        kind = "hybrid_tokenizer"
        out_dir = Path(req.out_dir).expanduser().resolve() if req.out_dir else folder / "thai-unicode"
        params: dict[str, Any] = {"root": str(corpus), "out": str(out_dir), "budget": int(req.budget)}
    elif req.step == "prepare":
        kind = "hybrid_prepare"
        out_dir = Path(req.out_dir).expanduser().resolve() if req.out_dir else folder / ("pilot" if req.smoke else "bulk")
        tok = Path(req.tokenizer_path).expanduser().resolve() if req.tokenizer_path else folder / "thai-unicode" / "tokenizer.json"
        params = {"root": str(corpus), "out": str(out_dir), "tokenizer": str(tok), "smoke": bool(req.smoke)}
    elif req.step == "train":
        kind = "hybrid_train"
        data_dir = Path(req.data_dir).expanduser().resolve() if req.data_dir else folder / ("pilot" if req.phase == "smoke" else "bulk")
        run_dir = Path(req.run_dir).expanduser().resolve() if req.run_dir else folder / req.phase
        params = {
            "data": str(data_dir),
            "run": str(run_dir),
            "phase": req.phase,
            "device": req.device,
            "resume": bool(req.resume),
        }
    else:
        kind = "hybrid_cloud"
        params = {"root": str(folder)}
    job = request.app.state.fit.supervisor.launch_job(folder, kind, params)
    return {"job": job}


@router.post("/jobs/{job_id}/cancel")
def cancel_hybrid_job(
    job_id: str,
    request: Request,
    req: CancelHybridJobRequest | None = None,
) -> dict[str, Any]:
    folder = root()
    force = bool(req.force) if req is not None else False
    return request.app.state.fit.supervisor.cancel_job(folder, job_id, force=force)


@router.get("/status")
def status():
    folder = root()

    def read(file):
        try:
            return json.loads((folder / file).read_bytes())
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    latest = None
    losses = []
    age = None
    path = folder / "smoke/metrics.jsonl"
    if path.is_file():
        age = round(time.time() - path.stat().st_mtime)
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 40_960))
            for line in reversed(f.read().split(b"\n")):
                try:
                    row = json.loads(line)
                    losses.append(float(row["loss"]))
                    if latest is None:
                        latest = row
                    if len(losses) == 150:
                        break
                except (ValueError, KeyError, TypeError):
                    continue
    try:
        verify(folder)
        ready = True
    except (OSError, KeyError, ValueError):
        ready = False
    return {
        "root": str(folder),
        "default_corpus": str(default_corpus_root()),
        "plan": Plan.model_validate(read("cloud.json") or {}),
        "smoke": latest,
        "losses": losses[::-1],
        "age": age,
        "gate": read("smoke/gate.json"),
        "replay": read("smoke/replay.json"),
        "bulk": read("bulk/progress.json"),
        "inventory": read("bulk/manifest.json"),
        "audit": read("thai-unicode/audit.json"),
        "ready": ready,
    }
