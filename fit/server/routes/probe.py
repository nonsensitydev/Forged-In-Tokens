"""Pre-Flight Hardware Prober API: parity check, VRAM sweep, and config auto-apply."""

from __future__ import annotations

import json
from typing import Any

import yaml
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from fit.config.composer import load_config
from fit.config.schema import FitConfig
from fit.runtime.prober import run_preflight_probe

router = APIRouter(prefix="/api/probe", tags=["probe"])


class RunProbeRequest(BaseModel):
    async_job: bool = True
    candidate_micro_batches: list[int] | None = None
    grad_ckpt_modes: list[str] | None = None


class ApplyProbeRequest(BaseModel):
    micro_batch_size: int | None = None
    grad_checkpointing: str | None = None


@router.post("/run")
def run_probe(req: RunProbeRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    proj = state.require_project()
    if req.async_job:
        return state.supervisor.launch_job(
            proj,
            "probe",
            {
                "candidate_micro_batches": req.candidate_micro_batches,
                "grad_ckpt_modes": req.grad_ckpt_modes,
            },
        )
    cfg = load_config(proj / "fit.yaml")
    res = run_preflight_probe(
        cfg,
        output_dir=proj / "probes",
        candidate_micro_batches=req.candidate_micro_batches,
        grad_ckpt_modes=req.grad_ckpt_modes,
    )
    return {"available": True, "probe": res}


@router.get("/latest")
def get_latest_probe(request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    probe_file = proj / "probes" / "preflight_probe.json"
    if not probe_file.is_file():
        return {"available": False}
    return {
        "available": True,
        "probe": json.loads(probe_file.read_text(encoding="utf-8")),
    }


@router.post("/apply")
def apply_probe_recommendation(req: ApplyProbeRequest, request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    cfg_path = proj / "fit.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    mbs = req.micro_batch_size
    ckpt = req.grad_checkpointing
    if mbs is None or ckpt is None:
        probe_file = proj / "probes" / "preflight_probe.json"
        if not probe_file.is_file():
            raise HTTPException(
                status_code=404,
                detail="No preflight_probe.json found; run Pre-Flight Probe first.",
            )
        rec = json.loads(probe_file.read_text(encoding="utf-8")).get("recommended")
        if not rec:
            raise HTTPException(status_code=400, detail="Latest probe has no safe recommendation")
        mbs = mbs if mbs is not None else int(rec["micro_batch_size"])
        ckpt = ckpt if ckpt is not None else str(rec["grad_checkpointing"])

    raw["optimizer"]["batch"]["micro_batch_size"] = int(mbs)
    raw["precision_and_kernels"]["grad_checkpointing"] = str(ckpt)
    cfg = FitConfig.model_validate(raw)
    yaml_text = yaml.safe_dump(
        cfg.model_dump(mode="json"), allow_unicode=True, sort_keys=False, width=120
    )
    cfg_path.write_text(yaml_text, encoding="utf-8", newline="\n")
    return {
        "applied": {"micro_batch_size": int(mbs), "grad_checkpointing": str(ckpt)},
        "config": cfg.model_dump(mode="json"),
        "yaml": yaml_text,
    }
