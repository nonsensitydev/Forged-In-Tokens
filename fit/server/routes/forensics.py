"""Tier 3 Flight Recorder forensics API: incidents, decoded docs, eager replay, and traces."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path
from typing import Any

import torch
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from fit.config.composer import load_config
from fit.modeling.kernels import KernelDispatch
from fit.modeling.transformer import DecoderOnlyLM
from fit.runtime.flight_recorder import replay_incident_eager
from fit.runtime.trainer import _find_latest_pack_and_tokenizer
from fit.telemetry import storage

router = APIRouter(prefix="/api/runs", tags=["forensics"])


@router.get("/{run_id}/incidents")
def list_incidents(run_id: str, request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    with closing(storage.TelemetryStorage(proj / "fit.db")) as store:
        rows = store.list_incidents(run_id)
    out = []
    for r in rows:
        item = dict(r)
        item["batch_manifest"] = json.loads(item.pop("batch_manifest_json", "{}") or "{}")
        item["decoded_docs"] = json.loads(item.pop("decoded_docs_json", "[]") or "[]")
        item["layer_anomalies"] = json.loads(item.pop("layer_anomalies_json", "{}") or "{}")
        out.append(item)
    return {"run_id": run_id, "incidents": out}


@router.post("/{run_id}/incidents/{incident_id}/replay")
def replay_incident(run_id: str, incident_id: str, request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    with closing(storage.connect(proj / "fit.db")) as db:
        inc_row = db.execute(
            "SELECT * FROM incidents WHERE run_id = ? AND id = ?", (run_id, incident_id)
        ).fetchone()
        if inc_row is None:
            raise HTTPException(status_code=404, detail=f"Incident {incident_id!r} not found")
        ckpt_row = db.execute(
            "SELECT path FROM checkpoints WHERE run_id = ? ORDER BY step DESC LIMIT 1", (run_id,)
        ).fetchone()

    pack_dir, _ = _find_latest_pack_and_tokenizer(proj)
    if ckpt_row is not None:
        ckpt_dir = Path(ckpt_row["path"])
        if not ckpt_dir.is_absolute():
            ckpt_dir = (proj / ckpt_dir).resolve()
        cfg = load_config(ckpt_dir / "config.resolved.yaml")
        device = torch.device(cfg.experiment.device)
        dispatch = KernelDispatch.from_config(cfg, device)
        model = DecoderOnlyLM(cfg, kernel_dispatch=dispatch)
        model.load_state_dict(
            torch.load(ckpt_dir / "model.pt", map_location=device, weights_only=True)
        )
        dispatch.apply_to_model(model)
    else:
        cfg = load_config(proj / "fit.yaml")
        device = torch.device(cfg.experiment.device)
        dispatch = KernelDispatch.from_config(cfg, device)
        model = DecoderOnlyLM(cfg, kernel_dispatch=dispatch)
        dispatch.apply_to_model(model)

    return replay_incident_eager(dict(inc_row), model, pack_dir, device)


@router.get("/{run_id}/traces")
def list_traces(run_id: str, request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    traces_dir = proj / "runs" / run_id / "traces"
    if not traces_dir.is_dir():
        return {"run_id": run_id, "traces": []}
    files = [
        {"name": p.name, "bytes": p.stat().st_size}
        for p in sorted(traces_dir.glob("*.json"))
        if p.is_file()
    ]
    return {"run_id": run_id, "traces": files}


@router.get("/{run_id}/traces/{filename}")
def download_trace(run_id: str, filename: str, request: Request) -> FileResponse:
    proj = request.app.state.fit.require_project()
    traces_dir = (proj / "runs" / run_id / "traces").resolve()
    target = (traces_dir / filename).resolve()
    if not target.is_relative_to(traces_dir) or not target.is_file():
        raise HTTPException(status_code=404, detail="Trace file not found")
    return FileResponse(target, media_type="application/json", filename=target.name)
