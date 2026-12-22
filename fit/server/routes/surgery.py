"""Checkpoints, lineage DAG, and Model Surgery (DUS, Vocab Resize, CPT) API."""

from __future__ import annotations

import json
import shutil
from contextlib import closing
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from fit.core.storage_paths import resolve_storage_paths
from fit.modeling.surgery import cpt_load, depth_upscale, vocab_resize
from fit.posttrain.checkpoints import inspect_checkpoint_capabilities
from fit.telemetry import storage

router = APIRouter(prefix="/api", tags=["surgery"])


class DUSRequest(BaseModel):
    source_checkpoint_id: str | None = None
    source_checkpoint_path: str | None = None
    target_n_layers: int
    layer_map: list[int] | None = None
    residual_scale: float = 1.0
    output_name: str | None = None
    output_dir: str | None = None
    async_job: bool = False


class VocabResizeRequest(BaseModel):
    source_checkpoint_id: str | None = None
    source_checkpoint_path: str | None = None
    new_vocab_size: int
    init_method: str = "mean"
    noise_std: float = 0.0
    output_name: str | None = None
    output_dir: str | None = None
    async_job: bool = False


class CPTRequest(BaseModel):
    source_path: str
    output_name: str | None = None
    output_dir: str | None = None
    async_job: bool = False


def _default_surgery_base(proj: Path) -> Path:
    from fit.config.composer import load_config

    cfg = load_config(proj / "fit.yaml") if (proj / "fit.yaml").is_file() else None
    return resolve_storage_paths(proj, cfg)["checkpoints_dir"] / "surgery"


def _resolve_surgery_out_dir(proj: Path, output_dir: str | None, out_name: str) -> Path:
    if output_dir and output_dir.strip():
        clean = output_dir.strip()
        if len(clean) >= 2 and clean[0] == clean[-1] and clean[0] in ("'", '"'):
            clean = clean[1:-1].strip()
        if clean:
            base = Path(clean).expanduser()
            base = base.resolve() if base.is_absolute() else (proj / base).resolve()
            return base / out_name
    return _default_surgery_base(proj) / out_name


def _resolve_ckpt(proj: Path, ckpt_id: str | None, ckpt_path: str | None) -> Path:
    if ckpt_path:
        p = Path(ckpt_path)
        return p if p.is_absolute() else (proj / p).resolve()
    if not ckpt_id:
        raise HTTPException(
            status_code=400, detail="Provide source_checkpoint_id or source_checkpoint_path"
        )
    with closing(storage.connect(proj / "fit.db")) as db:
        row = db.execute("SELECT path FROM checkpoints WHERE id = ?", (ckpt_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Checkpoint {ckpt_id!r} not found")
    p = Path(row["path"])
    return p if p.is_absolute() else (proj / p).resolve()


@router.get("/checkpoints")
def list_checkpoints_and_dag(request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    db_path = proj / "fit.db"
    if not db_path.is_file():
        return {"checkpoints": [], "dag": {"nodes": [], "edges": []}}

    with closing(storage.connect(db_path)) as db:
        rows = db.execute("SELECT * FROM checkpoints ORDER BY created_at ASC, step ASC").fetchall()

    checkpoints: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, str]] = []

    for r in rows:
        item = dict(r)
        item["val_bpb"] = json.loads(item.pop("val_bpb_json", "{}") or "{}")
        p = Path(item["path"])
        abs_p = p if p.is_absolute() else (proj / p).resolve()
        prov_path = abs_p / "surgery_provenance.json"
        provenance = (
            json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.is_file() else None
        )
        caps = inspect_checkpoint_capabilities(abs_p) if abs_p.is_dir() else {}
        pt_meta_path = abs_p / "posttrain_meta.json"
        pt_meta = None
        if pt_meta_path.is_file():
            try:
                pt_meta = json.loads(pt_meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pt_meta = None
        item["abs_path"] = str(abs_p)
        item["provenance"] = provenance
        item["stage"] = str((pt_meta or {}).get("stage") or item.get("phase") or "pretrained")
        item["capabilities"] = caps
        item["mtp_capable"] = bool(caps.get("mtp_capable"))
        item["mtp_num_predict"] = int(caps.get("mtp_num_predict") or 1)
        item["mtp_source"] = caps.get("mtp_source")
        item["model_type"] = caps.get("model_type")
        item["default_chat_preset"] = caps.get("default_chat_preset") or "auto_chat"
        checkpoints.append(item)

        nodes.append(
            {
                "id": item["id"],
                "run_id": item["run_id"],
                "step": item["step"],
                "tokens_seen": item["tokens_seen"],
                "phase": item["phase"],
                "is_milestone": bool(item["is_milestone"]),
                "val_bpb": item["val_bpb"],
                "layer_map": provenance.get("layer_map") if provenance else None,
            }
        )
        if item.get("parent_id"):
            edges.append({"source": str(item["parent_id"]), "target": str(item["id"])})

    return {
        "checkpoints": checkpoints,
        "dag": {"nodes": nodes, "edges": edges},
    }


@router.post("/surgery/dus")
def run_dus(req: DUSRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    proj = state.require_project()
    src = _resolve_ckpt(proj, req.source_checkpoint_id, req.source_checkpoint_path)
    out_name = req.output_name or f"dus_{req.target_n_layers}L"
    out_dir = _resolve_surgery_out_dir(proj, req.output_dir, out_name)
    if req.async_job:
        if not src.exists():
            raise HTTPException(status_code=404, detail=f"Checkpoint not found: {src}")
        job = state.supervisor.launch_job(
            proj,
            "surgery",
            {
                "op": "dus",
                "source_dir": str(src),
                "output_dir": str(out_dir),
                "target_n_layers": int(req.target_n_layers),
                "layer_map": req.layer_map,
                "residual_scale": float(req.residual_scale),
            },
        )
        return {"async": True, "job": job}
    with closing(storage.TelemetryStorage(proj / "fit.db")) as store:
        return depth_upscale(
            src,
            out_dir,
            target_n_layers=int(req.target_n_layers),
            layer_map=req.layer_map,
            residual_scale=float(req.residual_scale),
            storage=store,
            project_dir=proj,
        )


@router.post("/surgery/vocab-resize")
def run_vocab_resize(req: VocabResizeRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    proj = state.require_project()
    src = _resolve_ckpt(proj, req.source_checkpoint_id, req.source_checkpoint_path)
    out_name = req.output_name or f"vocab_{req.new_vocab_size}"
    out_dir = _resolve_surgery_out_dir(proj, req.output_dir, out_name)
    if req.async_job:
        if not src.exists():
            raise HTTPException(status_code=404, detail=f"Checkpoint not found: {src}")
        if int(req.new_vocab_size) % 16 != 0:
            raise HTTPException(
                status_code=400,
                detail=f"new_vocab_size must be divisible by 16, got {req.new_vocab_size}",
            )
        job = state.supervisor.launch_job(
            proj,
            "surgery",
            {
                "op": "vocab_resize",
                "source_dir": str(src),
                "output_dir": str(out_dir),
                "new_vocab_size": int(req.new_vocab_size),
                "init_method": req.init_method,
                "noise_std": float(req.noise_std),
            },
        )
        return {"async": True, "job": job}
    with closing(storage.TelemetryStorage(proj / "fit.db")) as store:
        return vocab_resize(
            src,
            out_dir,
            new_vocab_size=int(req.new_vocab_size),
            init_method=req.init_method,
            noise_std=float(req.noise_std),
            storage=store,
            project_dir=proj,
        )


@router.post("/surgery/cpt")
def run_cpt(req: CPTRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    proj = state.require_project()
    clean_src = req.source_path.strip()
    if len(clean_src) >= 2 and clean_src[0] == clean_src[-1] and clean_src[0] in ("'", '"'):
        clean_src = clean_src[1:-1].strip()
    src = Path(clean_src).expanduser()
    if not src.is_absolute():
        src = (proj / src).resolve()
    else:
        src = src.resolve()
    if not src.exists():
        raise HTTPException(status_code=404, detail=f"CPT source path not found: {src}")
    out_name = req.output_name or f"cpt_{src.name}"
    out_dir = _resolve_surgery_out_dir(proj, req.output_dir, out_name)
    if req.async_job:
        job = state.supervisor.launch_job(
            proj,
            "surgery",
            {
                "op": "cpt",
                "source_path": str(src),
                "output_dir": str(out_dir),
            },
        )
        return {"async": True, "job": job}
    with closing(storage.TelemetryStorage(proj / "fit.db")) as store:
        return cpt_load(src, out_dir, storage=store, project_dir=proj)


@router.delete("/checkpoints/{checkpoint_id}")
def delete_checkpoint(checkpoint_id: str, request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    with closing(storage.connect(proj / "fit.db")) as db:
        row = db.execute("SELECT path FROM checkpoints WHERE id = ?", (checkpoint_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail=f"Checkpoint {checkpoint_id!r} not found")
        p = Path(row["path"])
        abs_p = p if p.is_absolute() else (proj / p).resolve()
        ckpt_root = _default_surgery_base(proj).parent.resolve()
        if abs_p.is_dir() and (
            abs_p.is_relative_to(proj.resolve()) or abs_p.is_relative_to(ckpt_root)
        ):
            shutil.rmtree(abs_p, ignore_errors=True)
        db.execute("DELETE FROM checkpoints WHERE id = ?", (checkpoint_id,))
        db.commit()
    return {"deleted": checkpoint_id}
