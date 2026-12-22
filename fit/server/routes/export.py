"""Export (HF safetensors, GGUF, Model Card) and Local Inference Playground API."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from fit.config.composer import load_config
from fit.core.storage_paths import resolve_storage_paths
from fit.export.gguf_export import export_gguf
from fit.export.hf_export import export_hf
from fit.export.model_card import generate_model_card
from fit.posttrain.chat import GenerationConfig, generate_raw_completion
from fit.runtime.trainer import _find_latest_tokenizer
from fit.telemetry import storage

router = APIRouter(prefix="/api", tags=["export"])


class ExportHFRequest(BaseModel):
    checkpoint_id: str | None = None
    checkpoint_path: str | None = None
    architecture: Literal["llama", "qwen2"] = "llama"
    output_name: str | None = None
    output_dir: str | None = None
    async_job: bool = False


class ExportGGUFRequest(BaseModel):
    checkpoint_id: str | None = None
    checkpoint_path: str | None = None
    quantizations: list[str] = ["F16", "Q8_0", "Q4_K_M"]
    llama_cpp_dir: str | None = None
    output_name: str | None = None
    output_dir: str | None = None
    async_job: bool = False


class ModelCardRequest(BaseModel):
    checkpoint_id: str | None = None
    checkpoint_path: str | None = None
    output_dir: str | None = None
    async_job: bool = False


class InferenceRequest(BaseModel):
    checkpoint_id: str | None = None
    checkpoint_path: str | None = None
    prompt: str
    max_new_tokens: int = Field(default=64, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0.0, le=5.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    top_k: int = Field(default=40, ge=0, le=10000)
    min_p: float = Field(default=0.0, ge=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, ge=0.5, le=5.0)
    seed: int = 1337
    top_logprobs: int = Field(default=5, ge=1, le=10)
    use_mtp: bool = False
    mtp_steps: int = Field(default=1, ge=1, le=8)


def _resolve_ckpt(proj: Path, ckpt_id: str | None, ckpt_path: str | None) -> Path:
    if ckpt_path:
        p = Path(ckpt_path)
        return p if p.is_absolute() else (proj / p).resolve()
    with closing(storage.connect(proj / "fit.db")) as db:
        if ckpt_id:
            row = db.execute("SELECT path FROM checkpoints WHERE id = ?", (ckpt_id,)).fetchone()
        else:
            row = db.execute(
                "SELECT path FROM checkpoints ORDER BY created_at DESC, step DESC LIMIT 1"
            ).fetchone()
    if row is None:
        raise HTTPException(
            status_code=404,
            detail="No checkpoint available yet. Train a model or import a checkpoint first.",
        )
    p = Path(row["path"])
    return p if p.is_absolute() else (proj / p).resolve()


def _resolve_export_base(proj: Path, output_dir: str | None) -> Path:
    if output_dir and output_dir.strip():
        clean = output_dir.strip()
        if len(clean) >= 2 and clean[0] == clean[-1] and clean[0] in ("'", '"'):
            clean = clean[1:-1].strip()
        if clean:
            p = Path(clean).expanduser()
            return p.resolve() if p.is_absolute() else (proj / p).resolve()
    cfg = load_config(proj / "fit.yaml") if (proj / "fit.yaml").is_file() else None
    return resolve_storage_paths(proj, cfg)["exports_dir"]


@router.post("/export/hf")
def api_export_hf(req: ExportHFRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    proj = state.require_project()
    ckpt = _resolve_ckpt(proj, req.checkpoint_id, req.checkpoint_path)
    tok_path, _ = _find_latest_tokenizer(proj)
    base_dir = _resolve_export_base(proj, req.output_dir)
    out_dir = base_dir / (req.output_name or f"hf_{ckpt.name}")
    if req.async_job:
        job = state.supervisor.launch_job(
            proj,
            "export",
            {
                "op": "hf",
                "checkpoint_path": str(ckpt),
                "architecture": req.architecture,
                "output_dir": str(out_dir),
            },
        )
        return {"async": True, "job": job}
    return export_hf(ckpt, tok_path, out_dir, architecture=req.architecture)


@router.post("/export/gguf")
def api_export_gguf(req: ExportGGUFRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    proj = state.require_project()
    ckpt = _resolve_ckpt(proj, req.checkpoint_id, req.checkpoint_path)
    try:
        tok_path: Path | None = _find_latest_tokenizer(proj)[0]
    except FileNotFoundError:
        tok_path = None
    base_dir = _resolve_export_base(proj, req.output_dir)
    out_dir = base_dir / (req.output_name or f"gguf_{ckpt.name}")
    if req.async_job:
        job = state.supervisor.launch_job(
            proj,
            "export",
            {
                "op": "gguf",
                "checkpoint_path": str(ckpt),
                "tokenizer_path": str(tok_path) if tok_path is not None else None,
                "output_dir": str(out_dir),
                "quantizations": req.quantizations,
                "llama_cpp_dir": req.llama_cpp_dir,
            },
        )
        return {"async": True, "job": job}
    return export_gguf(
        ckpt,
        tok_path,
        out_dir,
        quantizations=req.quantizations,
        llama_cpp_dir=Path(req.llama_cpp_dir) if req.llama_cpp_dir else None,
    )


@router.post("/export/model-card")
def api_export_model_card(req: ModelCardRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    proj = state.require_project()
    ckpt = _resolve_ckpt(proj, req.checkpoint_id, req.checkpoint_path)
    base_dir = _resolve_export_base(proj, req.output_dir)
    out_path = base_dir / f"MODEL_CARD_{ckpt.name}.md"
    if req.async_job:
        job = state.supervisor.launch_job(
            proj,
            "export",
            {
                "op": "model_card",
                "checkpoint_path": str(ckpt),
                "output_path": str(out_path),
            },
        )
        return {"async": True, "job": job}
    markdown = generate_model_card(proj, ckpt, output_path=out_path)
    return {"path": str(out_path), "markdown": markdown}


@router.post("/inference/generate")
def api_inference_generate(req: InferenceRequest, request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    gen_cfg = GenerationConfig(
        max_new_tokens=max(1, min(2048, int(req.max_new_tokens))),
        temperature=float(req.temperature),
        top_p=float(req.top_p),
        top_k=int(req.top_k),
        min_p=float(req.min_p),
        repetition_penalty=float(req.repetition_penalty),
        seed=int(req.seed),
        use_mtp=bool(req.use_mtp),
        mtp_steps=int(req.mtp_steps),
    )
    try:
        return generate_raw_completion(
            proj,
            req.prompt,
            checkpoint_id=req.checkpoint_id,
            checkpoint_path=req.checkpoint_path,
            generation=gen_cfg,
            top_logprobs=max(1, min(10, int(req.top_logprobs))),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
