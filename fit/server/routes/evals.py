"""Post-train & checkpoint benchmark discovery and execution routes (`/api/eval/*`)."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from fit.posttrain.checkpoints import load_model_for_posttrain, resolve_checkpoint
from fit.telemetry import storage
from fit.telemetry.eval_results import discover_project_benchmark_results
from fit.telemetry.eval_suite import evaluate_jsonl_mc_benchmark

router = APIRouter(prefix="/api/eval", tags=["eval"])


class CheckpointBenchmarkRequest(BaseModel):
    checkpoint_id: str | None = None
    checkpoint_path: str | None = None
    benchmark_name: str = "checkpoint_mc"
    benchmark_path: str | None = None
    items: list[dict[str, Any]] | None = None
    run_id: str | None = None
    async_job: bool = True


@router.get("/results")
def api_get_eval_results(request: Request) -> dict[str, Any]:
    """Discover and aggregate saved benchmark results from `<project>/results/`."""
    proj = request.app.state.fit.require_project()
    return discover_project_benchmark_results(proj)


@router.post("/checkpoint-benchmark")
def api_run_checkpoint_benchmark(
    req: CheckpointBenchmarkRequest, request: Request
) -> dict[str, Any]:
    """Run a JSONL multiple-choice benchmark against any checkpoint (pretrain, HF, SFT, DPO, LoRA)."""
    state = request.app.state.fit
    proj = state.require_project()
    try:
        ckpt_info = resolve_checkpoint(
            proj,
            checkpoint_id=req.checkpoint_id,
            checkpoint_path=req.checkpoint_path,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if req.benchmark_path:
        clean = req.benchmark_path.strip()
        if len(clean) >= 2 and clean[0] == clean[-1] and clean[0] in ("'", '"'):
            clean = clean[1:-1].strip()
        bench_path = Path(clean).expanduser()
        bench_path = bench_path.resolve() if bench_path.is_absolute() else (proj / bench_path).resolve()
        if not bench_path.is_file():
            raise HTTPException(status_code=404, detail=f"Benchmark file not found: {bench_path}")
    elif req.items:
        eval_dir = proj / "evals"
        eval_dir.mkdir(parents=True, exist_ok=True)
        bench_path = eval_dir / f"{req.benchmark_name}.jsonl"
        bench_path.write_text(
            "\n".join(json.dumps(item, ensure_ascii=False) for item in req.items) + "\n",
            encoding="utf-8",
        )
    else:
        raise HTTPException(status_code=400, detail="Provide benchmark_path or inline items.")

    effective_run_id = req.run_id or ckpt_info.run_id

    if req.async_job:
        job = state.supervisor.launch_job(
            proj,
            "eval",
            {
                "run_id": effective_run_id,
                "checkpoint_id": ckpt_info.id,
                "checkpoint_path": str(ckpt_info.path),
                "benchmark_path": str(bench_path),
                "benchmark_name": req.benchmark_name,
                "step": int(ckpt_info.step),
            },
        )
        return {"async": True, "checkpoint": ckpt_info.to_dict(), "job": job}

    loaded = load_model_for_posttrain(
        proj,
        checkpoint_id=ckpt_info.id,
        checkpoint_path=ckpt_info.path,
    )
    with closing(storage.TelemetryStorage(proj / "fit.db")) as store:
        result = evaluate_jsonl_mc_benchmark(
            loaded.model,
            loaded.tokenizer,
            bench_path,
            benchmark_name=req.benchmark_name,
            step=int(ckpt_info.step),
            device=loaded.device,
            storage=store,
            run_id=effective_run_id,
        )
    return {"async": False, "checkpoint": ckpt_info.to_dict(), "result": result}


__all__ = ["router"]
