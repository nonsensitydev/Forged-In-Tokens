"""Telemetry query API: LTTB-downsampled scalars, layer trajectories, 2D matrices, evals & compare."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path
from typing import Any

import torch
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from tokenizers import Tokenizer

from fit.config.composer import load_config
from fit.modeling.kernels import KernelDispatch
from fit.modeling.transformer import DecoderOnlyLM
from fit.runtime.trainer import _find_latest_pack_and_tokenizer
from fit.telemetry import storage
from fit.telemetry.eval_suite import evaluate_jsonl_mc_benchmark

router = APIRouter(prefix="/api/runs", tags=["telemetry"])


class RunBenchmarkRequest(BaseModel):
    benchmark_name: str = "custom_mc"
    benchmark_path: str | None = None
    items: list[dict[str, Any]] | None = None
    checkpoint_id: str | None = None
    checkpoint_path: str | None = None
    async_job: bool = False


@router.get("/compare")
def compare_runs(
    request: Request,
    run_ids: str,
    keys: str = "train_loss,val_bpb/overall",
    max_points: int = 600,
    x_axis: storage.XAxisField = "step",
) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    ids = [r.strip() for r in run_ids.split(",") if r.strip()]
    key_list = [k.strip() for k in keys.split(",") if k.strip()]
    if not ids:
        raise HTTPException(status_code=400, detail="Provide comma-separated run_ids")

    out: list[dict[str, Any]] = []
    with closing(storage.TelemetryStorage(proj / "fit.db")) as store:
        for rid in ids:
            run_row = store.get_run(rid)
            if run_row is None:
                continue
            series = {
                k: [
                    p.to_dict()
                    for p in store.query_scalar_metrics(
                        rid, k, max_points=max_points, x_axis=x_axis
                    )
                ]
                for k in key_list
            }
            out.append(
                {
                    "run_id": rid,
                    "name": run_row["name"],
                    "mode": run_row["mode"],
                    "status": run_row["status"],
                    "model_preset": run_row["model_preset"],
                    "language_preset": run_row["language_preset"],
                    "config_yaml": run_row["config_yaml"],
                    "series": series,
                }
            )
    return {"runs": out}


@router.get("/{run_id}/metrics/keys")
def list_metric_keys(run_id: str, request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    with closing(storage.TelemetryStorage(proj / "fit.db")) as store:
        return {"run_id": run_id, "keys": store.list_scalar_keys(run_id)}


@router.get("/{run_id}/metrics")
def query_metrics(
    run_id: str,
    request: Request,
    key: str | None = None,
    keys: str | None = None,
    max_points: int = 1500,
    step_min: int | None = None,
    step_max: int | None = None,
    x_axis: storage.XAxisField = "step",
) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    requested_keys = []
    if key:
        requested_keys.append(key)
    if keys:
        requested_keys.extend(k.strip() for k in keys.split(",") if k.strip())
    if not requested_keys:
        raise HTTPException(status_code=400, detail="Provide `key` or `keys` query parameter")

    with closing(storage.TelemetryStorage(proj / "fit.db")) as store:
        series = {
            k: [
                pt.to_dict()
                for pt in store.query_scalar_metrics(
                    run_id,
                    k,
                    max_points=max_points,
                    step_min=step_min,
                    step_max=step_max,
                    x_axis=x_axis,
                )
            ]
            for k in requested_keys
        }
    if key and not keys:
        return {"run_id": run_id, "key": key, "x_axis": x_axis, "points": series[key]}
    return {"run_id": run_id, "x_axis": x_axis, "series": series}


@router.get("/{run_id}/layers")
def query_layers(
    run_id: str,
    request: Request,
    key: str = "update_weight_ratio",
    step_min: int | None = None,
    step_max: int | None = None,
) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    with closing(storage.TelemetryStorage(proj / "fit.db")) as store:
        rows = store.query_layer_metrics(run_id, key, step_min=step_min, step_max=step_max)
    return {"run_id": run_id, "key": key, "rows": rows}


@router.get("/{run_id}/matrices")
def query_matrices(
    run_id: str,
    request: Request,
    key: str = "attn_max_logit_lxH",
    step: int | None = None,
) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    with closing(storage.TelemetryStorage(proj / "fit.db")) as store:
        step_rows = store.conn.execute(
            "SELECT step FROM metrics_matrix WHERE run_id = ? AND key = ? ORDER BY step ASC",
            (run_id, key),
        ).fetchall()
        steps = [int(r[0]) for r in step_rows]
        if not steps:
            return {"run_id": run_id, "key": key, "steps": [], "step": None, "data": []}
        target_step = step if (step is not None and step in steps) else steps[-1]
        mat = store.get_matrix_metric(run_id, key, target_step)
        assert mat is not None
        return {
            "run_id": run_id,
            "key": key,
            "steps": steps,
            "step": target_step,
            "rows": int(mat.shape[0]),
            "cols": int(mat.shape[1]),
            "data": mat.tolist(),
        }


@router.get("/{run_id}/eval/samples")
def list_eval_samples(run_id: str, request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    with closing(storage.connect(proj / "fit.db")) as db:
        rows = db.execute(
            "SELECT * FROM eval_samples WHERE run_id = ? ORDER BY step ASC, prompt_id ASC",
            (run_id,),
        ).fetchall()
    items = []
    for r in rows:
        d = dict(r)
        d["token_logprobs"] = json.loads(d.pop("token_logprobs_json", "{}") or "{}")
        items.append(d)
    return {"run_id": run_id, "samples": items}


@router.get("/{run_id}/eval/benchmarks")
def list_eval_benchmarks(run_id: str, request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    with closing(storage.connect(proj / "fit.db")) as db:
        rows = db.execute(
            "SELECT * FROM eval_benchmarks WHERE run_id = ? ORDER BY step ASC, benchmark_name, lang",
            (run_id,),
        ).fetchall()
    items = []
    for r in rows:
        d = dict(r)
        d["details"] = json.loads(d.pop("details_json", "{}") or "{}")
        items.append(d)
    return {"run_id": run_id, "benchmarks": items}


@router.post("/{run_id}/eval/benchmark")
def run_eval_benchmark(run_id: str, req: RunBenchmarkRequest, request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    with closing(storage.connect(proj / "fit.db")) as db:
        if req.checkpoint_path:
            ckpt_dir = Path(req.checkpoint_path)
            if not ckpt_dir.is_absolute():
                ckpt_dir = (proj / ckpt_dir).resolve()
            step = 0
        else:
            if req.checkpoint_id:
                row = db.execute(
                    "SELECT path, step FROM checkpoints WHERE id = ?", (req.checkpoint_id,)
                ).fetchone()
            else:
                row = db.execute(
                    "SELECT path, step FROM checkpoints WHERE run_id = ? ORDER BY step DESC LIMIT 1",
                    (run_id,),
                ).fetchone()
            if row is None:
                raise HTTPException(
                    status_code=404, detail=f"No checkpoint found for run {run_id!r}"
                )
            ckpt_dir = Path(row["path"])
            if not ckpt_dir.is_absolute():
                ckpt_dir = (proj / ckpt_dir).resolve()
            step = int(row["step"])

    if req.benchmark_path:
        clean_bench = req.benchmark_path.strip()
        if (
            len(clean_bench) >= 2
            and clean_bench[0] == clean_bench[-1]
            and clean_bench[0] in ("'", '"')
        ):
            clean_bench = clean_bench[1:-1].strip()
        bench_path = Path(clean_bench).expanduser()
        if not bench_path.is_absolute():
            bench_path = (proj / bench_path).resolve()
        else:
            bench_path = bench_path.resolve()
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
        raise HTTPException(status_code=400, detail="Provide benchmark_path or inline items")

    if req.async_job:
        state = request.app.state.fit
        _find_latest_pack_and_tokenizer(proj)
        job = state.supervisor.launch_job(
            proj,
            "eval",
            {
                "run_id": run_id,
                "checkpoint_path": str(ckpt_dir),
                "benchmark_path": str(bench_path),
                "benchmark_name": req.benchmark_name,
                "step": step,
            },
        )
        return {"async": True, "job": job}

    cfg = load_config(ckpt_dir / "config.resolved.yaml")
    _, tok_path = _find_latest_pack_and_tokenizer(proj)
    tok = Tokenizer.from_file(str(tok_path))
    device = torch.device(cfg.experiment.device)
    dispatch = KernelDispatch.from_config(cfg, device)
    model = DecoderOnlyLM(cfg, kernel_dispatch=dispatch)
    model.load_state_dict(torch.load(ckpt_dir / "model.pt", map_location=device, weights_only=True))
    dispatch.apply_to_model(model)

    with closing(storage.TelemetryStorage(proj / "fit.db")) as store:
        return evaluate_jsonl_mc_benchmark(
            model,
            tok,
            bench_path,
            benchmark_name=req.benchmark_name,
            step=step,
            device=device,
            storage=store,
            run_id=run_id,
        )
