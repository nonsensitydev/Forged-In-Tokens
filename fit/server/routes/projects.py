"""Project inventory, creation, selection, artifact lineage verification, and hardware probe."""

from __future__ import annotations

import gc
import json
import shutil
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import yaml
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from fit.cli import _compose
from fit.core import hardware, lineage
from fit.telemetry import storage

router = APIRouter(prefix="/api", tags=["projects"])


class CreateProjectRequest(BaseModel):
    name: str
    path: str | None = None
    parent_dir: str | None = None
    model_preset: str = "340m_deep_thin"
    language_preset: str = "th_en"
    overrides: dict[str, Any] | None = None


class SelectProjectRequest(BaseModel):
    path: str


class DeleteProjectRequest(BaseModel):
    path: str


def _strip_outer_quotes(raw: str | None) -> str:
    text = (raw or "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        text = text[1:-1].strip()
    return text


def _registry_path(projects_root: Path) -> Path:
    return projects_root.resolve() / ".fit_projects.json"


def _load_external_projects(projects_root: Path) -> list[Path]:
    reg_file = _registry_path(projects_root)
    if not reg_file.is_file():
        return []
    try:
        raw = json.loads(reg_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(raw, list):
        return []
    out: list[Path] = []
    seen: set[Path] = set()
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            continue
        try:
            resolved = Path(item).expanduser().resolve()
        except OSError:
            continue
        if resolved not in seen:
            seen.add(resolved)
            out.append(resolved)
    return out


def _write_external_projects(projects_root: Path, paths: list[Path]) -> None:
    reg_file = _registry_path(projects_root)
    unique = sorted({p.resolve() for p in paths}, key=lambda p: str(p).lower())
    if not unique:
        reg_file.unlink(missing_ok=True)
        return
    reg_file.parent.mkdir(parents=True, exist_ok=True)
    reg_file.write_text(
        json.dumps([str(p) for p in unique], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _remember_external_project(projects_root: Path, target: Path) -> None:
    root = projects_root.resolve()
    resolved = target.resolve()
    if resolved == root or resolved.parent == root:
        return
    existing = _load_external_projects(root)
    if resolved not in existing:
        existing.append(resolved)
        _write_external_projects(root, existing)


def _forget_external_project(projects_root: Path, target: Path) -> None:
    root = projects_root.resolve()
    resolved = target.resolve()
    existing = _load_external_projects(root)
    if resolved in existing:
        _write_external_projects(root, [p for p in existing if p != resolved])


def _project_summary(project_dir: Path, active_project: Path | None) -> dict[str, Any]:
    cfg_raw = yaml.safe_load((project_dir / "fit.yaml").read_text(encoding="utf-8"))
    presets = cfg_raw.get("presets", {}) if isinstance(cfg_raw, dict) else {}
    proj_meta = cfg_raw.get("project", {}) if isinstance(cfg_raw, dict) else {}
    runs_count = 0
    artifacts_count = 0
    db_path = project_dir / "fit.db"
    if db_path.is_file():
        with closing(storage.connect(db_path)) as db:
            runs_count = int(db.execute("SELECT COUNT(*) FROM runs").fetchone()[0])
            artifacts_count = int(db.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0])
    resolved = project_dir.resolve()
    disk_free_bytes: int | None = None
    disk_total_bytes: int | None = None
    try:
        usage = shutil.disk_usage(resolved)
        disk_free_bytes = int(usage.free)
        disk_total_bytes = int(usage.total)
    except OSError:
        pass
    return {
        "name": str(proj_meta.get("name", project_dir.name)),
        "path": str(resolved),
        "presets": presets,
        "runs_count": runs_count,
        "artifacts_count": artifacts_count,
        "disk_free_bytes": disk_free_bytes,
        "disk_total_bytes": disk_total_bytes,
        "active": active_project is not None and resolved == active_project.resolve(),
    }


@router.get("/projects")
def list_projects(request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    candidates: dict[Path, Path] = {}
    if state.projects_root.is_dir():
        for child in sorted(state.projects_root.iterdir()):
            if child.is_dir() and (child / "fit.yaml").is_file():
                candidates[child.resolve()] = child.resolve()
    for ext_path in _load_external_projects(state.projects_root):
        if ext_path.is_dir() and (ext_path / "fit.yaml").is_file():
            candidates[ext_path.resolve()] = ext_path.resolve()
    if state.active_project is not None and (state.active_project / "fit.yaml").is_file():
        candidates[state.active_project.resolve()] = state.active_project.resolve()

    projects = [
        _project_summary(p, state.active_project)
        for p in sorted(candidates.values(), key=lambda x: x.name.lower())
    ]
    return {
        "active_project": str(state.active_project) if state.active_project else None,
        "projects_root": str(state.projects_root),
        "projects": projects,
    }


@router.post("/projects")
def create_project(req: CreateProjectRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    slug = req.name.strip()
    if not slug:
        raise HTTPException(status_code=400, detail="Project name must be non-empty")

    clean_path = _strip_outer_quotes(req.path)
    clean_parent = _strip_outer_quotes(req.parent_dir)
    if clean_path:
        target = Path(clean_path).expanduser().resolve()
    elif clean_parent:
        target = (Path(clean_parent).expanduser().resolve() / slug).resolve()
    else:
        target = (state.projects_root / slug).resolve()

    if (target / "fit.yaml").exists() or (target / "fit.db").exists():
        raise HTTPException(status_code=409, detail=f"Project already exists at {target}")

    raw_overrides = dict(req.overrides or {})
    raw_overrides.setdefault("project", {})
    raw_overrides["project"]["name"] = slug
    raw_overrides["project"]["workspace_dir"] = "."
    resolved = _compose(req.model_preset, req.language_preset, raw_overrides)

    target.mkdir(parents=True, exist_ok=True)
    with (target / "fit.yaml").open("x", encoding="utf-8", newline="\n") as fh:
        yaml.safe_dump(resolved, fh, allow_unicode=True, sort_keys=False, width=120)
    with closing(storage.connect(target / "fit.db")) as db:
        lineage.register_project(db, target, resolved)

    state.active_project = target
    _remember_external_project(state.projects_root, target)
    return {
        "project_dir": str(target),
        "name": slug,
        "presets": resolved["presets"],
        "config": resolved,
    }


@router.post("/projects/select")
def select_project(req: SelectProjectRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    clean_path = _strip_outer_quotes(req.path)
    target = Path(clean_path).expanduser().resolve()
    if not (target / "fit.yaml").is_file():
        raise HTTPException(status_code=404, detail=f"No fit.yaml found at {target}")
    state.active_project = target
    _remember_external_project(state.projects_root, target)
    return _project_summary(target, state.active_project)


def _delete_project_impl(path: str, request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    clean_path = _strip_outer_quotes(path)
    target = Path(clean_path).expanduser().resolve()
    root = state.projects_root.resolve()
    in_root = target != root and target.is_relative_to(root)
    in_external = (
        target in _load_external_projects(root)
        and target != target.parent
        and (target / "fit.yaml").is_file()
    )
    if not (in_root or in_external):
        raise HTTPException(
            status_code=403,
            detail=f"Refusing to delete path outside projects_root ({root}): {target}",
        )
    if not target.is_dir() or not (target / "fit.yaml").is_file():
        raise HTTPException(status_code=404, detail=f"No FIT project found at {target}")

    state.supervisor.terminate_all_jobs(target)
    state.queue.terminate_project_jobs(target)
    gc.collect()

    last_err: OSError | None = None
    for attempt in range(5):
        try:
            shutil.rmtree(target)
            last_err = None
            break
        except PermissionError as exc:
            last_err = exc
            time.sleep(0.15 * (attempt + 1))
    if last_err is not None:
        raise HTTPException(
            status_code=423,
            detail=f"Could not delete project {target} (file still in use): {last_err}",
        ) from last_err

    _forget_external_project(root, target)
    if state.active_project is not None and state.active_project.resolve() == target:
        state.active_project = None

    return {
        "deleted": str(target),
        "name": target.name,
        "active_project": str(state.active_project) if state.active_project else None,
    }


@router.delete("/projects")
def delete_project_query(path: str, request: Request) -> dict[str, Any]:
    return _delete_project_impl(path, request)


@router.post("/projects/delete")
def delete_project_post(req: DeleteProjectRequest, request: Request) -> dict[str, Any]:
    return _delete_project_impl(req.path, request)


@router.get("/projects/artifacts")
def list_project_artifacts(request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    db_path = proj / "fit.db"
    if not db_path.is_file():
        return {"artifacts": []}
    with closing(storage.connect(db_path)) as db:
        rows = db.execute(
            "SELECT id, kind, name, path, sha256, parent_ids_json, stats_json, created_at "
            "FROM artifacts ORDER BY rowid ASC"
        ).fetchall()
    items = []
    for row in rows:
        item = dict(row)
        item["parent_ids"] = json.loads(item.pop("parent_ids_json", "[]"))
        item["stats"] = json.loads(item.pop("stats_json", "{}"))
        items.append(item)
    return {"project_dir": str(proj), "artifacts": items}


@router.post("/projects/verify")
def verify_project_artifacts(request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    db_path = proj / "fit.db"
    if not db_path.is_file():
        raise HTTPException(status_code=404, detail="Project database fit.db not found")

    results: list[dict[str, Any]] = []
    all_ok = True
    with closing(storage.connect(db_path)) as db:
        rows = db.execute(
            "SELECT id, kind, name, path, sha256 FROM artifacts ORDER BY rowid ASC"
        ).fetchall()
        for row in rows:
            raw_p = Path(row["path"])
            file = raw_p if raw_p.is_absolute() else (proj / raw_p)
            ok = True
            err = None
            try:
                if row["kind"] == "validation":
                    if lineage.sha256(file) != row["sha256"]:
                        raise ValueError(f"Validation shard digest mismatch: {file}")
                else:
                    lineage.verify(file.resolve(), row["sha256"])
            except (ValueError, FileNotFoundError, OSError, sqlite3.Error) as exc:
                ok = False
                err = str(exc)
                all_ok = False
            results.append(
                {
                    "id": row["id"],
                    "kind": row["kind"],
                    "name": row["name"],
                    "path": row["path"],
                    "sha256": row["sha256"],
                    "verified": ok,
                    "error": err,
                }
            )
    return {"all_verified": all_ok, "count": len(results), "results": results}


@router.get("/projects/overview")
def get_active_project_overview(request: Request) -> dict[str, Any]:
    """Return active project architecture, preset drift, honest live/idle state, and split progress."""
    from fit.config.composer import detect_preset_drift, load_config
    from fit.modeling.calculator import analyze_config
    from fit.orchestration.spec import TERMINAL

    state = request.app.state.fit
    proj = state.require_project()
    cfg = load_config(proj / "fit.yaml")
    target_device = cfg.experiment.device
    live_hw = hardware.probe(target_device, live=True)
    env = hardware.environment(target_device)
    gpu_vram_gb = (
        float(live_hw["total_bytes"]) / (1024**3)
        if live_hw.get("total_bytes")
        else 16.0
    )
    calc = analyze_config(cfg, gpu_vram_gb=gpu_vram_gb)
    preset_drift = detect_preset_drift(cfg, actual_params=int(calc["parameters"]["total"]))

    db_path = proj / "fit.db"
    artifacts: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    loss_series: list[dict[str, Any]] = []
    bpb_series: list[dict[str, Any]] = []
    latest_step = 0
    tokens_seen = 0
    latest_loss: float | None = None
    latest_bpb: float | None = None
    last_run_tok_per_s: float | None = None

    if db_path.is_file():
        with closing(storage.TelemetryStorage(db_path)) as store:
            rows = store.conn.execute(
                "SELECT id, kind, name, path, sha256, stats_json, created_at "
                "FROM artifacts ORDER BY rowid ASC"
            ).fetchall()
            artifacts = [
                {**dict(r), "stats": json.loads(r["stats_json"] or "{}")}
                for r in rows
            ]
            run_rows = store.conn.execute(
                "SELECT id, name, mode, status, device, started_at, updated_at, finished_at "
                "FROM runs ORDER BY rowid DESC"
            ).fetchall()
            runs = [dict(r) for r in run_rows]
            if runs:
                rid = runs[0]["id"]
                for pt in store.query_scalar_metrics(rid, "train_loss", max_points=120):
                    loss_series.append(
                        {"step": pt.step, "tokens_seen": pt.tokens_seen, "value": pt.value}
                    )
                    latest_step = max(latest_step, pt.step)
                    tokens_seen = max(tokens_seen, pt.tokens_seen)
                    latest_loss = pt.value
                for pt in store.query_scalar_metrics(rid, "val_bpb/overall", max_points=120):
                    bpb_series.append(
                        {"step": pt.step, "tokens_seen": pt.tokens_seen, "value": pt.value}
                    )
                    latest_bpb = pt.value
                tps_pts = store.query_scalar_metrics(rid, "tok_per_s", max_points=10)
                if tps_pts:
                    last_run_tok_per_s = float(tps_pts[-1].value)

    probe_path = proj / "probes" / "preflight_probe.json"
    probe_tok_per_s: float | None = None
    has_probe = False
    if probe_path.is_file():
        try:
            probe_data = json.loads(probe_path.read_text(encoding="utf-8"))
            has_probe = True
            rec = probe_data.get("recommended") or {}
            if rec.get("tok_per_s"):
                probe_tok_per_s = float(rec["tok_per_s"])
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    # Single source of truth: live training requires an actually active job in supervisor OR queue.
    sup_jobs = state.supervisor.list_jobs(proj)
    q_jobs = state.queue.store.list_jobs(proj)
    q_by_kind: dict[str, list[dict[str, Any]]] = {}
    for qj in q_jobs:
        q_by_kind.setdefault(qj["kind"], []).append(qj)

    train_sup_active = [
        j
        for j in sup_jobs
        if bool(j.get("alive"))
        and j.get("status") in ("starting", "running", "thermal_paused")
        and j.get("kind") in ("train", "posttrain_sft", "posttrain_dpo")
    ]
    train_q_active = [
        qj
        for qj in q_jobs
        if qj["state"] not in TERMINAL
        and qj["state"] != "QUEUED"
        and qj["kind"] in ("pretrain", "sft")
    ]
    is_training_live = bool(train_sup_active or train_q_active)

    # Determine honest run state without ever showing LIVE/RUNNING when nothing is executing.
    latest_run = runs[0] if runs else None
    if is_training_live:
        run_state = "running"
    elif latest_run is not None:
        raw_st = str(latest_run.get("status") or "").lower()
        if raw_st in ("completed", "done"):
            run_state = "completed"
        elif raw_st in ("failed", "error"):
            run_state = "failed"
        elif raw_st in ("paused", "thermal_paused", "cancelled", "preempted"):
            run_state = "paused"
        else:
            run_state = "idle"
    elif q_jobs:
        latest_q = q_jobs[0]["state"]
        if latest_q == "FAILED":
            run_state = "failed"
        elif latest_q in ("CANCELLED", "PREEMPTED"):
            run_state = "paused"
        elif latest_q == "COMPLETED":
            run_state = "completed"
        else:
            run_state = "idle"
    else:
        run_state = "idle"

    live_tok_per_s: float | None = None
    if is_training_live:
        for qj in train_q_active:
            tel = json.loads(qj["telemetry"]) if qj.get("telemetry") else {}
            if tel.get("tok_per_sec"):
                live_tok_per_s = float(tel["tok_per_sec"])
                break
        if live_tok_per_s is None and last_run_tok_per_s:
            live_tok_per_s = last_run_tok_per_s

    target_tokens = int(cfg.optimizer.schedule.total_tokens)
    roofline = live_hw.get("roofline") or {}
    exact_flops = float(calc["flops"].get("exact_flops_per_tok") or 1.0)
    if is_training_live and live_tok_per_s and live_tok_per_s > 0:
        est_tok_per_s: float | None = live_tok_per_s
        throughput_source = "live"
    elif last_run_tok_per_s and last_run_tok_per_s > 0:
        est_tok_per_s = last_run_tok_per_s
        throughput_source = "last_run"
    elif probe_tok_per_s and probe_tok_per_s > 0:
        est_tok_per_s = probe_tok_per_s
        throughput_source = "probe"
    elif roofline.get("fp32_tflops"):
        est_tok_per_s = max(1.0, float(roofline["fp32_tflops"]) * 1e12 * 0.25 / exact_flops)
        throughput_source = "estimated"
    else:
        est_tok_per_s = max(100.0, 2000.0 * (100_000_000.0 / max(1.0, float(calc["parameters"]["total"]))))
        throughput_source = "estimated"

    def _live_eta(kinds: tuple[str, ...]) -> tuple[float | None, float | None, bool]:
        for k in kinds:
            for qj in q_by_kind.get(k, []):
                if qj["state"] not in TERMINAL and qj["state"] != "QUEUED":
                    tel = json.loads(qj["telemetry"]) if qj.get("telemetry") else {}
                    return (
                        float(tel["eta_sec"]) if tel.get("eta_sec") is not None else None,
                        float(tel["progress_pct"]) if tel.get("progress_pct") is not None else 15.0,
                        True,
                    )
        return None, None, False

    has_sources = len(cfg.data.sources) > 0
    has_clean = any(a["kind"] == "clean" for a in artifacts)
    has_tok = any(a["kind"] == "tokenizer" for a in artifacts)
    has_pack = any(a["kind"] == "pack" for a in artifacts)
    has_export = any(a["kind"] in ("export", "export_hf", "export_gguf") for a in artifacts)
    exports_dir = proj / "exports"
    if not has_export and exports_dir.is_dir() and any(exports_dir.iterdir()):
        has_export = True
    has_eval_sft = any(r.get("mode") in ("sft", "dpo") for r in runs) or any(
        a["kind"] in ("eval", "benchmark", "sft_checkpoint") for a in artifacts
    )

    pretrain_pct = min(100.0, (tokens_seen / target_tokens) * 100.0) if target_tokens > 0 else 0.0
    rem_tokens = max(0, target_tokens - tokens_seen)
    pretrain_eta_calc = (rem_tokens / est_tok_per_s) if est_tok_per_s and est_tok_per_s > 0 else None
    live_eta_seconds: float | None = None
    if is_training_live:
        live_eta_val, _, _ = _live_eta(("pretrain", "sft"))
        live_eta_seconds = round(live_eta_val, 1) if live_eta_val is not None else (
            round(pretrain_eta_calc, 1) if pretrain_eta_calc is not None else None
        )

    stages: list[dict[str, Any]] = []

    def _add_stage(
        step_number: int,
        sid: str,
        label: str,
        ws: str,
        done: bool,
        kinds: tuple[str, ...],
        default_eta: float,
        default_pct: float,
        detail: str,
    ) -> None:
        live_eta, live_pct, active = _live_eta(kinds)
        if done and not active:
            stages.append(
                {
                    "step_number": step_number,
                    "id": sid,
                    "label": label,
                    "workspace": ws,
                    "status": "completed",
                    "progress_pct": 100.0,
                    "eta_seconds": 0.0,
                    "eta_source": "done",
                    "detail": detail,
                }
            )
        elif active:
            stages.append(
                {
                    "step_number": step_number,
                    "id": sid,
                    "label": label,
                    "workspace": ws,
                    "status": "in_progress",
                    "progress_pct": round(live_pct if live_pct is not None else default_pct, 1),
                    "eta_seconds": round(live_eta, 1) if live_eta is not None else round(default_eta, 1),
                    "eta_source": "live" if live_eta is not None else throughput_source,
                    "detail": detail,
                }
            )
        else:
            stages.append(
                {
                    "step_number": step_number,
                    "id": sid,
                    "label": label,
                    "workspace": ws,
                    "status": "ready" if default_pct > 0 else "pending",
                    "progress_pct": round(default_pct, 1),
                    "eta_seconds": round(default_eta, 1),
                    "eta_source": throughput_source if sid == "pretrain" else "estimated",
                    "detail": detail,
                }
            )

    _add_stage(
        1,
        "config",
        "Project & Config",
        "config",
        True,
        (),
        0.0,
        100.0,
        f"{preset_drift['display_label']} ({calc['parameters']['total'] / 1e6:.1f}M params)",
    )
    _add_stage(
        2,
        "sources",
        "Data Sources",
        "data",
        has_sources,
        (),
        0.0 if has_sources else 120.0,
        100.0 if has_sources else 0.0,
        f"{len(cfg.data.sources)} dataset source(s) linked" if has_sources else "Link Parquet folders",
    )
    _add_stage(
        3,
        "clean",
        "Clean & Dedupe",
        "data",
        has_clean or has_pack,
        ("prep",),
        180.0,
        0.0,
        "Cleaned corpus ready" if (has_clean or has_pack) else "Run cleaning & deduplication",
    )
    _add_stage(
        4,
        "tokenizer",
        "Tokenizer",
        "tokenizer",
        has_tok,
        ("tokenize",),
        120.0,
        0.0,
        f"Vocab {cfg.data.tokenizer.vocab_size:,}" if has_tok else "Train tokenizer",
    )
    _add_stage(
        5,
        "pack",
        "Shard Packing",
        "tokenizer",
        has_pack,
        ("pack",),
        240.0,
        0.0,
        f"seq_len {cfg.data.packing.seq_len}" if has_pack else "Pack binary shards",
    )
    _add_stage(
        6,
        "probe",
        "Pre-Flight Probe",
        "probe",
        has_probe,
        (),
        60.0,
        0.0,
        f"Measured {round(probe_tok_per_s):,} tok/s" if probe_tok_per_s else "Optional VRAM/speed check",
    )
    _add_stage(
        7,
        "pretrain",
        "Base Pretrain",
        "mission",
        pretrain_pct >= 99.5,
        ("pretrain",),
        pretrain_eta_calc or 0.0,
        pretrain_pct,
        f"{tokens_seen:,} / {target_tokens:,} tokens",
    )
    _add_stage(
        8,
        "eval_sft",
        "Eval & SFT",
        "eval",
        has_eval_sft,
        ("eval", "sft"),
        600.0,
        0.0,
        "Evaluated / adapted" if has_eval_sft else "Run benchmarks or SFT",
    )
    _add_stage(
        9,
        "export",
        "Export",
        "export",
        has_export,
        ("export",),
        90.0,
        0.0,
        "Exported artifact ready" if has_export else "Export HF / GGUF / card",
    )

    completed_steps = sum(1 for s in stages if s["status"] == "completed")
    total_steps = len(stages)
    total_rem_eta = sum(float(s["eta_seconds"] or 0.0) for s in stages if s["status"] != "completed")

    q_counts: dict[str, int] = {"queued": 0, "active": 0, "completed": 0, "failed": 0, "preempted": 0}
    for qj in q_jobs:
        st = qj["state"]
        if st == "QUEUED":
            q_counts["queued"] += 1
        elif st == "COMPLETED":
            q_counts["completed"] += 1
        elif st == "PREEMPTED":
            q_counts["preempted"] += 1
        elif st in ("FAILED", "CANCELLED"):
            q_counts["failed"] += 1
        else:
            q_counts["active"] += 1

    active_any_jobs = sum(1 for j in sup_jobs if bool(j.get("alive")) and j.get("status") in ("starting", "running", "thermal_paused")) + q_counts["active"]

    return {
        "project": _project_summary(proj, state.active_project),
        "preset_drift": preset_drift,
        "architecture": {
            "d_model": cfg.model.d_model,
            "n_layers": cfg.model.n_layers,
            "n_heads": cfg.model.n_heads,
            "n_kv_heads": cfg.model.n_kv_heads,
            "head_dim": cfg.model.head_dim,
            "mlp_hidden_dim": cfg.model.mlp_hidden_dim,
            "vocab_size": cfg.data.tokenizer.vocab_size,
            "seq_len": cfg.data.packing.seq_len,
            "loop_count": getattr(cfg.model, "loop_count", 1),
            "mtp_num_predict": getattr(cfg.model, "mtp_num_predict", 1),
            "device": target_device,
            "compute_dtype": cfg.precision_and_kernels.compute_dtype,
        },
        "calculator": calc,
        "stages": stages,
        "pipeline_progress": {
            "completed_steps": completed_steps,
            "total_steps": total_steps,
            "stages": stages,
        },
        "model_completion_pct": round((completed_steps / total_steps) * 100.0, 1) if total_steps else 0.0,
        "total_remaining_eta_seconds": round(total_rem_eta, 1),
        "training_run_progress": {
            "state": run_state,
            "is_live": is_training_live,
            "active_jobs_count": active_any_jobs,
            "run_id": latest_run["id"] if latest_run else None,
            "run_name": latest_run["name"] if latest_run else None,
            "step": latest_step,
            "tokens_seen": tokens_seen,
            "target_tokens": target_tokens,
            "progress_pct": round(pretrain_pct, 2),
            "live_tok_per_s": round(live_tok_per_s, 1) if (is_training_live and live_tok_per_s) else None,
            "last_run_tok_per_s": round(last_run_tok_per_s, 1) if last_run_tok_per_s else None,
            "probe_tok_per_s": round(probe_tok_per_s, 1) if probe_tok_per_s else None,
            "live_eta_seconds": live_eta_seconds,
            "estimated_eta_seconds": round(pretrain_eta_calc, 1) if pretrain_eta_calc is not None else None,
            "throughput_source": throughput_source,
            "latest_loss": latest_loss,
            "latest_val_bpb": latest_bpb,
            "loss_series": loss_series,
            "bpb_series": bpb_series,
            "runs_count": len(runs),
        },
        "training_progress": {
            "tokens_seen": tokens_seen,
            "target_tokens": target_tokens,
            "progress_pct": round(pretrain_pct, 2),
            "latest_step": latest_step,
            "latest_loss": latest_loss,
            "latest_val_bpb": latest_bpb,
            "tok_per_s": round(est_tok_per_s, 1) if est_tok_per_s else None,
            "eta_source": throughput_source,
            "loss_series": loss_series,
            "bpb_series": bpb_series,
            "runs_count": len(runs),
            "active_run": latest_run,
        },
        "queue_summary": q_counts,
        "hardware": live_hw,
        "environment": env,
    }


@router.get("/hardware")
def get_hardware(request: Request, device: str | None = None) -> dict[str, Any]:
    state = request.app.state.fit
    target_device = device or state.active_device()
    env = hardware.environment(target_device)
    live = hardware.probe(target_device, live=True)
    return {
        "device": target_device,
        "hardware": live,
        "environment": env,
    }


@router.get("/hardware/live")
def get_hardware_live(request: Request, device: str | None = None) -> dict[str, Any]:
    """Lightweight live GPU/CPU telemetry probe for high-frequency inference & eval polling."""
    state = request.app.state.fit
    target_device = device or state.active_device()
    live = hardware.probe(target_device, live=True)
    total_b = live.get("total_bytes")
    used_b = live.get("used_bytes")
    return {
        "device": target_device,
        "ts": time.time(),
        "hardware": live,
        "vram_used_gb": round(float(used_b) / (1024**3), 2) if used_b is not None else None,
        "vram_total_gb": round(float(total_b) / (1024**3), 2) if total_b is not None else None,
    }
