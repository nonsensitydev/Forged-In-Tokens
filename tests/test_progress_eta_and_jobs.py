"""Unit and integration tests for FIT progress, activity reporting, ETA, and async job cancellation."""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from fastapi.testclient import TestClient

from fit.core.progress import ProgressTracker, sha256_file_with_progress
from fit.server.app import create_app


def _make_english_doc(rng: random.Random, idx: int) -> str:
    vocab = [
        "geology",
        "coastal",
        "currents",
        "ecology",
        "archaeology",
        "astronomy",
        "botany",
        "sampling",
        "maps",
        "minerals",
        "biodiversity",
        "migration",
        "sediment",
        "weather",
        "temperature",
        "farming",
        "villages",
        "history",
        "education",
        "language",
        "rivers",
        "forests",
        "libraries",
        "instruments",
        "circuits",
        "kernels",
        "tensors",
        "optimizers",
        "gradients",
        "checkpoints",
        "sequences",
        "shards",
        "algorithms",
        "telemetry",
        "compilers",
        "matrices",
        "spectra",
        "catalysts",
        "turbines",
        "orbits",
        "isotopes",
        "harbors",
    ]
    picked = rng.sample(vocab, 28)
    return (
        f"Study {idx + 1}: Researchers analyzed {picked[0]}, {picked[1]}, and {picked[2]} "
        f"under varied field conditions across {picked[3]} and {picked[4]}. "
        f"Additional trials compared {picked[5]}, {picked[6]}, {picked[7]}, and {picked[8]} "
        f"against baseline observations from {picked[9]} and {picked[10]}. "
        f"Later measurements tracked {picked[11]}, {picked[12]}, {picked[13]}, {picked[14]}, "
        f"{picked[15]}, and {picked[16]} alongside {picked[17]} and {picked[18]}. "
        f"Verification confirmed {picked[19]}, {picked[20]}, {picked[21]}, {picked[22]}, "
        f"{picked[23]}, {picked[24]}, {picked[25]}, {picked[26]}, and {picked[27]} cleanly."
    )


def _make_thai_doc(rng: random.Random, idx: int) -> str:
    topics = [
        "ระบบนิเวศลุ่มน้ำ",
        "การประมวลผลภาษาไทย",
        "คลังข้อมูลดิจิทัล",
        "เทคโนโลยีชีวภาพ",
        "การพยากรณ์อากาศ",
        "สถาปัตยกรรมคอมพิวเตอร์",
        "พลังงานหมุนเวียน",
        "วรรณกรรมร่วมสมัย",
        "เศรษฐศาสตร์มหภาค",
        "ดาราศาสตร์เชิงสังเกต",
        "การเกษตรแม่นยำสูง",
        "หุ่นยนต์อุตสาหกรรม",
    ]
    tails = [
        "เพื่อยกระดับความแม่นยำในการวิเคราะห์ข้อมูลภาคสนามอย่างต่อเนื่อง",
        "โดยอาศัยการตรวจสอบคุณภาพข้อความและการจัดกลุ่มเอกสารอัตโนมัติ",
        "สำหรับห้องปฏิบัติการวิจัยและระบบประมวลผลขนาดใหญ่ในภูมิภาค",
        "พร้อมทั้งบันทึกสถิติการทดลองทุกขั้นตอนอย่างเป็นระบบและโปร่งใส",
        "ภายใต้มาตรฐานการคัดกรองและปรับเทียบอักขระยูนิโค้ดระดับสากล",
        "เพื่อให้แบบจำลองสามารถเรียนรู้บริบทที่หลากหลายได้อย่างสมดุล",
    ]
    picked = rng.sample(topics, 4)
    tail_a, tail_b = rng.sample(tails, 2)
    return (
        f"บทความวิจัยที่ {idx + 1}: คณะผู้วิจัยได้สำรวจหัวข้อ{picked[0]}เชื่อมโยงกับ{picked[1]} "
        f"{tail_a} จากนั้นจึงเปรียบเทียบผลกับกรณีศึกษาด้าน{picked[2]}และ{picked[3]} {tail_b}"
    )


def _make_mixed_doc(rng: random.Random, idx: int) -> str:
    th_parts = [
        "การทดสอบโมเดลสองภาษา",
        "การตัดคำและปรับรูปอักขระ",
        "การจัดเก็บข้อมูลแบบพาร์เกต์",
        "การประเมินความหนาแน่นโทเคน",
        "ระบบตรวจสอบความผิดพลาดอัตโนมัติ",
        "เครือข่ายประสาทเทียม",
    ]
    en_parts = [
        "parquet",
        "throughput",
        "attention",
        "tokenizer",
        "validation",
        "perplexity",
        "gradient",
        "scheduler",
        "shard",
        "normalization",
        "determinism",
        "metadata",
        "memory",
        "kernel",
        "embedding",
        "transformer",
        "checkpoint",
        "baseline",
    ]
    th_p = rng.sample(th_parts, 3)
    en_p = rng.sample(en_parts, 10)
    return (
        f"บันทึกทดลอง {idx + 1}: ทีมวิศวกรกำลังตรวจวัด{th_p[0]}ร่วมกับ{th_p[1]}และ{th_p[2]} "
        f"Benchmark run {idx + 1} evaluated {en_p[0]}, {en_p[1]}, {en_p[2]}, {en_p[3]}, "
        f"and {en_p[4]} across {en_p[5]}, {en_p[6]}, {en_p[7]}, {en_p[8]}, and {en_p[9]}."
    )


def _write_multipart_parquet_dataset(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2026)
    for part_idx in range(3):
        rows: list[dict[str, str]] = []
        for i in range(6):
            doc_num = part_idx * 6 + i
            rows.append({"text": _make_english_doc(rng, doc_num), "doc_id": f"en-{doc_num}"})
            rows.append({"text": _make_thai_doc(rng, doc_num), "doc_id": f"th-{doc_num}"})
            rows.append({"text": _make_mixed_doc(rng, doc_num), "doc_id": f"mix-{doc_num}"})
        pl.DataFrame(rows).write_parquet(root / f"part-{part_idx:03d}.parquet")
    return root


def _read_events(events_path: Path) -> list[dict[str, Any]]:
    if not events_path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in events_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(json.loads(line))
    return out


def _get_job(client: TestClient, job_id: str) -> dict[str, Any] | None:
    resp = client.get("/api/jobs")
    if resp.status_code != 200:
        return None
    for job in resp.json().get("jobs", []):
        if job.get("job_id") == job_id:
            return job
    return None


def _wait_job(client: TestClient, job_id: str, *, timeout_s: float = 120.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        job = _get_job(client, job_id)
        if job is not None:
            last = job
            if job.get("status") in {"completed", "failed", "paused", "cancelled", "crashed"}:
                return job
        time.sleep(0.25)
    raise TimeoutError(f"Job {job_id} did not settle within {timeout_s}s; last={last}")


def test_progress_tracker_eta_weights_indeterminate_and_sanitization(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    clock = [1000.0]
    monkeypatch.setattr("fit.core.progress.time.monotonic", lambda: clock[0])

    tracker = ProgressTracker(
        step_total=2,
        stage_weights={"s1": (0.0, 40.0), "s2": (40.0, 100.0)},
        eta_scope="phase",
    )
    p0 = tracker.start_phase(
        "s1",
        "Stage 1",
        step_index=1,
        total=100,
        unit="docs",
        message="Starting stage 1",
    )
    assert p0["phase"] == "s1"
    assert p0["phase_label"] == "Stage 1"
    assert p0["eta_s"] is None
    assert p0["indeterminate"] is False
    assert p0["overall_pct"] == pytest.approx(0.0)

    # Warmup guard: < 0.35s elapsed and < 2% complete -> eta_s stays None
    clock[0] = 1000.10
    p1 = tracker.update(1, 100, message="Warming up")
    assert p1["eta_s"] is None

    # After 0.50s and 25% done -> 50 docs/sec -> ETA ~1.5s for remaining 75 docs
    clock[0] = 1000.50
    p2 = tracker.update(25, 100, message="Quarter done")
    assert p2["eta_s"] is not None
    assert p2["eta_s"] == pytest.approx(1.5, rel=0.25)
    assert p2["phase_pct"] == pytest.approx(25.0)
    assert p2["overall_pct"] == pytest.approx(10.0)

    # Another interval at steady 50 docs/sec -> EMA remains smooth, ETA ~1.0s
    clock[0] = 1001.00
    p3 = tracker.update(50, 100, message="Half done")
    assert p3["eta_s"] is not None
    assert p3["eta_s"] == pytest.approx(1.0, rel=0.25)
    assert p3["phase_pct"] == pytest.approx(50.0)
    assert p3["overall_pct"] == pytest.approx(20.0)

    # Phase completion -> eta_s == 0.0, overall_pct == 40.0
    clock[0] = 1002.00
    p4 = tracker.update(100, 100, message="Stage 1 complete")
    assert p4["eta_s"] == 0.0
    assert p4["overall_pct"] == pytest.approx(40.0)

    # Indeterminate phase -> eta_s and phase_pct stay None
    p5 = tracker.start_phase(
        "s2",
        "Stage 2",
        step_index=2,
        total=None,
        indeterminate=True,
        message="Running external step",
    )
    assert p5["indeterminate"] is True
    assert p5["eta_s"] is None
    assert p5["phase_pct"] is None

    clock[0] = 1003.00
    p6 = tracker.update(10, None, indeterminate=True, message="Still running")
    assert p6["indeterminate"] is True
    assert p6["eta_s"] is None
    assert p6["phase_pct"] is None

    # Switch back to determinate with non-finite values in details -> sanitized cleanly
    clock[0] = 1003.50
    p7 = tracker.update(
        50,
        100,
        indeterminate=False,
        details={
            "nan_val": float("nan"),
            "inf_val": float("inf"),
            "nested": [float("-inf"), 3.25],
        },
    )
    assert p7["indeterminate"] is False
    assert p7["overall_pct"] == pytest.approx(70.0)
    assert p7["details"]["nan_val"] is None
    assert p7["details"]["inf_val"] is None
    assert p7["details"]["nested"] == [None, 3.25]
    json.dumps(p7, allow_nan=False)

    # Complete -> 100%, eta 0.0
    p_end = tracker.complete("Finished all work")
    assert p_end["overall_pct"] == 100.0
    assert p_end["phase_pct"] == 100.0
    assert p_end["eta_s"] == 0.0
    assert p_end["indeterminate"] is False

    # Job-scoped ETA attaches eta_scope="job" alongside overall progress
    job_tracker = ProgressTracker(
        step_total=2,
        stage_weights={"a": (0.0, 50.0), "b": (50.0, 100.0)},
        eta_scope="job",
    )
    clock[0] = 2000.0
    job_tracker.start_phase("a", "Phase A", step_index=1, total=100)
    clock[0] = 2001.0
    pj = job_tracker.update(50, 100)
    assert pj["eta_scope"] == "job"
    assert pj["overall_pct"] == pytest.approx(25.0)
    assert pj["eta_s"] == pytest.approx(1.0, rel=0.25)

    # sha256_file_with_progress matches hashlib digest and reports chunk sizes
    blob = tmp_path / "payload.bin"
    payload = (b"forged-in-tokens-sha256-progress-" * 60000)[: 2 * 1024 * 1024 + 1234]
    blob.write_bytes(payload)
    seen_chunks: list[int] = []
    digest = sha256_file_with_progress(blob, on_chunk=seen_chunks.append, chunk_size=512 * 1024)
    assert sum(seen_chunks) == len(payload)
    assert len(seen_chunks) >= 4
    assert digest == hashlib.sha256(payload).hexdigest()


def test_async_jobs_progress_eta_and_cancel_e2e(tmp_path: Path) -> None:
    projects_root = tmp_path / "projects"
    projects_root.mkdir(parents=True, exist_ok=True)
    external_data_dir = _write_multipart_parquet_dataset(tmp_path / "external_parquets")

    app = create_app(projects_root=projects_root)
    project_dir: Path | None = None
    with TestClient(app) as client:
        try:
            # 1. Compose Simple LLM Starter config for fast CPU execution and create project
            simple_resp = client.post(
                "/api/config/compose",
                json={
                    "model": "custom",
                    "language": "th_en",
                    "simple_llm": True,
                    "overrides": {
                        "experiment": {"device": "cpu"},
                        "data": {
                            "tokenizer": {"vocab_size": 512},
                            "packing": {
                                "seq_len": 64,
                                "shard_tokens": 2048,
                                "val_holdout_mb": 0.05,
                            },
                        },
                        "precision_and_kernels": {
                            "compute_dtype": "float32",
                            "fp8_backend": "none",
                        },
                        "optimizer": {
                            "other_params": {"plugin": "adamw", "lr": 1e-3},
                            "schedule": {"total_tokens": 64 * 12, "warmup_tokens": 64},
                            "batch": {"target_tokens_per_step": 64, "micro_batch_size": 1},
                        },
                        "telemetry_and_watchdog": {
                            "log_t0_every_steps": 1,
                            "log_t1_every_steps": 2,
                            "eager_probe_t2_every_steps": 3,
                            "val_eval_every_steps": 3,
                            "samples_every_steps": 3,
                            "checkpoint_every_tokens": 128,
                        },
                    },
                },
            )
            assert simple_resp.status_code == 200, simple_resp.text
            simple_cfg = simple_resp.json()["config"]
            src_n_layers = int(simple_cfg["model"]["n_layers"])

            proj_resp = client.post(
                "/api/projects",
                json={
                    "name": "progress_e2e",
                    "model_preset": "custom",
                    "language_preset": "th_en",
                    "overrides": simple_cfg,
                },
            )
            assert proj_resp.status_code == 200, proj_resp.text
            project_dir = Path(proj_resp.json()["project_dir"])

            # 2. Async inspect job reports progress and stats
            inspect_resp = client.post(
                "/api/data/inspect",
                json={
                    "parquet_glob": str(external_data_dir / "*.parquet"),
                    "text_column": "text",
                    "async_job": True,
                },
            )
            assert inspect_resp.status_code == 200, inspect_resp.text
            inspect_payload = inspect_resp.json()
            assert inspect_payload["async"] is True
            inspect_done = _wait_job(client, inspect_payload["job"]["job_id"])
            assert inspect_done["status"] == "completed", inspect_done
            assert inspect_done["progress"]["overall_pct"] == pytest.approx(100.0)
            assert inspect_done["progress"]["eta_s"] == pytest.approx(0.0)
            assert inspect_done["result"]["total_files"] == 3
            assert inspect_done["result"]["total_rows"] == 54

            # 3. Async copy import job emits byte progress and registers source in fit.yaml
            import_resp = client.post(
                "/api/data/import-local",
                json={
                    "source_path": str(external_data_dir),
                    "source_name": "copied_corpus",
                    "text_column": "text",
                    "mode": "copy",
                    "replace_sources": True,
                    "async_job": True,
                },
            )
            assert import_resp.status_code == 200, import_resp.text
            import_payload = import_resp.json()
            assert import_payload["async"] is True
            assert import_payload["mode"] == "copy"
            assert import_payload["files_matched"] == 3
            import_done = _wait_job(client, import_payload["job"]["job_id"])
            assert import_done["status"] == "completed", import_done
            assert import_done["result"]["mode"] == "copy"
            copy_events = _read_events(
                project_dir / "jobs" / import_done["job_id"] / "events.jsonl"
            )
            assert any(
                ev.get("channel") == "jobs"
                and isinstance((ev.get("payload") or {}).get("progress"), dict)
                for ev in copy_events
            )

            # 4. Data prepare job records multi-stage progress and verifies cleanly
            prep_resp = client.post(
                "/api/data/prepare",
                json={"until": "pack", "workers": 1},
            )
            assert prep_resp.status_code == 200, prep_resp.text
            prep_job_id = prep_resp.json()["job_id"]
            prep_done = _wait_job(client, prep_job_id, timeout_s=180.0)
            assert prep_done["status"] == "completed", (
                f"prepare failed: error={prep_done.get('error')!r} progress={prep_done.get('progress')}"
            )
            assert prep_done["progress"]["overall_pct"] == pytest.approx(100.0)
            assert prep_done["progress"]["eta_s"] == pytest.approx(0.0)

            prep_events = _read_events(project_dir / "jobs" / prep_job_id / "events.jsonl")
            job_progress_phases = {
                ev["payload"]["progress"].get("phase")
                for ev in prep_events
                if ev.get("channel") == "jobs"
                and isinstance((ev.get("payload") or {}).get("progress"), dict)
            }
            assert len(job_progress_phases) >= 4

            verify_resp = client.post("/api/projects/verify", json={})
            assert verify_resp.status_code == 200, verify_resp.text
            assert verify_resp.json()["all_verified"] is True

            # 5. Async Pre-Flight Probe job produces preflight_probe.json
            probe_resp = client.post(
                "/api/probe/run",
                json={
                    "async_job": True,
                    "candidate_micro_batches": [1],
                    "grad_ckpt_modes": ["none"],
                },
            )
            assert probe_resp.status_code == 200, probe_resp.text
            probe_job_id = probe_resp.json()["job_id"]
            probe_done = _wait_job(client, probe_job_id, timeout_s=120.0)
            assert probe_done["status"] == "completed", probe_done
            assert (project_dir / "probes" / "preflight_probe.json").exists()

            # 6. Training run records step progress + ETA across status.json, events.jsonl, /api/runs, and /api/jobs
            run_resp = client.post(
                "/api/runs/start",
                json={"run_name": "cpu_eta_run", "max_steps": 4},
            )
            assert run_resp.status_code == 200, run_resp.text
            run_id = run_resp.json()["run_id"]
            train_job_id = run_resp.json()["job"]["job_id"]
            train_done = _wait_job(client, train_job_id, timeout_s=180.0)
            assert train_done["status"] == "completed", train_done
            assert train_done["progress"]["overall_pct"] == pytest.approx(100.0)
            assert train_done["progress"]["eta_s"] == pytest.approx(0.0)

            train_events = _read_events(project_dir / "jobs" / train_job_id / "events.jsonl")
            train_progress_events = [
                ev["payload"]["progress"]
                for ev in train_events
                if ev.get("channel") == "jobs"
                and isinstance((ev.get("payload") or {}).get("progress"), dict)
            ]
            assert any(
                (p.get("eta_s") is not None and p.get("eta_s", -1.0) >= 0.0)
                for p in train_progress_events
            )

            runs_list = client.get("/api/runs")
            assert runs_list.status_code == 200, runs_list.text
            matching_runs = [r for r in runs_list.json()["runs"] if r["id"] == run_id]
            assert len(matching_runs) == 1
            assert matching_runs[0]["job_id"] == train_job_id
            assert isinstance(matching_runs[0]["progress"], dict)

            jobs_list = client.get("/api/jobs")
            assert jobs_list.status_code == 200, jobs_list.text
            assert any(
                j["job_id"] == train_job_id and isinstance(j.get("progress"), dict)
                for j in jobs_list.json()["jobs"]
            )

            # 7. Async eval benchmark job writes rows to fit.db
            bench_resp = client.post(
                f"/api/runs/{run_id}/eval/benchmark",
                json={
                    "benchmark_name": "tiny_mc_check",
                    "async_job": True,
                    "items": [
                        {
                            "id": "q1",
                            "lang": "en",
                            "prompt": "The capital of Thailand is",
                            "choices": ["Bangkok", "Paris"],
                            "answer_idx": 0,
                        },
                        {
                            "id": "q2",
                            "lang": "en",
                            "prompt": "Two plus two equals",
                            "choices": ["three", "four"],
                            "answer_idx": 1,
                        },
                    ],
                },
            )
            assert bench_resp.status_code == 200, bench_resp.text
            bench_payload = bench_resp.json()
            assert bench_payload["async"] is True
            bench_done = _wait_job(client, bench_payload["job"]["job_id"], timeout_s=120.0)
            assert bench_done["status"] == "completed", bench_done
            bench_rows = client.get(f"/api/runs/{run_id}/eval/benchmarks")
            assert bench_rows.status_code == 200, bench_rows.text
            assert any(
                r["benchmark_name"] == "tiny_mc_check" for r in bench_rows.json()["benchmarks"]
            )

            # 8. Async surgery (DUS) & async HF export (plus async eval of surgery checkpoint)
            ckpts_resp = client.get("/api/checkpoints")
            assert ckpts_resp.status_code == 200, ckpts_resp.text
            ckpts = [c for c in ckpts_resp.json()["checkpoints"] if c.get("run_id") == run_id]
            assert ckpts
            src_ckpt_id = ckpts[-1]["id"]

            dus_resp = client.post(
                "/api/surgery/dus",
                json={
                    "source_checkpoint_id": src_ckpt_id,
                    "target_n_layers": src_n_layers + 2,
                    "async_job": True,
                },
            )
            assert dus_resp.status_code == 200, dus_resp.text
            dus_payload = dus_resp.json()
            assert dus_payload["async"] is True
            dus_done = _wait_job(client, dus_payload["job"]["job_id"], timeout_s=120.0)
            assert dus_done["status"] == "completed", dus_done
            upscaled_ckpt = dus_done["result"]["checkpoint_id"]
            assert upscaled_ckpt

            # Verify async eval loads the upscaled checkpoint's config.resolved.yaml
            dus_bench_resp = client.post(
                f"/api/runs/{run_id}/eval/benchmark",
                json={
                    "checkpoint_id": upscaled_ckpt,
                    "benchmark_name": "dus_ckpt_eval",
                    "async_job": True,
                    "items": [
                        {
                            "id": "q1",
                            "lang": "en",
                            "prompt": "One plus one equals",
                            "choices": ["two", "nine"],
                            "answer_idx": 0,
                        }
                    ],
                },
            )
            assert dus_bench_resp.status_code == 200, dus_bench_resp.text
            dus_bench_done = _wait_job(
                client, dus_bench_resp.json()["job"]["job_id"], timeout_s=120.0
            )
            assert dus_bench_done["status"] == "completed", dus_bench_done

            export_resp = client.post(
                "/api/export/hf",
                json={
                    "checkpoint_id": upscaled_ckpt,
                    "architecture": "llama",
                    "async_job": True,
                },
            )
            assert export_resp.status_code == 200, export_resp.text
            export_payload = export_resp.json()
            assert export_payload["async"] is True
            export_done = _wait_job(client, export_payload["job"]["job_id"], timeout_s=120.0)
            assert export_done["status"] == "completed", export_done
            export_dir = Path(export_done["result"]["output_dir"])
            assert (export_dir / "model.safetensors").exists()
            assert (export_dir / "config.json").exists()
            assert (export_dir / "tokenizer.json").exists()

            # 9. Cancellation: graceful pause on a running train job & immediate force cancel
            long_overrides = {
                "optimizer": {"schedule": {"total_tokens": 64 * 1000, "warmup_tokens": 64}},
                "telemetry_and_watchdog": {"checkpoint_every_tokens": 64 * 500},
            }
            pause_run_resp = client.post(
                "/api/runs/start",
                json={
                    "run_name": "pause_target_run",
                    "max_steps": 600,
                    "overrides": long_overrides,
                },
            )
            assert pause_run_resp.status_code == 200, pause_run_resp.text
            pause_job_id = pause_run_resp.json()["job"]["job_id"]

            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                st = _get_job(client, pause_job_id)
                if st and st.get("status") == "running" and st.get("alive"):
                    break
                time.sleep(0.1)

            cancel_pause = client.post(f"/api/jobs/{pause_job_id}/cancel", json={"force": False})
            assert cancel_pause.status_code == 200, cancel_pause.text
            cancel_pause_data = cancel_pause.json()
            assert cancel_pause_data["graceful_pause"] is True
            assert cancel_pause_data["status"] in {"pausing", "paused"}
            paused_done = _wait_job(client, pause_job_id, timeout_s=60.0)
            assert paused_done["status"] == "paused", paused_done

            force_run_resp = client.post(
                "/api/runs/start",
                json={
                    "run_name": "force_cancel_run",
                    "max_steps": 600,
                    "overrides": long_overrides,
                },
            )
            assert force_run_resp.status_code == 200, force_run_resp.text
            force_job_id = force_run_resp.json()["job"]["job_id"]

            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                st = _get_job(client, force_job_id)
                if st and st.get("status") == "running" and st.get("alive"):
                    break
                time.sleep(0.1)

            cancel_force = client.post(f"/api/jobs/{force_job_id}/cancel", json={"force": True})
            assert cancel_force.status_code == 200, cancel_force.text
            cancel_force_data = cancel_force.json()
            assert cancel_force_data["cancelled"] is True
            assert cancel_force_data["graceful_pause"] is False
            assert cancel_force_data["status"] == "cancelled"
            force_done = _get_job(client, force_job_id)
            assert force_done is not None
            assert force_done["status"] == "cancelled"
        finally:
            if project_dir is not None:
                app.state.fit.supervisor.terminate_all_jobs(project_dir)
