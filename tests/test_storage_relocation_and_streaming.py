"""Tests for relocatable storage buckets, per-action resource estimates, and direct Parquet streaming."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import polars as pl
from fastapi.testclient import TestClient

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
    rng = random.Random(4242)
    for part_idx in range(3):
        rows: list[dict[str, str]] = []
        for i in range(6):
            doc_num = part_idx * 6 + i
            rows.append({"text": _make_english_doc(rng, doc_num), "doc_id": f"en-{doc_num}"})
            rows.append({"text": _make_thai_doc(rng, doc_num), "doc_id": f"th-{doc_num}"})
            rows.append({"text": _make_mixed_doc(rng, doc_num), "doc_id": f"mix-{doc_num}"})
        pl.DataFrame(rows).write_parquet(root / f"part-{part_idx:03d}.parquet")
    return root


def _wait_job(client: TestClient, job_id: str, *, timeout_s: float = 180.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        resp = client.get("/api/jobs")
        if resp.status_code == 200:
            for job in resp.json().get("jobs", []):
                if job.get("job_id") == job_id:
                    last = job
                    if job.get("status") in {
                        "completed",
                        "failed",
                        "paused",
                        "cancelled",
                        "crashed",
                    }:
                        return job
        time.sleep(0.25)
    raise TimeoutError(f"Job {job_id} did not settle within {timeout_s}s; last={last}")


def _compose_tiny_cpu_project(client: TestClient, name: str) -> tuple[Path, int]:
    comp = client.post(
        "/api/config/compose",
        json={
            "model": "custom",
            "language": "th_en",
            "simple_llm": True,
            "overrides": {
                "experiment": {"device": "cpu"},
                "data": {
                    "tokenizer": {"vocab_size": 512},
                    "packing": {"seq_len": 64, "shard_tokens": 2048, "val_holdout_mb": 0.05},
                },
                "precision_and_kernels": {"compute_dtype": "float32", "fp8_backend": "none"},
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
    assert comp.status_code == 200, comp.text
    cfg = comp.json()["config"]
    proj = client.post(
        "/api/projects",
        json={
            "name": name,
            "model_preset": "custom",
            "language_preset": "th_en",
            "overrides": cfg,
        },
    )
    assert proj.status_code == 200, proj.text
    return Path(proj.json()["project_dir"]), int(cfg["model"]["n_layers"])


def test_relocated_storage_buckets_estimates_and_cleanup(tmp_path: Path) -> None:
    pc_projects = tmp_path / "pc_drive" / "projects"
    pc_projects.mkdir(parents=True)
    ext_drive = tmp_path / "ext_drive"
    ext_raw = _write_multipart_parquet_dataset(ext_drive / "raw_dataset")
    ext_artifacts = ext_drive / "artifacts"
    ext_scratch = ext_drive / "scratch"
    ext_checkpoints = ext_drive / "checkpoints"
    ext_exports = ext_drive / "exports"

    app = create_app(projects_root=pc_projects)
    proj_dir: Path | None = None
    with TestClient(app) as client:
        try:
            proj_dir, n_layers = _compose_tiny_cpu_project(client, "reloc_proj")

            imp = client.post(
                "/api/data/import-local",
                json={
                    "source_path": str(ext_raw),
                    "source_name": "ext_bilingual",
                    "text_column": "text",
                    "mode": "direct",
                    "replace_sources": True,
                },
            )
            assert imp.status_code == 200, imp.text

            upd = client.put(
                "/api/storage/paths",
                json={
                    "artifacts_dir": str(ext_artifacts),
                    "scratch_dir": str(ext_scratch),
                    "checkpoints_dir": str(ext_checkpoints),
                    "exports_dir": str(ext_exports),
                },
            )
            assert upd.status_code == 200, upd.text

            ov = client.get("/api/storage/overview")
            assert ov.status_code == 200, ov.text
            ov_data = ov.json()
            assert len(ov_data["drives"]) >= 1
            for bucket_key, expected_path in (
                ("artifacts", ext_artifacts),
                ("scratch", ext_scratch),
                ("checkpoints", ext_checkpoints),
                ("exports", ext_exports),
            ):
                b = ov_data["buckets"][bucket_key]
                assert Path(b["path"]).resolve() == expected_path.resolve()
                assert b["is_custom"] is True
                assert b["free_bytes"] > 0

            # Per-action estimates cover all studio actions cleanly
            for action, params in (
                ("prepare", {"until": "pack"}),
                ("prepare", {"until": "tokenizer_streaming"}),
                ("train", {"data_mode": "streaming_parquet"}),
                ("probe", {}),
                ("eval", {}),
                ("surgery", {"op": "dus", "target_n_layers": n_layers + 2}),
                ("export", {"op": "hf"}),
                ("export", {"op": "gguf", "quantizations": ["F16", "Q8_0"]}),
                ("import", {"mode": "direct", "source_path": str(ext_raw)}),
                ("all", {}),
            ):
                est = client.post(
                    "/api/storage/estimate", json={"action": action, "params": params}
                )
                assert est.status_code == 200, (action, est.text)
                if action != "all":
                    body = est.json()
                    assert body["target_drive"]
                    assert body["peak_disk_bytes"] >= 0

            # Run Full Prepare -> Verify -> Train -> Surgery -> Export and confirm files land in ext_drive
            prep_job = client.post("/api/data/prepare", json={"until": "pack", "workers": 1}).json()
            prep_done = _wait_job(client, prep_job["job_id"])
            assert prep_done["status"] == "completed", prep_done

            assert not (proj_dir / "artifacts").exists()
            assert (ext_artifacts / "clean").is_dir()
            assert (ext_artifacts / "tokenizer").is_dir()
            assert (ext_artifacts / "pack").is_dir()

            verify_res = client.post("/api/projects/verify", json={})
            assert verify_res.status_code == 200, verify_res.text
            assert verify_res.json()["all_verified"] is True, verify_res.json()

            train_res = client.post(
                "/api/runs/start", json={"run_name": "reloc_train", "max_steps": 4}
            ).json()
            run_id = train_res["run_id"]
            train_done = _wait_job(client, train_res["job"]["job_id"])
            assert train_done["status"] == "completed", train_done

            assert not (proj_dir / "checkpoints").exists()
            assert any((ext_checkpoints / run_id).glob("step_*"))

            ckpts = client.get("/api/checkpoints").json()["checkpoints"]
            src_ckpt_id = ckpts[-1]["id"]

            dus_res = client.post(
                "/api/surgery/dus",
                json={
                    "source_checkpoint_id": src_ckpt_id,
                    "target_n_layers": n_layers + 2,
                    "async_job": True,
                },
            ).json()
            dus_done = _wait_job(client, dus_res["job"]["job_id"])
            assert dus_done["status"] == "completed", dus_done
            upscaled_ckpt = dus_done["result"]["checkpoint_id"]
            assert any((ext_checkpoints / "surgery").glob("dus_*"))

            exp_res = client.post(
                "/api/export/hf",
                json={"checkpoint_id": upscaled_ckpt, "architecture": "llama", "async_job": True},
            ).json()
            exp_done = _wait_job(client, exp_res["job"]["job_id"])
            assert exp_done["status"] == "completed", exp_done
            exp_out = Path(exp_done["result"]["output_dir"])
            assert exp_out.resolve().is_relative_to(ext_exports.resolve())
            assert (exp_out / "model.safetensors").is_file()
            assert not (proj_dir / "exports").exists()

            # Reclaim intermediate train.jsonl while packed shards remain intact
            train_jsonls = list((ext_artifacts / "clean").glob("*/train.jsonl"))
            assert train_jsonls
            clean_res = client.post("/api/storage/cleanup", json={"target": "clean_train_jsonl"})
            assert clean_res.status_code == 200, clean_res.text
            assert clean_res.json()["freed_bytes"] > 0
            assert not list((ext_artifacts / "clean").glob("*/train.jsonl"))
            assert list((ext_artifacts / "pack").glob("*/shard_*.bin"))
        finally:
            if proj_dir is not None:
                app.state.fit.supervisor.terminate_all_jobs(proj_dir)


def test_direct_parquet_streaming_prep_train_and_resume(tmp_path: Path) -> None:
    pc_projects = tmp_path / "pc_drive" / "projects"
    pc_projects.mkdir(parents=True)
    ext_corpus = _write_multipart_parquet_dataset(tmp_path / "ext_drive" / "external_corpus")

    app = create_app(projects_root=pc_projects)
    proj_dir: Path | None = None
    with TestClient(app) as client:
        try:
            proj_dir, _ = _compose_tiny_cpu_project(client, "stream_proj")

            imp = client.post(
                "/api/data/import-local",
                json={
                    "source_path": str(ext_corpus),
                    "source_name": "stream_src",
                    "text_column": "text",
                    "mode": "direct",
                    "replace_sources": True,
                },
            )
            assert imp.status_code == 200, imp.text
            assert not (proj_dir / "data" / "imported").exists()

            # Compare estimate: streaming_parquet uses far less disk than full pre-pack
            est_stream = client.post(
                "/api/storage/estimate",
                json={"action": "prepare", "params": {"until": "tokenizer_streaming"}},
            ).json()
            est_pack = client.post(
                "/api/storage/estimate",
                json={"action": "prepare", "params": {"until": "pack"}},
            ).json()
            assert est_stream["peak_disk_bytes"] > 0
            assert est_pack["streaming_alt_bytes"] == est_stream["peak_disk_bytes"]

            # Prepare ONLY streaming tokenizer + tiny val split (0 B train.jsonl or shard_*.bin)
            prep_job = client.post(
                "/api/data/prepare", json={"until": "tokenizer_streaming", "workers": 1}
            ).json()
            prep_done = _wait_job(client, prep_job["job_id"])
            assert prep_done["status"] == "completed", prep_done

            tok_files = list((proj_dir / "artifacts" / "tokenizer").glob("*/tokenizer.json"))
            assert tok_files
            assert list(tok_files[0].parent.glob("val_*.bin"))
            assert not (proj_dir / "artifacts" / "clean").exists()
            assert not (proj_dir / "artifacts" / "pack").exists()

            verify_res = client.post("/api/projects/verify", json={})
            assert verify_res.status_code == 200, verify_res.text
            assert verify_res.json()["all_verified"] is True, verify_res.json()

            # Launch detached training in Direct Parquet Streaming mode
            start_res = client.post(
                "/api/runs/start",
                json={
                    "run_name": "streaming_run",
                    "max_steps": 4,
                    "data_mode": "streaming_parquet",
                },
            )
            assert start_res.status_code == 200, start_res.text
            assert start_res.json()["data_mode"] == "streaming_parquet"
            run_id = start_res.json()["run_id"]
            train_done = _wait_job(client, start_res.json()["job"]["job_id"])
            assert train_done["status"] == "completed", train_done

            metrics = client.get(
                f"/api/runs/{run_id}/metrics", params={"keys": "train_loss"}
            ).json()
            assert len(metrics["series"]["train_loss"]) == 4

            ckpt_states = list(
                (proj_dir / "checkpoints" / run_id).glob("step_*/trainer_state.json")
            )
            assert ckpt_states
            state_data = json.loads(ckpt_states[-1].read_text(encoding="utf-8"))
            assert state_data["loader_state"]["mode"] == "streaming_parquet"

            # Resume seamlessly in streaming_parquet mode for 2 more steps (4 -> 6)
            resume_res = client.post(
                f"/api/runs/{run_id}/resume",
                json={"max_steps": 2},
            )
            assert resume_res.status_code == 200, resume_res.text
            assert resume_res.json()["data_mode"] == "streaming_parquet"
            resume_done = _wait_job(client, resume_res.json()["job"]["job_id"])
            assert resume_done["status"] == "completed", resume_done
            assert resume_done["result"]["step"] == 6

            metrics_after = client.get(
                f"/api/runs/{run_id}/metrics", params={"keys": "train_loss"}
            ).json()
            assert len(metrics_after["series"]["train_loss"]) == 6
            assert metrics_after["series"]["train_loss"][-1]["step"] == 6

            # Export HF model cleanly without any pack shards
            exp_res = client.post(
                "/api/export/hf", json={"architecture": "llama", "async_job": True}
            ).json()
            exp_done = _wait_job(client, exp_res["job"]["job_id"])
            assert exp_done["status"] == "completed", exp_done
            assert (Path(exp_done["result"]["output_dir"]) / "model.safetensors").is_file()
        finally:
            if proj_dir is not None:
                app.state.fit.supervisor.terminate_all_jobs(proj_dir)
