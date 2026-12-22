"""Phase 6 end-to-end Studio & simple LLM training verification (SPA + CUDA/CPU + API + WS)."""

from __future__ import annotations

import json
import random
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import polars as pl
import torch
from fastapi.testclient import TestClient

from fit.server.app import create_app


def _wait_job(client: TestClient, job_id: str, timeout_s: float = 90.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        jobs = client.get("/api/jobs").json()["jobs"]
        for job in jobs:
            if job["job_id"] == job_id and job["status"] in (
                "completed",
                "paused",
                "failed",
                "crashed",
            ):
                return job
        time.sleep(0.25)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout_s}s")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_built_ui_serves_offline_assets_and_trains_simple_llm_end_to_end(tmp_path: Path) -> None:
    # 1. Verify built UI exists and is served by create_app()
    ui_dist = Path(__file__).resolve().parents[1] / "ui" / "dist"
    assert (ui_dist / "index.html").is_file(), (
        "Run `npm run build` inside ui/ before Phase 6 E2E test"
    )

    app = create_app(projects_root=tmp_path)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    run_ids: list[str] = []

    with TestClient(app) as client:
        html_res = client.get("/")
        assert html_res.status_code == 200
        assert "Forged In Tokens (FIT)" in html_res.text
        assert "no-store" in html_res.headers.get("cache-control", "").lower()
        assert "no-store" in client.get("/index.html").headers.get("cache-control", "").lower()

        # Verify built JS/CSS assets exist and contain zero external CDN links
        assets = list((ui_dist / "assets").glob("*"))
        assert len(assets) >= 2
        for asset in assets:
            if asset.suffix in (".js", ".css"):
                asset_res = client.get(f"/assets/{asset.name}")
                assert asset_res.status_code == 200
                text = asset_res.text
                assert "cdn.jsdelivr.net" not in text
                assert "unpkg.com" not in text

        # 2. Switch across en, th, th_en presets in Workspace 4 Composer
        prev_yaml = ""
        for lang in ("en", "th", "th_en"):
            comp = client.post(
                "/api/config/compose",
                json={"model": "340m_deep_thin", "language": lang, "previous_yaml": prev_yaml},
            ).json()
            assert comp["config"]["presets"]["language"] == lang
            if prev_yaml:
                assert len(comp["changed_lines"]) > 0
            prev_yaml = comp["yaml"]

        # 3. Compose Simple LLM Starter config for local training (using GPU cuda:0 if available)
        simple = client.post(
            "/api/config/compose",
            json={
                "model": "custom",
                "language": "th_en",
                "simple_llm": True,
                "overrides": {
                    "experiment": {"device": device},
                    "data": {
                        "tokenizer": {"vocab_size": 512},
                        "packing": {"seq_len": 64, "shard_tokens": 2048, "val_holdout_mb": 0.05},
                    },
                    "precision_and_kernels": {
                        "compute_dtype": "bfloat16" if device.startswith("cuda:") else "float32",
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
        ).json()
        assert simple["config"]["presets"]["model"] == "custom"

        proj_res = client.post(
            "/api/projects",
            json={
                "name": "e2e_simple_llm",
                "model_preset": "custom",
                "language_preset": "th_en",
                "overrides": simple["config"],
            },
        ).json()
        proj_dir = Path(proj_res["project_dir"])

        # 4. Create multi-part .parquet files in tmp_path, upload them, preview diffs, and prepare
        corpus_dir = tmp_path / "external_parquet_parts"
        corpus_dir.mkdir()
        rng = random.Random(1337)
        en_vocab = [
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
        ]
        th_topics = [
            "การฝึกโมเดลภาษาไทยและภาษาอังกฤษ",
            "ระบบนิเวศลุ่มแม่น้ำเจ้าพระยา",
            "การประมวลผลข้อความภาษาไทยอย่างมีประสิทธิภาพ",
            "การออกแบบคลังข้อมูลเอกสารคุณภาพสูง",
            "การจัดเรียงลำดับข้อมูลและหน้าต่างความสนใจ",
            "การตรวจสอบความถูกต้องของโทเคนและไบต์",
        ]
        th_tails = [
            "เพื่อพัฒนาความแม่นยำในการวิจัยเชิงลึกและการประมวลผลภาษาธรรมชาติ",
            "โดยอาศัยขั้นตอนการกรองเอกสารและการปรับมาตรฐานอักขระยูนิโค้ด",
            "สำหรับงานวิทยาศาสตร์ข้อมูลและการเรียนรู้เชิงลึกบนเครื่องเดสก์ท็อป",
            "พร้อมบันทึกแฮชของทุกขั้นตอนเพื่อให้สามารถตรวจสอบย้อนกลับได้เสมอ",
        ]
        docs_by_part: list[tuple[str, list[str]]] = [
            ("part-0000.parquet", []),
            ("part-0001.parquet", []),
            ("part-0002.parquet", []),
        ]
        for i in range(18):
            picked = rng.sample(en_vocab, 28)
            en_sent = (
                f"Report {i + 1}: In the laboratory study, the researchers examined {picked[0]} "
                f"and measured {picked[1]} across {picked[2]}. "
                f"Furthermore, they compared {picked[3]}, {picked[4]}, {picked[5]}, and {picked[6]} "
                f"with {picked[7]} and {picked[8]}. "
                f"During the afternoon session, their measurements on {picked[9]}, {picked[10]}, "
                f"{picked[11]}, {picked[12]}, and {picked[13]} matched {picked[14]} and {picked[15]}. "
                f"Finally, {picked[16]}, {picked[17]}, and {picked[18]} improved with {picked[19]} "
                f"while {picked[20]}, {picked[21]}, and {picked[22]} remained stable in every trial."
            )
            docs_by_part[0][1].append(en_sent)
            zw = "\u200b" if i % 4 == 0 else ""
            docs_by_part[1][1].append(
                f"รายงานที่ {i + 1}: นักวิจัยในห้องปฏิบัติการได้ศึกษาเรื่อง{th_topics[i % len(th_topics)]}{zw} "
                f"{th_tails[i % len(th_tails)]} และพบว่าการใช้{th_topics[(i + 2) % len(th_topics)]}"
                f"ช่วยเพิ่มประสิทธิภาพอย่างชัดเจน {th_tails[(i + 1) % len(th_tails)]}"
            )
            docs_by_part[2][1].append(
                f"บันทึกการทดลอง {i + 1}: ทีมวิศวกรกำลังทดสอบ{th_topics[i % len(th_topics)]}บน GPU "
                f"ด้วย PyTorch และ Transformer โดยใช้ BOS-aligned packing กับ QK-Norm "
                f"{th_tails[(i + 3) % len(th_tails)]} "
                f"The team verified {picked[23]}, {picked[24]}, {picked[25]}, and validation BPB cleanly."
            )

        upload_files = []
        rel_paths = []
        for fname, rows in docs_by_part:
            pq_path = corpus_dir / fname
            pl.DataFrame({"text": rows}).write_parquet(pq_path)
            upload_files.append(
                ("files", (fname, pq_path.read_bytes(), "application/octet-stream"))
            )
            rel_paths.append(f"bilingual_parts/{fname}")

        up_res = client.post(
            "/api/data/upload-parquets",
            data={
                "source_name": "e2e_parts",
                "replace_sources": "true",
                "relative_paths_json": json.dumps(rel_paths),
            },
            files=upload_files,
        )
        assert up_res.status_code == 200, up_res.text
        assert up_res.json()["files_uploaded"] == 3

        diff_res = client.post("/api/data/preview-clean", json={"limit": 42}).json()
        assert len(diff_res["sample_diffs"]) >= 5

        prep_job = client.post("/api/data/prepare", json={"until": "pack", "workers": 1}).json()
        prep_done = _wait_job(client, prep_job["job_id"])
        assert prep_done["status"] == "completed", prep_done

        # 5. Pre-flight probe & apply
        probe_res = client.post(
            "/api/probe/run",
            json={"async_job": False, "candidate_micro_batches": [1], "grad_ckpt_modes": ["none"]},
        ).json()
        assert probe_res["probe"]["parity"]["all_passed"] is True

        # 6. Start detached simple LLM training run
        run_res = client.post(
            "/api/runs/start", json={"run_name": "simple_e2e", "max_steps": 4}
        ).json()
        run_id = run_res["run_id"]
        run_ids.append(run_id)
        finished = _wait_job(client, run_res["job"]["job_id"])
        assert finished["status"] == "completed", finished

        # 7. Verify all visualizations' data endpoints return real data
        assert (
            len(
                client.get(f"/api/runs/{run_id}/metrics", params={"key": "train_loss"}).json()[
                    "points"
                ]
            )
            == 4
        )
        assert (
            len(
                client.get(
                    f"/api/runs/{run_id}/layers", params={"key": "update_weight_ratio"}
                ).json()["rows"]
            )
            > 0
        )
        assert (
            len(
                client.get(
                    f"/api/runs/{run_id}/matrices", params={"key": "attn_max_logit_lxH"}
                ).json()["data"]
            )
            == 4
        )
        assert len(client.get(f"/api/runs/{run_id}/eval/samples").json()["samples"]) >= 1

        # 8. Export HF + Model Card + Live Inference Playground
        assert "model.safetensors" in client.post("/api/export/hf", json={}).json()["files"]
        assert "Model Card" in client.post("/api/export/model-card", json={}).json()["markdown"]
        gen = client.post(
            "/api/inference/generate",
            json={"prompt": "ประเทศไทย", "max_new_tokens": 6, "temperature": 0.0},
        ).json()
        assert len(gen["tokens"]) >= 1

        for rid in run_ids:
            app.state.fit.supervisor.terminate_job(proj_dir, rid)

        # 9. Verify project deletion guardrails and active project deletion cleanup
        assert (
            client.delete("/api/projects", params={"path": str(tmp_path.parent)}).status_code == 403
        )
        temp_proj = client.post(
            "/api/projects",
            json={"name": "temp_to_delete", "model_preset": "custom", "language_preset": "en"},
        )
        assert temp_proj.status_code == 200
        temp_dir = Path(temp_proj.json()["project_dir"])
        del_res = client.delete("/api/projects", params={"path": str(temp_dir)})
        assert del_res.status_code == 200, del_res.text
        assert not temp_dir.exists()
        remaining = [p["path"] for p in client.get("/api/projects").json()["projects"]]
        assert str(temp_dir) not in remaining


def test_fit_studio_cli_launches_live_http_server(tmp_path: Path) -> None:
    port = _free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "fit.cli",
            "studio",
            "--projects-root",
            str(tmp_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--no-open",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.monotonic() + 20.0
        ok = False
        while time.monotonic() < deadline:
            try:
                r = httpx.get(f"http://127.0.0.1:{port}/", timeout=1.0)
                if r.status_code == 200 and "Forged In Tokens (FIT)" in r.text:
                    ok = True
                    break
            except httpx.HTTPError:
                time.sleep(0.3)
        assert ok, "fit studio failed to serve UI on HTTP"
        plugins = httpx.get(f"http://127.0.0.1:{port}/api/plugins", timeout=3.0).json()
        assert len(plugins["registries"]) == 12
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
