"""Phase 5 exit-gate tests: FastAPI Control Plane, detached workers, WebSocket hub, LTTB & APIs."""

from __future__ import annotations

import io
import json
import random
import time
from pathlib import Path

import polars as pl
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


def test_full_server_api_detached_worker_ws_pause_branch_and_inference(tmp_path: Path) -> None:
    app = create_app(projects_root=tmp_path)
    active_run_ids: list[str] = []

    with TestClient(app) as client:
        # 1. Plugin inventory across all 12 registries
        plugins = client.get("/api/plugins").json()["registries"]
        assert len(plugins) == 12
        for kind in (
            "cleaner",
            "tokenizer",
            "pretokenizer",
            "packer",
            "norm",
            "pos_emb",
            "attention",
            "mlp",
            "optimizer",
            "schedule",
            "kernel",
            "surgery",
        ):
            assert len(plugins[kind]) >= 1

        # 2. Compose across en, th, th_en + simple_llm
        for lang in ("en", "th", "th_en"):
            res = client.post(
                "/api/config/compose",
                json={"model": "340m_deep_thin", "language": lang, "simple_llm": False},
            )
            assert res.status_code == 200
            body = res.json()
            assert body["config"]["presets"]["language"] == lang
            assert body["calculator"]["parameters"]["total"] > 300_000_000

        simple = client.post(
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
                        "log_t1_every_steps": 1,
                        "eager_probe_t2_every_steps": 2,
                        "val_eval_every_steps": 2,
                        "samples_every_steps": 2,
                        "checkpoint_every_tokens": 128,
                    },
                },
            },
        )
        assert simple.status_code == 200
        simple_cfg = simple.json()["config"]

        # 3. Create project and verify selection + hardware endpoint
        proj_res = client.post(
            "/api/projects",
            json={
                "name": "studio_smoke",
                "model_preset": "custom",
                "language_preset": "th_en",
                "overrides": simple_cfg,
            },
        )
        assert proj_res.status_code == 200
        proj_dir = Path(proj_res.json()["project_dir"])
        assert len(client.get("/api/projects").json()["projects"]) == 1
        assert client.get("/api/hardware", params={"device": "cpu"}).json()["hardware"]["available"]

        # 4. Create multi-part Parquet files in memory/tmp, confirm removed endpoint,
        #    upload multi-part .parquet via multipart API, probe columns, and prepare
        assert "/api/data/sample-corpus" not in {getattr(r, "path", "") for r in app.routes}
        assert client.get("/api/data/sample-corpus").status_code == 404
        assert client.post("/api/data/sample-corpus", json={}).status_code in (404, 405)

        rng = random.Random(2026)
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
        en_texts, th_texts, mix_texts = [], [], []
        for i in range(18):
            picked = rng.sample(en_vocab, 28)
            en_texts.append(
                f"Report {i + 1}: In the laboratory study, the researchers examined {picked[0]} "
                f"and measured {picked[1]} across {picked[2]}. "
                f"Furthermore, they compared {picked[3]}, {picked[4]}, {picked[5]}, and {picked[6]} "
                f"with {picked[7]} and {picked[8]}. "
                f"During the afternoon session, their measurements on {picked[9]}, {picked[10]}, "
                f"{picked[11]}, {picked[12]}, and {picked[13]} matched {picked[14]} and {picked[15]}. "
                f"Finally, {picked[16]}, {picked[17]}, and {picked[18]} improved with {picked[19]} "
                f"while {picked[20]}, {picked[21]}, and {picked[22]} remained stable in every trial."
            )
            zw = "\u200b" if i % 4 == 0 else ""
            th_texts.append(
                f"รายงานที่ {i + 1}: นักวิจัยในห้องปฏิบัติการได้ศึกษาเรื่อง{th_topics[i % len(th_topics)]}{zw} "
                f"{th_tails[i % len(th_tails)]} และพบว่าการใช้{th_topics[(i + 2) % len(th_topics)]}"
                f"ช่วยเพิ่มประสิทธิภาพอย่างชัดเจน {th_tails[(i + 1) % len(th_tails)]}"
            )
            mix_texts.append(
                f"บันทึกการทดลอง {i + 1}: ทีมวิศวกรกำลังทดสอบ{th_topics[i % len(th_topics)]}บน GPU "
                f"ด้วย PyTorch และ Transformer โดยใช้ BOS-aligned packing กับ QK-Norm "
                f"{th_tails[(i + 3) % len(th_tails)]} "
                f"The team verified {picked[23]}, {picked[24]}, {picked[25]}, and validation BPB cleanly."
            )

        upload_files = []
        rel_paths = []
        for part_idx, (part_name, rows) in enumerate(
            [
                ("shard_set/part-0000.parquet", en_texts),
                ("shard_set/part-0001.parquet", th_texts),
                ("shard_set/part-0002.parquet", mix_texts),
            ]
        ):
            buf = io.BytesIO()
            pl.DataFrame({"content": rows}).write_parquet(buf)
            upload_files.append(
                (
                    "files",
                    (f"part-{part_idx:04d}.parquet", buf.getvalue(), "application/octet-stream"),
                )
            )
            rel_paths.append(part_name)

        up_res = client.post(
            "/api/data/upload-parquets",
            data={
                "source_name": "uploaded_bilingual",
                "text_column": "",
                "replace_sources": "true",
                "relative_paths_json": json.dumps(rel_paths),
            },
            files=upload_files,
        )
        assert up_res.status_code == 200, up_res.text
        up_json = up_res.json()
        assert up_json["files_uploaded"] == 3
        assert up_json["source"]["text_column"] == "content"

        probe_col_res = client.post(
            "/api/data/probe-columns",
            json={"parquet_glob": "data/imported/uploaded_bilingual/**/*.parquet"},
        )
        assert probe_col_res.status_code == 200
        assert probe_col_res.json()["recommended_text_column"] == "content"

        preview = client.post("/api/data/preview-clean", json={"limit": 42})
        assert preview.status_code == 200
        assert preview.json()["funnel"]["kept_docs"] >= 6

        prep_job = client.post("/api/data/prepare", json={"until": "pack", "workers": 1}).json()
        finished_prep = _wait_job(client, prep_job["job_id"])
        assert finished_prep["status"] == "completed", finished_prep

        verify_res = client.post("/api/projects/verify").json()
        assert verify_res["all_verified"] is True

        # Tokenizer audit, interactive colorizer, and pack preview
        assert client.get("/api/tokenizer/audit").json()["available"] is True
        tok_viz = client.post(
            "/api/tokenizer/tokenize",
            json={"text": "ภาษาไทย and English 123"},
        ).json()
        assert tok_viz["token_count"] >= 3
        pack_prev = client.get("/api/tokenizer/pack-preview").json()
        assert pack_prev["available"] is True
        assert len(pack_prev["sequences"]) >= 1

        # 5. Pre-Flight Probe
        probe_res = client.post(
            "/api/probe/run",
            json={"async_job": False, "candidate_micro_batches": [1], "grad_ckpt_modes": ["none"]},
        ).json()
        assert probe_res["probe"]["parity"]["all_passed"] is True
        assert client.post("/api/probe/apply", json={}).status_code == 200

        # 6. Start detached training worker and verify WebSocket streaming + WS disconnect survival
        ws_messages: list[dict] = []
        with client.websocket_connect("/ws/stream") as ws:
            hw_msg = ws.receive_json()
            assert hw_msg["channel"] == "hw"
            ws_messages.append(hw_msg)

            start_res = client.post(
                "/api/runs/start",
                json={"run_name": "ws_smoke", "max_steps": 4},
            ).json()
            run_id = start_res["run_id"]
            active_run_ids.append(run_id)
            train_job_id = start_res["job"]["job_id"]

            # Disconnect WS immediately to verify worker keeps running uninterrupted!
        finished_train = _wait_job(client, train_job_id)
        assert finished_train["status"] == "completed", finished_train

        # Verify worker tailer captured logs/metrics
        logs_res = client.get(f"/api/runs/{run_id}/logs").json()
        assert len(logs_res["logs"]) >= 1

        # 7. Query LTTB scalar metrics, layers, matrices, and eval samples
        keys = client.get(f"/api/runs/{run_id}/metrics/keys").json()["keys"]
        assert "train_loss" in keys
        assert "val_bpb/overall" in keys
        metrics_res = client.get(
            f"/api/runs/{run_id}/metrics", params={"key": "train_loss", "max_points": 100}
        ).json()
        assert len(metrics_res["points"]) == 4

        layers_res = client.get(
            f"/api/runs/{run_id}/layers", params={"key": "update_weight_ratio"}
        ).json()
        assert len(layers_res["rows"]) >= 4

        mat_res = client.get(
            f"/api/runs/{run_id}/matrices", params={"key": "attn_max_logit_lxH"}
        ).json()
        assert len(mat_res["steps"]) >= 1
        assert len(mat_res["data"]) == 4  # 4 layers in simple_llm

        samples_res = client.get(f"/api/runs/{run_id}/eval/samples").json()
        assert len(samples_res["samples"]) >= 1

        # 8. Start a longer run, test graceful pause control, then branch WSD cooldown
        long_run = client.post(
            "/api/runs/start", json={"run_name": "pausable", "max_steps": 40}
        ).json()
        pausable_id = long_run["run_id"]
        active_run_ids.append(pausable_id)
        pausable_job = long_run["job"]["job_id"]

        # Wait until at least 1 step is written, then send pause
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            pts = client.get(
                f"/api/runs/{pausable_id}/metrics", params={"key": "train_loss"}
            ).json()["points"]
            if pts:
                break
            time.sleep(0.2)

        pause_ack = client.post(f"/api/runs/{pausable_id}/pause").json()
        assert pause_ack["delivered"] is True
        paused_job = _wait_job(client, pausable_job)
        assert paused_job["status"] in ("paused", "completed")

        # Branch a WSD cooldown run from saved checkpoint
        branch_res = client.post(
            f"/api/runs/{run_id}/branch-cooldown",
            json={"cooldown_tokens": 128, "decay_shape": "cosine", "max_steps": 2},
        ).json()
        branch_id = branch_res["run_id"]
        active_run_ids.append(branch_id)
        finished_branch = _wait_job(client, branch_res["job"]["job_id"])
        assert finished_branch["status"] == "completed", finished_branch

        # 9. Checkpoints DAG, Model Card, HF export, and live Inference Playground
        dag_res = client.get("/api/checkpoints").json()
        assert len(dag_res["checkpoints"]) >= 2
        assert len(dag_res["dag"]["edges"]) >= 1

        hf_res = client.post("/api/export/hf", json={"architecture": "llama"}).json()
        assert "model.safetensors" in hf_res["files"]

        card_res = client.post("/api/export/model-card", json={}).json()
        assert "Model Card" in card_res["markdown"]

        inf_res = client.post(
            "/api/inference/generate",
            json={"prompt": "ประเทศไทย", "max_new_tokens": 8, "temperature": 0.0},
        ).json()
        assert len(inf_res["tokens"]) >= 1
        assert "top_k" in inf_res["tokens"][0]

        # Cleanup any stray worker processes if any
        for rid in active_run_ids:
            app.state.fit.supervisor.terminate_job(proj_dir, rid)
