"""Verification tests for local drive browser, direct (zero-copy) vs copy imports, and external-drive storage."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import polars as pl
import yaml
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


def _sample_bilingual_rows() -> tuple[list[str], list[str], list[str]]:
    rng = random.Random(77)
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
    ]
    th_tails = [
        "เพื่อพัฒนาความแม่นยำในการวิจัยเชิงลึกและการประมวลผลภาษาธรรมชาติ",
        "โดยอาศัยขั้นตอนการกรองเอกสารและการปรับมาตรฐานอักขระยูนิโค้ด",
        "สำหรับงานวิทยาศาสตร์ข้อมูลและการเรียนรู้เชิงลึกบนเครื่องเดสก์ท็อป",
        "พร้อมบันทึกแฮชของทุกขั้นตอนเพื่อให้สามารถตรวจสอบย้อนกลับได้เสมอ",
    ]
    en_rows, th_rows, mixed_rows = [], [], []
    for i in range(18):
        picked = rng.sample(en_vocab, 24)
        en_rows.append(
            f"Report {i + 1}: In the laboratory study, the researchers examined {picked[0]} "
            f"and measured {picked[1]} across {picked[2]}. "
            f"Furthermore, they compared {picked[3]}, {picked[4]}, {picked[5]}, and {picked[6]} "
            f"with {picked[7]} and {picked[8]}. "
            f"During the afternoon session, their measurements on {picked[9]}, {picked[10]}, "
            f"{picked[11]}, {picked[12]}, and {picked[13]} matched {picked[14]} and {picked[15]}. "
            f"Finally, {picked[16]}, {picked[17]}, and {picked[18]} improved with {picked[19]} "
            f"while {picked[20]}, {picked[21]}, and {picked[22]} remained stable in every trial."
        )
        th_rows.append(
            f"รายงานที่ {i + 1}: นักวิจัยในห้องปฏิบัติการได้ศึกษาเรื่อง{th_topics[i % len(th_topics)]} "
            f"{th_tails[i % len(th_tails)]} และพบว่าการใช้{th_topics[(i + 1) % len(th_topics)]} "
            f"ช่วยเพิ่มประสิทธิภาพอย่างชัดเจน {th_tails[(i + 2) % len(th_tails)]}"
        )
        mixed_rows.append(
            f"บันทึกการทดลอง {i + 1}: ทีมวิศวกรกำลังทดสอบ{th_topics[i % len(th_topics)]}บน GPU "
            f"ด้วย PyTorch และ Transformer โดยใช้ BOS-aligned packing กับ QK-Norm "
            f"{th_tails[(i + 3) % len(th_tails)]} "
            f"The team verified {picked[0]}, {picked[1]}, {picked[2]}, and validation BPB cleanly."
        )
    return en_rows, th_rows, mixed_rows


def test_fs_browser_direct_vs_copy_import_and_external_storage(tmp_path: Path) -> None:
    projects_root = tmp_path / "pc_projects"
    external_root = tmp_path / "external_drive"
    projects_root.mkdir()
    external_root.mkdir()

    # Build a multi-part corpus inside a folder whose name contains brackets and spaces
    bracket_corpus = external_root / "[external] thai_en corpus"
    bracket_corpus.mkdir()
    en_rows, th_rows, mixed_rows = _sample_bilingual_rows()
    pl.DataFrame({"body": en_rows}).write_parquet(bracket_corpus / "part-0000.parquet")
    pl.DataFrame({"body": th_rows}).write_parquet(bracket_corpus / "part-0001.parquet")
    pl.DataFrame({"body": mixed_rows}).write_parquet(bracket_corpus / "part-0002.parquet")
    (bracket_corpus / "readme.txt").write_text("ignore non-parquet", encoding="utf-8")

    # Also create an external FIT project parent dir and external export dir
    ext_projects_parent = external_root / "FIT_Projects"
    ext_projects_parent.mkdir()
    ext_exports = external_root / "custom_exports"

    app = create_app(projects_root=projects_root)
    with TestClient(app) as client:
        # 1. FS Roots and Browse endpoints
        roots_res = client.get("/api/fs/roots")
        assert roots_res.status_code == 200
        roots_body = roots_res.json()
        assert len(roots_body["roots"]) >= 1
        assert roots_body["project_drive"]["free_bytes"] > 0

        empty_browse = client.get("/api/fs/browse")
        assert empty_browse.status_code == 200
        assert empty_browse.json()["current_path"] is None

        missing_browse = client.get(
            "/api/fs/browse", params={"path": str(external_root / "missing")}
        )
        assert missing_browse.status_code == 404

        browse_res = client.get(
            "/api/fs/browse",
            params={"path": str(bracket_corpus), "extensions": ".parquet"},
        )
        assert browse_res.status_code == 200
        b_json = browse_res.json()
        assert b_json["parquet_count"] == 3
        assert b_json["has_fit_project"] is False
        entry_names = [e["name"] for e in b_json["entries"]]
        assert entry_names == ["part-0000.parquet", "part-0001.parquet", "part-0002.parquet"]
        assert "readme.txt" not in entry_names

        # 2. Create project on external drive parent_dir (small simple LLM config)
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
                        "schedule": {"total_tokens": 64 * 8, "warmup_tokens": 64},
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
        ).json()["config"]

        ext_proj_res = client.post(
            "/api/projects",
            json={
                "name": "ext_llm",
                "parent_dir": f'"{ext_projects_parent}"',
                "model_preset": "custom",
                "language_preset": "th_en",
                "overrides": simple,
            },
        )
        assert ext_proj_res.status_code == 200, ext_proj_res.text
        ext_proj_dir = Path(ext_proj_res.json()["project_dir"])
        assert ext_proj_dir.resolve() == (ext_projects_parent / "ext_llm").resolve()
        assert (projects_root / ".fit_projects.json").is_file()

        # Verify browsing external parent shows FIT project flag
        parent_browse = client.get(
            "/api/fs/browse", params={"path": str(ext_projects_parent)}
        ).json()
        assert any(e["name"] == "ext_llm" and e["is_fit_project"] for e in parent_browse["entries"])

        # 3. Direct (Zero-Copy) import with quoted path and brackets in directory name
        probe_res = client.post(
            "/api/data/probe-columns",
            json={"parquet_glob": f'"{bracket_corpus}"'},
        )
        assert probe_res.status_code == 200, probe_res.text
        probe_json = probe_res.json()
        assert probe_json["file_count"] == 3
        assert probe_json["total_rows"] == 54
        assert probe_json["total_file_bytes"] > 0
        assert probe_json["recommended_text_column"] == "body"

        direct_res = client.post(
            "/api/data/import-local",
            json={
                "source_path": f'"{bracket_corpus}"',
                "source_name": "",
                "mode": "direct",
                "replace_sources": True,
            },
        )
        assert direct_res.status_code == 200, direct_res.text
        d_json = direct_res.json()
        assert d_json["mode"] == "direct"
        assert d_json["files_matched"] == 3
        assert d_json["files_copied"] == 0
        assert d_json["bytes_copied"] == 0
        assert d_json["source"]["text_column"] == "body"
        assert not (ext_proj_dir / "data" / "imported").exists()

        saved_cfg = yaml.safe_load((ext_proj_dir / "fit.yaml").read_text(encoding="utf-8"))
        assert saved_cfg["data"]["sources"][0]["parquet_glob"] == str(bracket_corpus.resolve())

        # Also test direct glob pattern (part-*.parquet)
        glob_res = client.post(
            "/api/data/import-local",
            json={
                "source_path": str(bracket_corpus / "part-*.parquet"),
                "source_name": "glob_alias",
                "mode": "direct",
                "replace_sources": False,
            },
        )
        assert glob_res.status_code == 200, glob_res.text
        assert glob_res.json()["files_copied"] == 0

        # Remove glob_alias before preparing so single source works cleanly without curriculum
        saved_cfg = yaml.safe_load((ext_proj_dir / "fit.yaml").read_text(encoding="utf-8"))
        saved_cfg["data"]["sources"] = [saved_cfg["data"]["sources"][0]]
        client.put("/api/config", json={"config": saved_cfg})

        # 4. Preview clean, prepare shards, and verify lineage using direct external files
        preview = client.post("/api/data/preview-clean", json={"limit": 36})
        assert preview.status_code == 200
        assert preview.json()["funnel"]["kept_docs"] >= 10

        prep_job = client.post("/api/data/prepare", json={"until": "pack", "workers": 1}).json()
        prep_done = _wait_job(client, prep_job["job_id"])
        assert prep_done["status"] == "completed", prep_done

        verify_res = client.post("/api/projects/verify").json()
        assert verify_res["all_verified"] is True

        # 5. Train short run, test direct benchmark path validation, and custom output_dir exports
        train_res = client.post(
            "/api/runs/start", json={"run_name": "ext_run", "max_steps": 2}
        ).json()
        run_id = train_res["run_id"]
        train_done = _wait_job(client, train_res["job"]["job_id"])
        assert train_done["status"] == "completed", train_done

        missing_bench = client.post(
            f"/api/runs/{run_id}/eval/benchmark",
            json={"benchmark_name": "missing", "benchmark_path": str(external_root / "nope.jsonl")},
        )
        assert missing_bench.status_code == 404

        bench_file = external_root / "mc_bench.jsonl"
        bench_file.write_text(
            json.dumps(
                {
                    "id": "q1",
                    "lang": "en",
                    "prompt": "Water boils at",
                    "choices": ["100 C", "0 C"],
                    "answer_idx": 0,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        bench_res = client.post(
            f"/api/runs/{run_id}/eval/benchmark",
            json={"benchmark_name": "direct_mc", "benchmark_path": f'"{bench_file}"'},
        )
        assert bench_res.status_code == 200, bench_res.text

        hf_res = client.post(
            "/api/export/hf",
            json={"architecture": "llama", "output_dir": str(ext_exports)},
        )
        assert hf_res.status_code == 200, hf_res.text
        assert Path(hf_res.json()["output_dir"]).resolve().is_relative_to(ext_exports.resolve())
        assert "model.safetensors" in hf_res.json()["files"]

        card_res = client.post(
            "/api/export/model-card",
            json={"output_dir": str(ext_exports)},
        )
        assert card_res.status_code == 200, card_res.text
        assert Path(card_res.json()["path"]).resolve().parent == ext_exports.resolve()

        # 6. Opt-in copy mode via import-local copies into data/imported/
        copy_res = client.post(
            "/api/data/import-local",
            json={
                "source_path": str(bracket_corpus),
                "source_name": "copied_set",
                "mode": "copy",
                "replace_sources": False,
            },
        )
        assert copy_res.status_code == 200, copy_res.text
        c_json = copy_res.json()
        assert c_json["mode"] == "copy"
        assert c_json["files_copied"] == 3
        assert c_json["bytes_copied"] > 0
        assert c_json["source"]["parquet_glob"] == "data/imported/copied_set/**/*.parquet"
        assert (ext_proj_dir / "data" / "imported" / "copied_set" / "part-0000.parquet").is_file()

        app.state.fit.supervisor.terminate_all_jobs(ext_proj_dir)

    # 7. Restart app and verify external project persists via .fit_projects.json & supports deletion
    restarted_app = create_app(projects_root=projects_root)
    with TestClient(restarted_app) as client2:
        listed = client2.get("/api/projects").json()["projects"]
        assert any(Path(p["path"]).resolve() == ext_proj_dir.resolve() for p in listed)

        # Guardrail still rejects deleting arbitrary paths outside projects_root
        assert (
            client2.delete("/api/projects", params={"path": str(external_root)}).status_code == 403
        )

        del_res = client2.delete("/api/projects", params={"path": str(ext_proj_dir)})
        assert del_res.status_code == 200, del_res.text
        assert not ext_proj_dir.exists()
        assert not (projects_root / ".fit_projects.json").exists()
