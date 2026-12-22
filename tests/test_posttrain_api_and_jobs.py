"""API and detached worker job tests for conversational post-training (/api/posttrain)."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from fit.server.app import create_app
from fit.server.supervisor import WorkerSupervisor
from tests.test_posttrain_core import _create_tiny_project, _write_jsonl


def _make_client_with_posttrain(proj_dir: Path) -> TestClient:
    app = create_app(project_dir=proj_dir, projects_root=proj_dir.parent)
    return TestClient(app)


def _wait_pt_job(
    client: TestClient, job_id: str, project_dir: Path, timeout_s: float = 90.0
) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.get(
            f"/api/posttrain/jobs/{job_id}", params={"project_dir": str(project_dir)}
        )
        assert res.status_code == 200
        job = res.json()["job"]
        if job["status"] in ("completed", "cancelled", "failed", "crashed"):
            return res.json()
        time.sleep(0.25)
    raise TimeoutError(f"Post-training job {job_id} did not finish within {timeout_s}s")


def test_posttrain_api_detached_sft_dpo_persistence_chat_and_compare(tmp_path: Path) -> None:
    proj, _base_ckpt_dir, _tok_path = _create_tiny_project(tmp_path)

    sft_train = _write_jsonl(
        tmp_path / "api_sft_train.jsonl",
        [
            {
                "messages": [
                    {"role": "user", "content": "What is the capital of Thailand?"},
                    {"role": "assistant", "content": "Bangkok is the capital of Thailand."},
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "สวัสดีครับ"},
                    {"role": "assistant", "content": "สวัสดีครับ ยินดีที่ได้ช่วยเหลือคุณครับ"},
                ]
            },
        ],
    )
    sft_val = _write_jsonl(
        tmp_path / "api_sft_val.jsonl",
        [
            {
                "messages": [
                    {"role": "user", "content": "Explain gravity simply."},
                    {
                        "role": "assistant",
                        "content": "Gravity pulls objects with mass toward each other.",
                    },
                ]
            }
        ],
    )
    sft_val_leaked = _write_jsonl(
        tmp_path / "api_sft_val_leaked.jsonl",
        [
            {
                "messages": [
                    {"role": "user", "content": "สวัสดีครับ"},
                    {"role": "assistant", "content": "Leaked prompt example"},
                ]
            }
        ],
    )
    dpo_train = _write_jsonl(
        tmp_path / "api_dpo_train.jsonl",
        [
            {
                "messages": [{"role": "user", "content": "What is the capital of Thailand?"}],
                "chosen": "Bangkok is the capital of Thailand.",
                "rejected": "noisy bad answer",
            },
            {
                "messages": [{"role": "user", "content": "สวัสดีครับ"}],
                "chosen": "สวัสดีครับ ยินดีที่ได้ช่วยเหลือคุณครับ",
                "rejected": "noisy bad answer",
            },
        ],
    )
    dpo_val = _write_jsonl(
        tmp_path / "api_dpo_val.jsonl",
        [
            {
                "messages": [{"role": "user", "content": "Explain gravity simply."}],
                "chosen": "Gravity pulls objects with mass toward each other.",
                "rejected": "noisy bad answer",
            }
        ],
    )

    with _make_client_with_posttrain(proj) as client:
        # 1. Overview & Checkpoints
        ov = client.get("/api/posttrain/overview", params={"project_dir": str(proj)})
        assert ov.status_code == 200
        ov_data = ov.json()
        assert ov_data["tokenizer"]["vocab_resized"] is False
        assert len(ov_data["checkpoints"]) == 1

        # 2. Dataset validation (clean vs 409 leakage)
        val_ok = client.post(
            "/api/posttrain/dataset/validate",
            json={
                "project_dir": str(proj),
                "stage": "sft",
                "dataset_path": str(sft_train),
                "validation_path": str(sft_val),
                "enforce_separation": True,
            },
        )
        assert val_ok.status_code == 200
        assert val_ok.json()["separation"]["separated"] is True

        val_bad = client.post(
            "/api/posttrain/dataset/validate",
            json={
                "project_dir": str(proj),
                "stage": "sft",
                "dataset_path": str(sft_train),
                "validation_path": str(sft_val_leaked),
                "enforce_separation": True,
            },
        )
        assert val_bad.status_code == 409

        # 3. Exact template & mask preview from dataset row
        prev = client.post(
            "/api/posttrain/template/preview",
            json={
                "project_dir": str(proj),
                "stage": "sft",
                "dataset_path": str(sft_train),
                "sample_index": 1,
                "max_seq_len": 96,
            },
        )
        assert prev.status_code == 200
        prev_data = prev.json()
        assert prev_data["summary"]["supervised_tokens"] > 0
        assert prev_data["summary"]["vocab_resized"] is False

        # 4. Launch detached SFT worker (leaked validation rejected with 409)
        bad_launch = client.post(
            "/api/posttrain/sft/launch",
            json={
                "project_dir": str(proj),
                "dataset_path": str(sft_train),
                "validation_path": str(sft_val_leaked),
                "device": "cpu",
                "max_steps": 2,
            },
        )
        assert bad_launch.status_code == 409

        sft_launch = client.post(
            "/api/posttrain/sft/launch",
            json={
                "project_dir": str(proj),
                "parent_checkpoint_id": "ckpt_run_base001_s00000010",
                "dataset_path": str(sft_train),
                "validation_path": str(sft_val),
                "device": "cpu",
                "dtype": "float32",
                "max_seq_len": 96,
                "batch_size": 2,
                "max_steps": 3,
                "learning_rate": 3e-3,
                "eval_every_steps": 3,
                "save_every_steps": 3,
                "async_job": True,
            },
        )
        assert sft_launch.status_code == 200
        sft_job_id = sft_launch.json()["job"]["job_id"]
        sft_detail = _wait_pt_job(client, sft_job_id, proj)
        assert sft_detail["job"]["status"] == "completed", sft_detail["job"].get("error")
        assert len(sft_detail["logs"]) >= 1
        assert "sft_loss" in sft_detail["metrics"]
        sft_ckpt_id = sft_detail["job"]["result"]["checkpoint"]["id"]

        # 5. Persistence check: fresh WorkerSupervisor sees completed job on disk
        fresh_sup = WorkerSupervisor()
        persisted = [j for j in fresh_sup.list_jobs(proj) if j["job_id"] == sft_job_id]
        assert len(persisted) == 1
        assert persisted[0]["status"] == "completed"

        # 6. Launch detached DPO worker from branched SFT checkpoint
        dpo_launch = client.post(
            "/api/posttrain/dpo/launch",
            json={
                "project_dir": str(proj),
                "parent_checkpoint_id": sft_ckpt_id,
                "dataset_path": str(dpo_train),
                "validation_path": str(dpo_val),
                "device": "cpu",
                "dtype": "float32",
                "max_seq_len": 96,
                "beta": 0.1,
                "batch_size": 2,
                "max_steps": 2,
                "learning_rate": 1e-3,
                "eval_every_steps": 2,
                "save_every_steps": 2,
                "precompute_ref_logprobs": True,
                "async_job": True,
            },
        )
        assert dpo_launch.status_code == 200
        dpo_job_id = dpo_launch.json()["job"]["job_id"]
        dpo_detail = _wait_pt_job(client, dpo_job_id, proj)
        assert dpo_detail["job"]["status"] == "completed", dpo_detail["job"].get("error")
        assert "dpo_loss" in dpo_detail["metrics"]
        dpo_ckpt_id = dpo_detail["job"]["result"]["checkpoint"]["id"]

        # 7. Chat generation and checkpoint comparison API
        chat_res = client.post(
            "/api/posttrain/chat/generate",
            json={
                "project_dir": str(proj),
                "checkpoint_id": dpo_ckpt_id,
                "messages": [{"role": "user", "content": "สวัสดีครับ"}],
                "max_new_tokens": 10,
                "temperature": 0.0,
                "seed": 42,
                "device": "cpu",
            },
        )
        assert chat_res.status_code == 200
        assert chat_res.json()["checkpoint_id"] == dpo_ckpt_id
        assert len(chat_res.json()["messages"]) == 2

        cmp_res = client.post(
            "/api/posttrain/eval/compare",
            json={
                "project_dir": str(proj),
                "checkpoints": ["ckpt_run_base001_s00000010", sft_ckpt_id, dpo_ckpt_id],
                "prompts": ["What is the capital of Thailand?", "สวัสดีครับ"],
                "max_new_tokens": 8,
                "temperature": 0.0,
                "seed": 42,
                "device": "cpu",
                "persist": True,
            },
        )
        assert cmp_res.status_code == 200
        cmp_id = cmp_res.json()["comparison"]["comparison_id"]

        listed_cmp = client.get(
            "/api/posttrain/eval/comparisons", params={"project_dir": str(proj)}
        )
        assert listed_cmp.status_code == 200
        assert any(c["comparison_id"] == cmp_id for c in listed_cmp.json()["comparisons"])


def test_posttrain_detached_job_cancellation(tmp_path: Path) -> None:
    proj, _base_ckpt_dir, _tok_path = _create_tiny_project(tmp_path)
    sft_train = _write_jsonl(
        tmp_path / "cancel_sft.jsonl",
        [
            {
                "messages": [
                    {"role": "user", "content": f"Question {i} about Thailand"},
                    {"role": "assistant", "content": f"Answer {i} Bangkok is the capital."},
                ]
            }
            for i in range(6)
        ],
    )

    with _make_client_with_posttrain(proj) as client:
        launch = client.post(
            "/api/posttrain/sft/launch",
            json={
                "project_dir": str(proj),
                "parent_checkpoint_id": "ckpt_run_base001_s00000010",
                "dataset_path": str(sft_train),
                "device": "cpu",
                "dtype": "float32",
                "max_seq_len": 96,
                "batch_size": 2,
                "max_steps": 250,
                "learning_rate": 1e-3,
                "eval_every_steps": 100,
                "save_every_steps": 100,
                "async_job": True,
            },
        )
        assert launch.status_code == 200
        job_id = launch.json()["job"]["job_id"]

        # Wait briefly until worker starts running
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            st = client.get(
                f"/api/posttrain/jobs/{job_id}", params={"project_dir": str(proj)}
            ).json()["job"]
            if st["status"] == "running":
                break
            time.sleep(0.15)

        cancel_res = client.post(
            f"/api/posttrain/jobs/{job_id}/cancel",
            json={"project_dir": str(proj), "force": False},
        )
        assert cancel_res.status_code == 200
        assert cancel_res.json()["cancelled"] is True

        final_detail = _wait_pt_job(client, job_id, proj, timeout_s=45.0)
        assert final_detail["job"]["status"] == "cancelled"
        # Ensure persisted status.json matches cancelled state
        disk_status = json.loads((proj / "jobs" / job_id / "status.json").read_text(encoding="utf-8"))
        assert disk_status["status"] == "cancelled"
