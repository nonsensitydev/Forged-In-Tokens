"""Phase 3 tests: hybrid OS-agnostic paths, detached worker jobs, pruning, and fleet summary."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from fit.hybrid import paths as hybrid_paths
from fit.orchestration.spec import State
from fit.orchestration.store import QueueStore
from fit.orchestration.vast import VastClient
from fit.server.app import create_app


def test_os_agnostic_default_paths_and_cancel_polling(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("FIT_PROJECTS_ROOT", raising=False)
    monkeypatch.delenv("FIT_HYBRID_ROOT", raising=False)
    monkeypatch.delenv("FIT_THAI_CORPUS", raising=False)

    base = tmp_path / "proj_root"
    assert hybrid_paths.default_hybrid_root(base) == (base / "thai470").resolve()
    assert hybrid_paths.default_corpus_root(base) == (base / "datasets" / "thai_corpus").resolve()

    custom_hybrid = tmp_path / "custom_hybrid"
    custom_corpus = tmp_path / "custom_corpus"
    monkeypatch.setenv("FIT_HYBRID_ROOT", str(custom_hybrid))
    monkeypatch.setenv("FIT_THAI_CORPUS", str(custom_corpus))
    assert hybrid_paths.default_hybrid_root(base) == custom_hybrid.resolve()
    assert hybrid_paths.default_corpus_root(base) == custom_corpus.resolve()

    ctl = tmp_path / "control.json"
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    assert hybrid_paths.poll_hybrid_cancel(ctl, run_dir) is None

    ctl.write_text(json.dumps({"action": "pause"}), encoding="utf-8")
    assert hybrid_paths.poll_hybrid_cancel(ctl, run_dir) == "pause"

    ctl.unlink()
    (run_dir / "STOP").write_text("", encoding="utf-8")
    assert hybrid_paths.poll_hybrid_cancel(ctl, run_dir) == "pause"


def test_hybrid_jobs_launch_and_graceful_control_cancel(tmp_path: Path, monkeypatch) -> None:
    proj_root = tmp_path / "projects"
    proj_root.mkdir()
    hybrid_root = proj_root / "thai470"
    corpus_root = proj_root / "thai_corpus"
    corpus_root.mkdir()
    monkeypatch.setenv("FIT_HYBRID_ROOT", str(hybrid_root))
    monkeypatch.setenv("FIT_THAI_CORPUS", str(corpus_root))

    app = create_app(projects_root=proj_root)
    client = TestClient(app)

    st = client.get("/api/hybrid/status")
    assert st.status_code == 200
    assert Path(st.json()["root"]) == hybrid_root.resolve()
    assert Path(st.json()["default_corpus"]) == corpus_root.resolve()

    # Launch a hybrid_tokenizer job against an empty corpus — verify it runs via WorkerSupervisor
    # and finishes/fails cleanly without needing fit.yaml.
    resp = client.post(
        "/api/hybrid/jobs/launch",
        json={"step": "tokenizer", "corpus_root": str(corpus_root), "budget": 1024},
    )
    assert resp.status_code == 200
    job = resp.json()["job"]
    job_id = job["job_id"]
    assert job["kind"] == "hybrid_tokenizer"

    listed = client.get("/api/hybrid/jobs")
    assert listed.status_code == 200
    assert any(j["job_id"] == job_id for j in listed.json()["jobs"])

    # Also test graceful control.json cancellation on a stubbed running job in supervisor.
    job_dir = hybrid_root / "jobs" / "hybrid_manual_test"
    job_dir.mkdir(parents=True, exist_ok=True)
    status_file = job_dir / "status.json"
    status_file.write_text(
        json.dumps(
            {
                "job_id": "hybrid_manual_test",
                "kind": "hybrid_train",
                "status": "running",
                "pid": 99999999,
                "started_at": time.time(),
            }
        ),
        encoding="utf-8",
    )
    import fit.server.supervisor as sup_mod

    orig_alive = sup_mod.is_pid_alive
    monkeypatch.setattr(sup_mod, "is_pid_alive", lambda pid: True if pid == 99999999 else orig_alive(pid))
    cancel_res = client.post("/api/hybrid/jobs/hybrid_manual_test/cancel", json={"force": False})
    assert cancel_res.status_code == 200
    assert cancel_res.json()["graceful_cancel"] is True
    assert cancel_res.json()["graceful_pause"] is True
    control_payload = json.loads((job_dir / "control.json").read_text(encoding="utf-8"))
    assert control_payload["action"] == "cancel"

    # Wait briefly for the spawned tokenizer worker to exit so tmp_path cleans up neatly.
    deadline = time.time() + 10.0
    while time.time() < deadline:
        cur = client.get("/api/hybrid/jobs").json()["jobs"]
        row = next((j for j in cur if j["job_id"] == job_id), None)
        if row and row.get("status") not in ("queued", "running", "stopping"):
            break
        time.sleep(0.1)


def test_queue_prune_delete_legacy_prune_and_fleet_summary(tmp_path: Path, monkeypatch) -> None:
    proj_root = tmp_path / "projects"
    proj_root.mkdir()
    app = create_app(projects_root=proj_root)
    client = TestClient(app)

    proj = proj_root / "demo_proj"
    resp = client.post("/api/projects", json={"name": "demo_proj", "path": str(proj)})
    assert resp.status_code == 200

    # Mock Vast user endpoint returning credit-only funds.
    def fake_current_user(self):
        return {
            "balance": 6.34,
            "credit": 6.34,
            "cash_balance": 0.0,
            "total_spend": 3.66,
            "has_ssh_key": True,
        }

    monkeypatch.setattr(VastClient, "current_user", fake_current_user)
    app.state.fit.queue.secrets.set_secret("provider:vast_ai", "api_key", "fake-key-for-test")

    store: QueueStore = app.state.fit.queue.store
    # Insert 3 jobs in terminal states: FAILED, CANCELLED, COMPLETED.
    j_fail = "job_test_fail"
    j_cancel = "job_test_cancel"
    j_done = "job_test_done"
    with store.write() as conn:
        now = time.time()
        for jid, state in ((j_fail, State.FAILED), (j_cancel, State.CANCELLED), (j_done, State.COMPLETED)):
            conn.execute(
                """
                INSERT INTO jobs (id, project, kind, state, provider_id, storage_id, spec, limits_json,
                                  handle, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    jid,
                    str(proj.resolve()),
                    "prepare",
                    state,
                    "local_gpu",
                    "local",
                    json.dumps({"kind": "prepare"}),
                    json.dumps({}),
                    json.dumps({}),
                    now,
                    now,
                ),
            )

    summary = client.get("/api/queue/fleet-summary")
    assert summary.status_code == 200
    data = summary.json()
    assert data["funds"]["vast_available_usd"] == 6.34
    assert data["funds"]["vast_credit_usd"] == 6.34
    assert data["funds"]["vast_total_spend_usd"] == 3.66
    assert data["funds"]["vast_has_ssh_key"] is True
    assert data["jobs"]["failed_or_cancelled"] == 2

    # Minimal/legacy spec job logs endpoint returns empty list instead of HTTP 400.
    logs_res = client.get(f"/api/queue/jobs/{j_fail}/logs?cursor=0")
    assert logs_res.status_code == 200
    assert logs_res.json()["logs"] == []

    pruned = client.post("/api/queue/jobs/prune", json={"states": ["FAILED"]})
    assert pruned.status_code == 200
    assert pruned.json()["removed"] == 1

    deleted = client.delete(f"/api/queue/jobs/{j_cancel}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] == j_cancel

    # Completed job remains.
    remaining = [j["id"] for j in client.get("/api/queue/jobs").json()["jobs"]]
    assert remaining == [j_done]

    # Legacy supervisor prune endpoint.
    sup_job_dir = proj / "jobs" / "legacy_failed_1"
    sup_job_dir.mkdir(parents=True, exist_ok=True)
    (sup_job_dir / "status.json").write_text(
        json.dumps({"job_id": "legacy_failed_1", "kind": "train", "status": "failed", "pid": 99999999}),
        encoding="utf-8",
    )
    leg_prune = client.post("/api/jobs/prune", json={"statuses": ["failed", "cancelled"]})
    assert leg_prune.status_code == 200
    assert leg_prune.json()["removed"] == 1
    assert not sup_job_dir.exists()
