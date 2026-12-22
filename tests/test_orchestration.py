"""Queue contracts, recovery and detached CPU execution. No provider credentials required."""
from __future__ import annotations

import json
import random
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
import pytest

from fit.config.composer import compose, dump_yaml
from fit.orchestration.providers import Estimate, Poll
from fit.orchestration.queue import JobQueue
from fit.orchestration.spec import TERMINAL, JobSpec, Limits, State, Submission, Telemetry
from fit.server.app import create_app
from fit.server.headless import build_headless_app
from fit.server.routes.config import simple_llm_overrides
from fit.workers.process import terminate_pid
from tests.test_progress_eta_and_jobs import _make_english_doc


def create_project(folder):
    folder.mkdir()
    overrides = simple_llm_overrides("en", "cpu")
    overrides["data"]["sources"] = [{"name":"docs","parquet_glob":"docs.parquet"}]
    overrides["data"]["tokenizer"]["vocab_size"] = 512
    overrides["data"]["packing"].update(seq_len=64, shard_tokens=1024, val_holdout_mb=0.01)
    overrides["optimizer"]["batch"].update(target_tokens_per_step=64,micro_batch_size=1)
    overrides["model"].update(d_model=64,n_layers=2,n_heads=4,n_kv_heads=2,head_dim=16,mlp_hidden_dim=128)
    overrides["telemetry_and_watchdog"].update(checkpoint_every_tokens=128, probe_prompts=[])
    cfg = compose("custom", "en", overrides)
    (folder / "fit.yaml").write_text(dump_yaml(cfg),encoding="utf8")
    return folder


def wait(queue, job_id, expected=State.COMPLETED, timeout=100):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        queue.tick()
        row = queue.store.get(job_id)
        if row["state"] in TERMINAL:
            log = Path(row["project"]) / "jobs" / job_id / "stdout.log"
            assert row["state"] == expected, (row["error"],log.read_text("utf8")[-2500:] if log.exists() else "")
            return row
        time.sleep(0.1)
    pytest.fail(f"Timed out waiting for {job_id}: {queue.store.get(job_id)}")


def states(q, job_id):
    return [e["payload"]["state"] for e in q.store.events(job_id) if e["type"]=="state"]


def test_local_chain_survives_restart_and_project_edits(tmp_path, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    project = create_project(tmp_path / "portable test")
    db = tmp_path / "queue.db"
    q = JobQueue(db)
    rng = random.Random(123)
    pl.DataFrame({"text":[_make_english_doc(rng,i) for i in range(25)]}).write_parquet(project / "docs.parquet")
    (project/"test.jsonl").write_text(json.dumps({"prompt":"A small","choices":["cat","sea"],"answer_idx":0})+"\n")
    (project/"sft.jsonl").write_text(json.dumps({"messages":[
        {"role":"user","content":"What is a cat?"},{"role":"assistant","content":"A small animal."}]})+"\n")
    pack = q.enqueue(project, Submission(task={"kind":"pack"}))["id"]
    train = q.enqueue(project, Submission(task={"kind":"pretrain","max_steps":2,"run_name":"test run"},depends_on=pack))["id"]
    evaluation = q.enqueue(project, Submission(task={"kind":"eval","benchmark_path":"test.jsonl"},depends_on=train))["id"]
    export = q.enqueue(project, Submission(task={"kind":"export","op":"model_card"},depends_on=train))["id"]
    sft = q.enqueue(project, Submission(task={"kind":"sft","dataset_path":"sft.jsonl","max_steps":1,"batch_size":1},depends_on=train))["id"]
    (project / "fit.yaml").write_text("invalid: no live config may be read\n")
    q.tick()
    q.tick()
    assert q.store.get(pack)["state"] == State.RUNNING
    assert q.store.get(train)["state"] == State.QUEUED
    q = JobQueue(db)
    for job_id in (pack,train,evaluation,export,sft):
        row = wait(q,job_id)
        assert states(q,job_id) == ["QUEUED","PROVISIONING","SYNCING_IN","RUNNING","SYNCING_OUT","TEARDOWN","COMPLETED"]
        folder = project / "jobs" / job_id
        spec = JobSpec.model_validate_json((folder / "job_spec.json").read_bytes())
        assert spec.job_id == job_id and str(project) not in row["spec"]
        assert spec.read_config(folder).experiment.device == "cpu"
        samples = [Telemetry.model_validate_json(line) for line in (folder / "telemetry.jsonl").read_bytes().splitlines()]
        assert samples[-1].phase == "completed"
        assert len(samples)==len([e for e in q.store.events(job_id) if e["type"]=="telemetry"])
        assert q.logs(job_id)[0]
        if job_id in (train,sft):
            assert samples[-1].step and samples[-1].loss and samples[-1].tok_per_sec
            assert samples[-1].checkpoint_uri == row["checkpoint_uri"]
            assert q.storage["local"].resolve(row["checkpoint_uri"]).is_dir()
        if job_id == train:
            assert samples[-1].val_bpb is not None
    assert (project / "exports" / export / "MODEL_CARD.md").is_file()
    assert (project / "fit.yaml").read_text().startswith("invalid:")
    assert not list((project / "jobs").rglob("*.parquet"))


def test_sqlite_admission_dependency_cancel_and_isolation(tmp_path):
    projects = [create_project(tmp_path / str(i)) for i in range(2)]
    db = tmp_path / "queue.db"
    q1, q2 = JobQueue(db),JobQueue(db)
    with sqlite3.connect(db) as connection:
        assert {"providers","jobs","job_events","storage_targets","remote_instances"} <= {
            row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    first = q1.enqueue(projects[0], Submission(task={"kind":"prep"}))["id"]
    second = q1.enqueue(projects[1], Submission(task={"kind":"tokenize"}))["id"]
    third = q1.enqueue(projects[1], Submission(task={"kind":"pack"}, depends_on=second))["id"]
    with pytest.raises(ValueError,match="same project"):
        q2.enqueue(projects[1],Submission(task={"kind":"pack"},depends_on=first))
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda q:q.store.admit(),[q1,q2]))
    assert q1.store.active_ids()==[first]
    q1.store.set_limit("local_gpu",2)
    q2.store.admit()
    assert set(q1.store.active_ids())=={first,second}
    assert q1.store.get(third)["state"] == State.QUEUED
    with pytest.raises(ValueError,match="Illegal"), q2.store.write() as conn:
        q2.store.transition(conn, first, State.COMPLETED)
    q1.store.cancel(first)
    q2.store.cancel(second)
    for _ in range(3):
        q2.tick()
    assert all(r["state"]==State.CANCELLED for r in q1.store.list_jobs())
    assert "Dependency" in q1.store.get(third)["error"]


def test_rejects_unavailable_targets_and_tampered_bundles(tmp_path):
    proj=create_project(tmp_path / "one")
    queue=JobQueue(tmp_path / "queue.db")
    with pytest.raises(ValueError,match="unavailable"):
        queue.enqueue(proj,Submission(task={"kind":"prep"},provider_id="vast_ai"))
    with pytest.raises(ValueError,match="Credential"):
        queue.enqueue(proj,Submission(task={"kind":"prep","parquet":"https://user:secret@host/x"}))
    job_id=queue.enqueue(proj,Submission(task={"kind":"tokenize"}))["id"]
    (proj / "jobs" / job_id / "fit.yaml").write_text("invalid")
    row=wait(queue,job_id,State.FAILED)
    assert "SHA-256" in row["error"]
    assert states(queue,job_id)==["QUEUED","PROVISIONING","TEARDOWN","FAILED"]


def _create_resumable_project(folder: Path, *, total_tokens: int = 64 * 80) -> Path:
    folder.mkdir()
    overrides = simple_llm_overrides("en", "cpu")
    overrides["data"]["sources"] = [{"name": "docs", "parquet_glob": "docs.parquet"}]
    overrides["data"]["tokenizer"]["vocab_size"] = 512
    overrides["data"]["packing"].update(seq_len=64, shard_tokens=1024, val_holdout_mb=0.01)
    overrides["optimizer"]["batch"].update(target_tokens_per_step=64, micro_batch_size=1)
    overrides["optimizer"]["schedule"].update(total_tokens=total_tokens, warmup_tokens=64)
    overrides["model"].update(
        d_model=128, n_layers=3, n_heads=4, n_kv_heads=2, head_dim=32, mlp_hidden_dim=256
    )
    overrides["telemetry_and_watchdog"].update(checkpoint_every_tokens=64, probe_prompts=[])
    cfg = compose("custom", "en", overrides)
    (folder / "fit.yaml").write_text(dump_yaml(cfg), encoding="utf8")
    rng = random.Random(42)
    pl.DataFrame({"text": [_make_english_doc(rng, i) for i in range(40)]}).write_parquet(
        folder / "docs.parquet"
    )
    return folder


def _wait_until(queue: JobQueue, job_id: str, predicate, *, timeout: float = 60.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        queue.tick()
        row = queue.store.get(job_id)
        if predicate(row):
            return row
        if row["state"] in TERMINAL:
            log = Path(row["project"]) / "jobs" / job_id / "stdout.log"
            pytest.fail(
                f"Job {job_id} terminated early as {row['state']}: {row['error']}\n"
                f"{log.read_text('utf8')[-2500:] if log.exists() else ''}"
            )
        time.sleep(0.02)
    pytest.fail(f"Timed out waiting for predicate on {job_id}: {queue.store.get(job_id)}")


def test_pretrain_graceful_cancel_and_checkpoint_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    project = _create_resumable_project(tmp_path / "graceful_resume", total_tokens=64 * 80)
    queue = JobQueue(tmp_path / "queue.db")
    try:
        pack_id = queue.enqueue(project, Submission(task={"kind": "pack"}))["id"]
        wait(queue, pack_id)
        train_id = queue.enqueue(
            project, Submission(task={"kind": "pretrain", "max_steps": 40}, depends_on=pack_id)
        )["id"]
        running = _wait_until(
            queue,
            train_id,
            lambda r: r["state"] == State.RUNNING
            and r["telemetry"]
            and (json.loads(r["telemetry"]).get("step") or 0) >= 1,
        )
        assert running["state"] == State.RUNNING
        queue.cancel(train_id)
        cancelled = wait(queue, train_id, State.CANCELLED)
        assert states(queue, train_id) == [
            "QUEUED",
            "PROVISIONING",
            "SYNCING_IN",
            "RUNNING",
            "SYNCING_OUT",
            "TEARDOWN",
            "CANCELLED",
        ]
        assert cancelled["checkpoint_uri"]
        ckpt_dir = queue.storage["local"].resolve(cancelled["checkpoint_uri"])
        assert (ckpt_dir / "trainer_state.json").is_file()
        paused_step = json.loads((ckpt_dir / "trainer_state.json").read_text("utf8"))["step"]
        assert paused_step >= 1

        orig_run_id = json.loads(cancelled["spec"])["task"]["run_id"]
        resumed = queue.resume(train_id)
        assert resumed["resumed_from"] == train_id
        assert json.loads(resumed["spec"])["task"]["run_id"] != orig_run_id
        done = wait(queue, resumed["id"], State.COMPLETED)
        final_step = json.loads(done["telemetry"])["step"]
        assert final_step > paused_step
    finally:
        queue.terminate_project_jobs(project)


def test_preempted_pretrain_recovers_checkpoint_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    project = _create_resumable_project(tmp_path / "preempt_resume", total_tokens=64 * 120)
    queue = JobQueue(tmp_path / "queue.db")
    try:
        pack_id = queue.enqueue(project, Submission(task={"kind": "pack"}))["id"]
        wait(queue, pack_id)
        train_id = queue.enqueue(
            project, Submission(task={"kind": "pretrain", "max_steps": 40}, depends_on=pack_id)
        )["id"]
        running = _wait_until(
            queue,
            train_id,
            lambda r: r["state"] == State.RUNNING
            and bool(json.loads(r["handle"]).get("pid"))
            and (project / "jobs" / train_id / "checkpoint.json").is_file(),
        )
        terminate_pid(int(json.loads(running["handle"])["pid"]))
        preempted = wait(queue, train_id, State.PREEMPTED)
        assert preempted["checkpoint_uri"]
        ckpt_dir = queue.storage["local"].resolve(preempted["checkpoint_uri"])
        assert (ckpt_dir / "trainer_state.json").is_file()

        resumed = queue.resume(train_id)
        assert resumed["resumed_from"] == train_id
        resumed_done = wait(queue, resumed["id"], State.COMPLETED)
        assert resumed_done["checkpoint_uri"]

        forced_id = queue.enqueue(
            project, Submission(task={"kind": "pretrain", "max_steps": 40}, depends_on=pack_id)
        )["id"]
        _wait_until(
            queue,
            forced_id,
            lambda r: r["state"] == State.RUNNING and bool(json.loads(r["handle"]).get("pid")),
        )
        queue.cancel(forced_id, force=True)
        forced_done = wait(queue, forced_id, State.CANCELLED)
        assert forced_done["state"] == State.CANCELLED
    finally:
        queue.terminate_project_jobs(project)


class _FakeProvider:
    def __init__(self, *, mode: str, ckpt_uri: str):
        self.mode = mode
        self.ckpt_uri = ckpt_uri
        self.cancel_calls = 0
        self.cancelled_jobs: set[str] = set()
        self.polls = 0

    def validate_auth(self) -> None:
        pass

    def get_quota_or_balance(self) -> dict:
        return {"metered": True, "balance": 10.0}

    def list_hardware_options(self) -> list[dict]:
        return [{"device": "fake:0", "available": True}]

    def estimate_cost(self, execution) -> Estimate:
        return Estimate(transfer_bytes=128, vram_fits=True, hourly_rate=1.0, unit="USD", total=1.0)

    def provision(self, execution) -> dict:
        return {"instance": execution.spec.job_id}

    def sync_in(self, execution, storage) -> None:
        pass

    def start_job(self, execution) -> dict:
        return {**execution.handle, "started": True}

    def poll_telemetry(self, execution, cursor: int) -> Poll:
        self.polls += 1
        jid = execution.spec.job_id
        if jid in self.cancelled_jobs:
            return Poll(State.CANCELLED, [], cursor)
        if self.mode == "complete":
            sample = Telemetry(job_id=jid, ts=time.time(), phase="completed", step=2, progress_pct=100.0)
            return Poll(State.COMPLETED, [sample], cursor + 1)
        sample = Telemetry(job_id=jid, ts=time.time(), phase="train", step=1, progress_pct=10.0)
        return Poll(None, [sample], cursor + 1)

    def stream_logs(self, execution, cursor: int):
        return [], cursor

    def sync_out(self, execution, storage) -> str | None:
        return self.ckpt_uri

    def request_cancel(self, execution, *, force: bool = False) -> None:
        self.cancel_calls += 1
        self.cancelled_jobs.add(execution.spec.job_id)

    def cancel_and_teardown(self, execution, outcome: State, *, force: bool = False) -> None:
        pass


def test_runtime_idle_limits_and_cross_provider_resume(tmp_path):
    project = create_project(tmp_path / "limits_proj")
    ckpt_dir = project / "checkpoints" / "ckpt_0"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "trainer_state.json").write_text(json.dumps({"step": 1}), encoding="utf8")
    ckpt_uri = ckpt_dir.resolve().as_uri()

    queue = JobQueue(tmp_path / "queue.db")
    fake_a = _FakeProvider(mode="hang", ckpt_uri=ckpt_uri)
    fake_b = _FakeProvider(mode="complete", ckpt_uri=ckpt_uri)
    queue.providers["fake_a"] = fake_a
    queue.providers["fake_b"] = fake_b
    with queue.store.write() as db:
        db.execute("INSERT INTO providers VALUES ('fake_a', 'fake', 2)")
        db.execute("INSERT INTO providers VALUES ('fake_b', 'fake', 2)")

    rt_job = queue.enqueue(
        project,
        Submission(
            task={
                "kind": "pretrain",
                "max_steps": 5,
                "pack_dir": "pack",
                "tokenizer_path": "tok/tokenizer.json",
            },
            provider_id="fake_a",
            limits=Limits(max_runtime_minutes=0.0001),
        ),
    )["id"]
    _wait_until(queue, rt_job, lambda r: r["state"] == State.RUNNING)
    time.sleep(0.05)
    rt_done = wait(queue, rt_job, State.CANCELLED)
    assert rt_done["error"] == "Runtime limit reached"
    assert rt_done["checkpoint_uri"] == ckpt_uri
    assert fake_a.cancel_calls >= 1

    idle_job = queue.enqueue(
        project,
        Submission(
            task={
                "kind": "pretrain",
                "max_steps": 5,
                "pack_dir": "pack",
                "tokenizer_path": "tok/tokenizer.json",
            },
            provider_id="fake_a",
            limits=Limits(idle_timeout_minutes=0.0001),
        ),
    )["id"]
    _wait_until(queue, idle_job, lambda r: r["state"] == State.RUNNING)
    time.sleep(0.05)
    idle_done = wait(queue, idle_job, State.CANCELLED)
    assert idle_done["error"] == "Idle limit reached"
    assert idle_done["checkpoint_uri"] == ckpt_uri

    resumed = queue.resume(idle_job, provider_id="fake_b")
    assert resumed["provider_id"] == "fake_b"
    assert resumed["resumed_from"] == idle_job
    resumed_done = wait(queue, resumed["id"], State.COMPLETED)
    assert resumed_done["state"] == State.COMPLETED


def test_studio_queue_api_ws_restart_and_auth(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    projects_root = tmp_path / "projects"
    app = create_app(projects_root=projects_root)
    with TestClient(app) as client:
        overrides = simple_llm_overrides("en", "cpu")
        overrides["data"]["sources"] = [{"name": "docs", "parquet_glob": "docs.parquet"}]
        overrides["data"]["tokenizer"]["vocab_size"] = 512
        overrides["data"]["packing"].update(seq_len=64, shard_tokens=1024, val_holdout_mb=0.01)
        overrides["optimizer"]["batch"].update(target_tokens_per_step=64, micro_batch_size=1)
        overrides["model"].update(
            d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16, mlp_hidden_dim=128
        )
        overrides["telemetry_and_watchdog"].update(checkpoint_every_tokens=128, probe_prompts=[])
        proj_res = client.post(
            "/api/projects",
            json={
                "name": "queue_api_proj",
                "model_preset": "custom",
                "language_preset": "en",
                "overrides": overrides,
            },
        )
        assert proj_res.status_code == 200
        proj_dir = Path(proj_res.json()["project_dir"])
        rng = random.Random(7)
        pl.DataFrame({"text": [_make_english_doc(rng, i) for i in range(25)]}).write_parquet(
            proj_dir / "docs.parquet"
        )

        prov_res = client.get("/api/queue/providers")
        assert prov_res.status_code == 200
        prov_body = prov_res.json()
        local_prov = next(p for p in prov_body["providers"] if p["id"] == "local_gpu")
        assert local_prov["registered"] is True
        assert local_prov["quota"] == {"metered": False}
        assert any(s["id"] == "local" and s["registered"] for s in prov_body["storage_targets"])

        hw_res = client.get("/api/queue/providers/local_gpu/hardware")
        assert hw_res.status_code == 200
        assert any(d["device"] == "cpu" for d in hw_res.json()["hardware"])

        patch_res = client.patch("/api/queue/providers/local_gpu", json={"max_concurrent": 2})
        assert patch_res.status_code == 200
        assert patch_res.json()["provider"]["max_concurrent"] == 2
        assert (
            client.patch("/api/queue/providers/local_gpu", json={"max_concurrent": 1}).status_code
            == 200
        )

        pre_res = client.post("/api/queue/preflight", json={"task": {"kind": "pack"}})
        assert pre_res.status_code == 200
        assert pre_res.json()["estimate"]["hourly_rate"] == 0
        assert pre_res.json()["estimate"]["unit"] == "USD"
        assert pre_res.json()["estimate"]["total"] == 0
        assert client.get("/api/queue/jobs").json()["jobs"] == []
        assert not (proj_dir / "jobs").exists()

        with client.websocket_connect("/ws/stream") as ws:
            pack_job = client.post("/api/queue/jobs", json={"task": {"kind": "pack"}})
            assert pack_job.status_code == 200
            pack_id = pack_job.json()["job"]["id"]
            train_job = client.post(
                "/api/queue/jobs",
                json={
                    "task": {"kind": "pretrain", "max_steps": 2},
                    "depends_on": pack_id,
                },
            )
            assert train_job.status_code == 200
            train_id = train_job.json()["job"]["id"]

            saw_queue_ws = False
            for _ in range(25):
                msg = ws.receive_json()
                if msg.get("channel") == "queue":
                    saw_queue_ws = True
                    break
            assert saw_queue_ws

            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                jobs = {j["id"]: j for j in client.get("/api/queue/jobs").json()["jobs"]}
                if (
                    jobs[pack_id]["state"] in TERMINAL
                    and jobs[train_id]["state"] in TERMINAL
                ):
                    break
                time.sleep(0.15)
            jobs = {j["id"]: j for j in client.get("/api/queue/jobs").json()["jobs"]}
            assert jobs[pack_id]["state"] == State.COMPLETED, jobs[pack_id]
            assert jobs[train_id]["state"] == State.COMPLETED, jobs[train_id]

        detail = client.get(f"/api/queue/jobs/{train_id}")
        assert detail.status_code == 200
        job_data = detail.json()["job"]
        assert "lease" not in job_data and "lease_until" not in job_data
        assert isinstance(job_data["spec"], dict)
        assert isinstance(job_data["limits"], dict)
        assert isinstance(job_data["telemetry"], dict)
        assert len(detail.json()["events"]) >= 1

        ev_res = client.get(f"/api/queue/jobs/{train_id}/events")
        assert ev_res.status_code == 200
        assert len(ev_res.json()["events"]) >= 1

        log_res = client.get(f"/api/queue/jobs/{train_id}/logs")
        assert log_res.status_code == 200
        assert len(log_res.json()["logs"]) >= 1

    # Simulate Studio restart and confirm queue rows survive in SQLite.
    app2 = create_app(projects_root=projects_root)
    with TestClient(app2) as client2:
        persisted = client2.get("/api/queue/jobs", params={"all_projects": "true"})
        assert persisted.status_code == 200
        ids = {j["id"] for j in persisted.json()["jobs"]}
        assert {pack_id, train_id} <= ids

    # Verify headless bearer auth protects /api/queue/*.
    token = "fit_test_token_1234567890"
    headless = build_headless_app(
        projects_root=tmp_path / "headless",
        require_auth=True,
        token=token,
    )
    with TestClient(headless) as hclient:
        assert hclient.get("/api/queue/jobs").status_code == 401
        ok = hclient.get("/api/queue/jobs", headers={"Authorization": f"Bearer {token}"})
        assert ok.status_code == 200

