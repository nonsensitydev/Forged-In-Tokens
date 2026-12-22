import os
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from fit.hybrid.activity import register, track
from fit.server.hybrid_activity import activity_rows
from fit.server.routes.hybrid import router


def test_concurrent_cli_activity_without_selected_project(tmp_path, monkeypatch):
    monkeypatch.setenv("FIT_HYBRID_ROOT", str(tmp_path))
    app = FastAPI()
    app.include_router(router)
    smoke = tmp_path / "smoke"
    bulk = tmp_path / "bulk"
    smoke.mkdir()
    bulk.mkdir()
    (smoke / "plan.json").write_text('{"batch":8,"steps":3072}')
    (smoke / "metrics.jsonl").write_bytes(
        b'{"tokens":16384,"step":1,"loss":8.1,"mean_tps":4096}\n{"tokens":'
    )
    (bulk / "progress.json").write_text(
        '{"tokens":{"train":8192,"cooldown":4096},"stats":{"accepted":10}}'
    )
    with TestClient(app) as client:

        def jobs():
            res = client.get("/api/hybrid/activity")
            assert res.status_code == 200
            return res.json()["jobs"]

        assert jobs() == []
        with track(smoke, "smoke", "cuda:0"), track(bulk, "pack", "cpu"):
            training, packing = jobs()
            assert training["current"] == 16384 and training["total"] == 50331648
            assert training["step"] == 1 and training["loss"] == 8.1
            assert training["eta"] == 12284 and training["device"] == "cuda:0"
            assert packing["current"] == 12288 and packing["docs"] == 10
            assert training["state"] == packing["state"] == "running"
            assert "pid" not in training and "folder" not in training
        assert [j["state"] for j in jobs()] == ["paused", "completed"]


def test_progress_timeout_and_exit(tmp_path, monkeypatch):
    started = time.time() - 400
    register(tmp_path / "smoke", "smoke", pid=os.getpid(), started=started)
    register(tmp_path / "bulk", "pack", pid=os.getpid(), started=started)
    assert [r["state"] for r in activity_rows(tmp_path)] == ["stale", "running"]
    monkeypatch.setattr("fit.server.hybrid_activity.is_pid_alive", lambda _: False)
    assert [r["state"] for r in activity_rows(tmp_path)] == ["interrupted", "interrupted"]
    (tmp_path / "smoke").mkdir()
    (tmp_path / "smoke/gate.json").write_text('{"passed":true}')
    assert activity_rows(tmp_path)[0]["state"] == "completed"
    (tmp_path / ".activity/pack.json").write_text("{")
    assert len(activity_rows(tmp_path)) == 1


def test_activity_failure_and_expiry(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError), track(tmp_path / "demo", "eval"):
        raise RuntimeError("failed")
    assert activity_rows(tmp_path)[0]["state"] == "failed"
    with track(tmp_path / "demo", "eval"):
        pass
    assert activity_rows(tmp_path)[0]["state"] == "completed"
    future = time.time() + 90
    monkeypatch.setattr("fit.server.hybrid_activity.time.time", lambda: future)
    assert not activity_rows(tmp_path)
