"""Mocked tests for secrets vault, Phase 2 storage sync, Vast.ai, Colab, SSH, auto-provisioning, and orphans."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from fit.config.composer import compose, dump_yaml
from fit.orchestration.colab import GoogleColabProvider
from fit.orchestration.providers import Execution
from fit.orchestration.queue import JobQueue
from fit.orchestration.secrets import SecretsStore
from fit.orchestration.spec import Limits, State, Submission, freeze
from fit.orchestration.ssh_provider import GenericSSHProvider
from fit.orchestration.storage_sync import (
    HFHubStorage,
    S3CompatibleStorage,
    build_artifact_manifest,
    diff_manifests,
)
from fit.orchestration.vast import VastAIProvider, VastClient
from fit.server.app import create_app
from fit.server.nodes import NodeRegistry
from fit.server.routes.config import simple_llm_overrides


def _make_project(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    overrides = simple_llm_overrides("en", "cpu")
    overrides["data"]["sources"] = [{"name": "docs", "parquet_glob": "docs.parquet"}]
    overrides["data"]["tokenizer"]["vocab_size"] = 512
    overrides["data"]["packing"].update(seq_len=64, shard_tokens=1024, val_holdout_mb=0.01)
    overrides["optimizer"]["batch"].update(target_tokens_per_step=64, micro_batch_size=1)
    overrides["model"].update(d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16, mlp_hidden_dim=128)
    overrides["telemetry_and_watchdog"].update(checkpoint_every_tokens=128, probe_prompts=[])
    cfg = compose("custom", "en", overrides)
    (folder / "fit.yaml").write_text(dump_yaml(cfg), encoding="utf8")
    return folder


def test_secrets_store_encryption_mask_and_bundle_isolation(tmp_path: Path):
    vault = SecretsStore(tmp_path)
    secret_val = "vast_super_secret_token_987654"
    vault.set_scope("provider:vast_ai", {"api_key": secret_val})
    assert vault.has_scope("provider:vast_ai")
    assert vault.get_secret("provider:vast_ai", "api_key") == secret_val
    summary = vault.masked_summary("provider:vast_ai")
    assert secret_val not in json.dumps(summary)
    assert summary["api_key"].endswith("7654")
    assert secret_val in vault.all_values()
    assert vault.enc_path.is_file()
    assert secret_val not in vault.enc_path.read_text(encoding="latin-1")

    proj = _make_project(tmp_path / "proj")
    queue = JobQueue(tmp_path / "queue.db")
    queue.secrets.set_scope("provider:vast_ai", {"api_key": secret_val})
    with pytest.raises(ValueError, match="credentials"):
        queue.enqueue(
            proj,
            Submission(task={"kind": "prep"}, target_options={"api_key": secret_val}),
        )


def test_storage_manifest_delta_sync_hf_and_s3(tmp_path: Path):
    data_dir = tmp_path / "pack"
    data_dir.mkdir()
    (data_dir / "shard_0.bin").write_bytes(b"hello-shard-0")
    (data_dir / "shard_1.bin").write_bytes(b"hello-shard-1")
    m1 = build_artifact_manifest(data_dir)
    to_send, skipped = diff_manifests(m1, None)
    assert len(to_send) == 2 and skipped == []
    to_send2, skipped2 = diff_manifests(m1, m1)
    assert to_send2 == [] and len(skipped2) == 2

    # Mock HFHubStorage delta sync: second sync skips both existing files.
    uploaded: list[str] = []
    remote_files: dict[str, bytes] = {}

    class FakeHfApi:
        def dataset_info(self, repo_id):
            return SimpleNamespace(private=True)

        def file_exists(self, repo_id, filename, repo_type="dataset"):
            return filename in remote_files

        def hf_hub_download(self, repo_id, filename, repo_type="dataset", local_dir=""):
            out = Path(local_dir) / filename
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(remote_files[filename])
            return str(out)

        def upload_file(self, *, repo_id, repo_type, path_in_repo, path_or_fileobj, commit_message):
            uploaded.append(path_in_repo)
            raw = path_or_fileobj if isinstance(path_or_fileobj, (bytes, bytearray)) else Path(path_or_fileobj).read_bytes()
            remote_files[path_in_repo] = bytes(raw)

    proj = _make_project(tmp_path / "proj_hf")
    (proj / "pack").mkdir()
    (proj / "pack" / "shard_0.bin").write_bytes(b"abc")
    (proj / "tok").mkdir()
    (proj / "tok" / "tokenizer.json").write_text("{}", encoding="utf8")
    folder = proj / "jobs" / "job_hf1"
    spec = freeze(
        proj,
        folder,
        Submission(task={"kind": "pretrain", "pack_dir": "pack", "tokenizer_path": "tok/tokenizer.json"}).task,
    )
    execution = Execution(proj, spec, Limits(), {})
    events: list[dict] = []
    hf = HFHubStorage(
        "hf_main",
        "hf://owner/repo/fit",
        secrets=SecretsStore(tmp_path),
        api=FakeHfApi(),
        emit_sync=events.append,
    )
    hf.validate_auth()
    hf.sync_in(execution)
    first_uploads = len(uploaded)
    assert first_uploads >= 4  # 2 files + 2 manifests
    assert events and events[-1]["bytes_done"] >= 0

    uploaded.clear()
    hf.sync_in(execution)
    # Only manifests re-uploaded; actual data files skipped via SHA-256!
    assert all(p.endswith("artifact_manifest.json") for p in uploaded)

    # Mock S3CompatibleStorage via httpx.MockTransport
    s3_store: dict[str, bytes] = {}

    def s3_handler(req: httpx.Request) -> httpx.Response:
        if req.method == "HEAD":
            return httpx.Response(200)
        if req.method == "PUT":
            s3_store[req.url.path] = req.content
            return httpx.Response(200)
        if req.method == "GET":
            if req.url.path in s3_store:
                return httpx.Response(200, content=s3_store[req.url.path])
            return httpx.Response(404)
        return httpx.Response(405)

    secrets = SecretsStore(tmp_path)
    secrets.set_scope("storage:r2_main", {"access_key_id": "AKIA", "secret_access_key": "SECRET"})
    s3 = S3CompatibleStorage(
        "r2_main",
        "r2://mybucket/prefix",
        secrets=secrets,
        config={"endpoint_url": "https://r2.example.test", "region": "auto"},
        http_client=httpx.Client(transport=httpx.MockTransport(s3_handler)),
    )
    s3.validate_auth()
    s3.sync_in(execution)
    assert any(k.endswith("shard_0.bin") for k in s3_store)


def test_vast_provider_lifecycle_volumes_budget_and_orphan_sweep(tmp_path: Path):
    seen_urls: list[tuple[str, str]] = []
    live_instances: dict[int, dict] = {}
    volumes: dict[int, dict] = {}
    next_id = {"inst": 100, "vol": 50}

    def handler(req: httpx.Request) -> httpx.Response:
        seen_urls.append((req.method, str(req.url)))
        assert req.url.path.endswith("/"), f"Missing trailing slash: {req.url}"
        path = req.url.path
        if req.method == "GET" and path == "/api/v0/users/current/":
            return httpx.Response(200, json={"id": 1, "email": "dev@example.com", "balance": 25.0, "credit": 25.0})
        if req.method == "POST" and path == "/api/v0/bundles/":
            return httpx.Response(
                200,
                json={
                    "offers": [
                        {
                            "id": 777,
                            "gpu_name": "RTX 4090",
                            "num_gpus": 1,
                            "gpu_ram": 24576,
                            "cpu_cores_effective": 8,
                            "cpu_ram": 32768,
                            "disk_space": 80,
                            "dph_total": 0.45,
                            "reliability2": 0.99,
                            "verified": True,
                        }
                    ]
                },
            )
        if req.method == "GET" and path == "/api/v1/instances/":
            return httpx.Response(200, json={"instances": list(live_instances.values())})
        if req.method == "PUT" and path.startswith("/api/v0/asks/"):
            iid = next_id["inst"]
            next_id["inst"] += 1
            body = json.loads(req.content)
            live_instances[iid] = {
                "id": iid,
                "label": body.get("label", ""),
                "actual_status": "running",
                "gpu_name": "RTX 4090",
                "num_gpus": 1,
                "disk_space": body.get("disk", 40),
                "public_ipaddr": "198.51.100.10",
                "ports": {"22/tcp": [{"HostPort": "22022"}]},
                "dph_total": 0.45,
            }
            return httpx.Response(200, json={"new_contract": iid})
        if req.method == "DELETE" and path.startswith("/api/v0/instances/"):
            iid = int(path.rstrip("/").split("/")[-1])
            live_instances.pop(iid, None)
            return httpx.Response(200, json={"success": True})
        if req.method == "GET" and path == "/api/v0/volumes/":
            return httpx.Response(200, json={"volumes": list(volumes.values())})
        if req.method == "PUT" and path == "/api/v0/volumes/":
            vid = next_id["vol"]
            next_id["vol"] += 1
            body = json.loads(req.content)
            volumes[vid] = {"id": vid, "name": body.get("name", ""), "size": body["size"], "status": "ready"}
            return httpx.Response(200, json=volumes[vid])
        if req.method == "DELETE" and path.startswith("/api/v0/volumes/"):
            vid = int(path.rstrip("/").split("/")[-1])
            volumes.pop(vid, None)
            return httpx.Response(200, json={"success": True})
        return httpx.Response(404, json={"detail": path})

    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    queue = JobQueue(tmp_path / "queue.db")
    queue.secrets.set_scope("provider:vast_ai", {"api_key": "vast_test_key_123456"})

    def fake_ssh(host, port, command, **kwargs):
        if "telemetry.jsonl" in command:
            sample = {
                "job_id": "job_test",
                "ts": time.time(),
                "phase": "train",
                "step": 1,
                "loss": 1.2,
                "tok_per_sec": 100.0,
            }
            return subprocess.CompletedProcess([], 0, stdout=json.dumps({"rows": [sample], "cursor": 1, "done": False, "status": None}), stderr="")
        return subprocess.CompletedProcess([], 0, stdout="", stderr="")

    vast = VastAIProvider(
        queue.secrets,
        client_factory=lambda key: VastClient(key, client=mock_http),
        ssh_runner=fake_ssh,
        record_instance=queue.store.upsert_remote_instance,
        mark_verified=queue.store.mark_remote_instance_verified,
    )
    queue.providers["vast_ai"] = vast

    # Persistent volume CRUD
    vol = vast.client().create_volume(size_gb=60, name="corpus-vol")
    assert len(vast.client().list_volumes()) == 1
    vast.client().delete_volume(vol["id"])
    assert vast.client().list_volumes() == []

    # Enqueue & run job with keep_alive_on_failure=False -> teardown destroys instance
    proj = _make_project(tmp_path / "proj_vast")
    (proj / "pack").mkdir()
    (proj / "tok").mkdir()
    (proj / "tok" / "tokenizer.json").write_text("{}", encoding="utf8")
    job_id = queue.enqueue(
        proj,
        Submission(
            task={"kind": "pretrain", "pack_dir": "pack", "tokenizer_path": "tok/tokenizer.json"},
            provider_id="vast_ai",
            limits=Limits(max_budget_usd=0.00001),
            target_options={"disk_gb": 50},
        ),
    )["id"]
    for _ in range(10):
        queue.tick()
        st = queue.store.get(job_id)["state"]
        if st == State.RUNNING:
            break
    assert queue.store.get(job_id)["state"] == State.RUNNING
    assert len(live_instances) == 1

    # Budget kill switch triggers cancel -> teardown destroys instance and verifies none remain
    time.sleep(0.1)
    queue.tick()
    assert queue.store.get(job_id)["error"] == "Budget limit reached"

    # Simulate remote instance going away during teardown/poll
    live_instances.clear()
    # Add an unrelated orphan instance to test orphan detection & sweep
    live_instances[999] = {
        "id": 999,
        "label": "fit:stale",
        "actual_status": "running",
        "gpu_name": "A100",
        "num_gpus": 1,
        "dph_total": 1.5,
    }
    orphans = queue.detect_orphans()
    assert any(o["instance_id"] == "999" for o in orphans)
    sweep = queue.sweep_orphans("vast_ai")
    assert any(o["instance_id"] == "999" for o in sweep["destroyed"])
    assert 999 not in live_instances
    assert all(url.split("?")[0].endswith("/") for _, url in seen_urls)


def test_colab_launcher_fallback_and_ssh_and_auto_provider(tmp_path: Path):
    proj = _make_project(tmp_path / "proj_colab")
    (proj / "pack").mkdir()
    (proj / "tok").mkdir()
    (proj / "tok" / "tokenizer.json").write_text("{}", encoding="utf8")

    # Colab launcher mode (no colab binary)
    app = create_app(projects_root=tmp_path / "projects")
    with TestClient(app) as client:
        sel = client.post("/api/projects/select", json={"path": str(proj)})
        assert sel.status_code == 200
        # Enqueue job 1 on google_colab (Launcher mode stays active until cancelled)
        enq1 = client.post(
            "/api/queue/jobs",
            json={
                "task": {"kind": "tokenize", "streaming": True},
                "provider_id": "google_colab",
            },
        )
        assert enq1.status_code == 200
        job1 = enq1.json()["job"]["id"]
        nb = client.get(f"/api/queue/jobs/{job1}/colab-notebook")
        assert nb.status_code == 200
        assert nb.json()["nbformat"] == 4
        assert "cells" in nb.json()

        # Enqueue job 2 depending on job 1 so it stays QUEUED deterministically, then reassign
        enq2 = client.post(
            "/api/queue/jobs",
            json={
                "task": {"kind": "tokenize", "streaming": True},
                "provider_id": "auto",
                "depends_on": job1,
            },
        )
        assert enq2.status_code == 200
        job2 = enq2.json()["job"]["id"]
        patch = client.patch(f"/api/queue/jobs/{job2}", json={"provider_id": "google_colab"})
        assert patch.status_code == 200
        assert patch.json()["job"]["provider_id"] == "google_colab"

        # Cancel job 1 cleanly before shutting down
        client.post(f"/api/queue/jobs/{job1}/cancel", json={"force": True})

        # Verify mocked CLI mode for Colab
        colab_cli = GoogleColabProvider(
            which_fn=lambda name: "/usr/bin/colab" if name == "colab" else None,
            cli_runner=lambda args, **kw: subprocess.CompletedProcess(args, 0, stdout="120.5 compute units 2.1 CU/h", stderr=""),
        )
        quota = colab_cli.get_quota_or_balance()
        assert quota["mode"] == "cli" and quota["balance"] == 120.5

        # GenericSSHProvider integrates with NodeRegistry
        reg = NodeRegistry(tmp_path / "nodes.json")
        reg.add_node(name="labbox", url="https://lab.example.test:8420", token="tok_abc")
        ssh_prov = GenericSSHProvider(nodes=reg)
        assert ssh_prov.is_available()
        assert ssh_prov.list_hardware_options()[0]["name"] == "labbox"
