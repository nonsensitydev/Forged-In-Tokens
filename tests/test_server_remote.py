"""Loopback integration tests for FIT headless server, security guards, proxying, and clustering."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi import APIRouter, FastAPI, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from fit.server.app import create_app
from fit.server.headless import build_headless_app, resolve_headless_token
from fit.server.security import ServerSecurityConfig, generate_token, redact_secrets


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_future_routes(label: str) -> APIRouter:
    """Simulate future posttrain and conversation HTTP + WebSocket routes wired into app.py."""
    router = APIRouter()

    @router.get("/api/posttrain/status")
    def posttrain_status() -> dict[str, Any]:
        return {"ok": True, "server": label, "feature": "posttrain"}

    @router.get("/api/conversation/status")
    def conversation_status() -> dict[str, Any]:
        return {"ok": True, "server": label, "feature": "conversation"}

    @router.websocket("/ws/conversation")
    async def ws_conversation(ws: WebSocket) -> None:
        await ws.accept()
        await ws.send_json({"channel": "conversation", "server": label, "ready": True})
        try:
            msg = await ws.receive_text()
            await ws.send_json({"channel": "conversation", "server": label, "echo": msg})
        except WebSocketDisconnect:
            pass

    return router


class _LoopbackServer:
    """Run a FastAPI app on 127.0.0.1:<port> in a background thread for real socket tests."""

    def __init__(self, app: FastAPI, *, port: int | None = None) -> None:
        self.port = port or _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self._config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=self.port,
            log_level="warning",
            access_log=False,
        )
        self._server = uvicorn.Server(self._config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def start(self, timeout_s: float = 10.0) -> None:
        self._thread.start()
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._server.started:
                return
            time.sleep(0.05)
        raise TimeoutError(f"Loopback server at {self.url} failed to start within {timeout_s}s")

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=10.0)


def _wait_remote_job(
    base_url: str,
    token: str,
    job_id: str,
    *,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {token}"}
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = httpx.get(f"{base_url}/api/jobs", headers=headers, timeout=10.0)
        assert resp.status_code == 200, resp.text
        for job in resp.json().get("jobs", []):
            if job.get("job_id") == job_id and job.get("status") in (
                "completed",
                "failed",
                "cancelled",
                "crashed",
                "paused",
            ):
                return job
        time.sleep(0.25)
    raise TimeoutError(f"Remote job {job_id} on {base_url} did not finish within {timeout_s}s")


def test_headless_auth_dns_rebinding_origin_fs_and_ws_security(tmp_path: Path) -> None:
    token = generate_token(24)
    allowed_dir = tmp_path / "allowed_root"
    outside_dir = tmp_path / "outside_root"
    allowed_dir.mkdir()
    outside_dir.mkdir()

    app = build_headless_app(
        host="127.0.0.1",
        name="Secure Headless Node",
        projects_root=tmp_path / "projects",
        token=token,
        require_auth=True,
        serve_ui=False,
        allow_fs_browse=True,
        fs_root=allowed_dir,
    )
    app.include_router(_make_future_routes("headless_sec"))
    auth_headers = {"Authorization": f"Bearer {token}"}

    with TestClient(app) as client:
        # 1. Auth status endpoint exposes zero sensitive details when unauthenticated
        st = client.get("/api/server/auth/status")
        assert st.status_code == 200
        assert st.json() == {"auth_required": True, "authenticated": False, "mode": "headless"}

        # 2. All API routes (including fs, server health, and future posttrain/conversation) reject unauthenticated calls
        for path in (
            "/api/projects",
            "/api/hardware",
            "/api/fs/roots",
            "/api/fs/browse",
            "/api/server/info",
            "/api/server/health",
            "/api/posttrain/status",
            "/api/conversation/status",
        ):
            r_unauth = client.get(path)
            assert r_unauth.status_code == 401, f"{path} should require auth"
            assert "bearer" in r_unauth.headers.get("www-authenticate", "").lower()
            assert token not in r_unauth.text

            r_bad = client.get(path, headers={"Authorization": "Bearer wrong-token-value"})
            assert r_bad.status_code == 401, f"{path} should reject invalid bearer token"
            assert token not in r_bad.text

        # 3. Secrets in URL query parameters are strictly rejected even if valid
        r_query_secret = client.get(f"/api/server/health?token={token}")
        assert r_query_secret.status_code == 400
        assert r_query_secret.json()["error"] == "SecretInUrlForbidden"
        assert token not in r_query_secret.text

        # 4. Valid Authorization: Bearer succeeds on all routes and never echoes raw token
        r_health = client.get("/api/server/health", headers=auth_headers)
        assert r_health.status_code == 200
        health_body = r_health.json()
        assert health_body["ok"] is True
        assert health_body["server_name"] == "Secure Headless Node"
        assert health_body["capabilities"]["distributed_gradient_sync"] is False
        assert token not in r_health.text
        assert r_health.headers.get("x-content-type-options") == "nosniff"
        assert r_health.headers.get("x-frame-options") == "DENY"
        assert "no-store" in r_health.headers.get("cache-control", "").lower()

        assert client.get("/api/posttrain/status", headers=auth_headers).status_code == 200
        assert client.get("/api/conversation/status", headers=auth_headers).status_code == 200

        # 5. DNS rebinding protection blocks untrusted Host headers
        r_rebind = client.get(
            "/api/server/health",
            headers={**auth_headers, "Host": "evil-rebind.example:8420"},
        )
        assert r_rebind.status_code == 403
        assert r_rebind.json()["error"] == "ForbiddenHost"

        # 6. Cross-origin CSRF protection blocks untrusted Origin headers
        r_csrf = client.get(
            "/api/server/health",
            headers={**auth_headers, "Origin": "https://attacker.example"},
        )
        assert r_csrf.status_code == 403
        assert r_csrf.json()["error"] == "ForbiddenOrigin"

        r_null_origin = client.post(
            "/api/projects",
            json={"name": "nope"},
            headers={**auth_headers, "Origin": "null"},
        )
        assert r_null_origin.status_code == 403

        # 7. Optional fs_root confinement allows paths inside fs_root and blocks outside paths
        r_fs_ok = client.get(
            "/api/fs/browse",
            params={"path": str(allowed_dir)},
            headers=auth_headers,
        )
        assert r_fs_ok.status_code == 200
        r_fs_out = client.get(
            "/api/fs/browse",
            params={"path": str(outside_dir)},
            headers=auth_headers,
        )
        assert r_fs_out.status_code == 403
        assert r_fs_out.json()["error"] == "FilesystemRestricted"

        # 8. WebSocket auth + Origin + no-URL-secret checks
        with pytest.raises(Exception), client.websocket_connect("/ws/stream"):  # noqa: B017
            pass

        with (
            pytest.raises(Exception),  # noqa: B017
            client.websocket_connect(f"/ws/stream?token={token}"),
        ):
            pass

        with (
            pytest.raises(Exception),  # noqa: B017
            client.websocket_connect(
                "/ws/stream",
                headers={**auth_headers, "Origin": "https://evil.example"},
            ),
        ):
            pass

        with client.websocket_connect("/ws/stream", headers=auth_headers) as ws:
            msg = ws.receive_json()
            assert msg["channel"] == "hw"

        # 9. HttpOnly SameSite=Strict session cookie flow (no localStorage needed)
        bad_sess = client.post("/api/server/auth/session", json={"token": "not-the-token"})
        assert bad_sess.status_code == 401

        good_sess = client.post("/api/server/auth/session", json={"token": token})
        assert good_sess.status_code == 200
        set_cookie = good_sess.headers.get("set-cookie", "").lower()
        assert "httponly" in set_cookie
        assert "samesite=strict" in set_cookie
        assert token not in set_cookie

        # Cookie authenticates both HTTP and WebSocket
        assert client.get("/api/server/health").status_code == 200
        with client.websocket_connect("/ws/stream") as ws:
            assert ws.receive_json()["channel"] == "hw"

        # Logout clears cookie
        assert client.delete("/api/server/auth/session").status_code == 200
        assert client.get("/api/server/health").status_code == 401

    # 10. Non-loopback without auth is strictly refused at policy and token resolution layers
    with pytest.raises(ValueError, match="non-loopback"):
        ServerSecurityConfig(bind_host="0.0.0.0", require_auth=False)

    with pytest.raises(ValueError, match="--no-auth is forbidden"):
        resolve_headless_token(host="0.0.0.0", no_auth=True)

    # 11. Secret redaction helper scrubs tokens and Authorization headers
    scrubbed = redact_secrets(f"Authorization: Bearer {token} failed on ?token={token}", [token])
    assert token not in scrubbed
    assert "[REDACTED]" in scrubbed


def test_disable_fs_browse_option_blocks_fs_routes(tmp_path: Path) -> None:
    token = generate_token(24)
    app = build_headless_app(
        host="127.0.0.1",
        name="No-FS Node",
        projects_root=tmp_path / "projects",
        token=token,
        require_auth=True,
        allow_fs_browse=False,
    )
    headers = {"Authorization": f"Bearer {token}"}
    with TestClient(app) as client:
        assert client.get("/api/server/health", headers=headers).status_code == 200
        r_roots = client.get("/api/fs/roots", headers=headers)
        assert r_roots.status_code == 403
        assert r_roots.json()["error"] == "FilesystemRestricted"


def test_loopback_two_headless_nodes_proxy_ws_isolation_and_cluster_dispatch(
    tmp_path: Path,
) -> None:
    token_a = generate_token(24)
    token_b = generate_token(24)

    app_a = build_headless_app(
        host="127.0.0.1",
        name="Node Alpha",
        projects_root=tmp_path / "node_a_projects",
        token=token_a,
        require_auth=True,
    )
    app_a.include_router(_make_future_routes("node_alpha"))

    app_b = build_headless_app(
        host="127.0.0.1",
        name="Node Beta",
        projects_root=tmp_path / "node_b_projects",
        token=token_b,
        require_auth=True,
    )
    app_b.include_router(_make_future_routes("node_beta"))

    srv_a = _LoopbackServer(app_a)
    srv_b = _LoopbackServer(app_b)
    srv_a.start()
    srv_b.start()

    local_app = create_app(
        projects_root=tmp_path / "local_projects",
        extra_routers=[_make_future_routes("local_studio")],
    )

    try:
        with TestClient(local_app) as client:
            # 1. Draft connection test: wrong token -> auth_error, valid token -> online
            bad_draft = client.post(
                "/api/server/nodes/test-draft",
                json={"url": srv_a.url, "token": "wrong_secret_value"},
            )
            assert bad_draft.status_code == 200
            assert bad_draft.json()["ok"] is False
            assert bad_draft.json()["status"] == "auth_error"
            assert "wrong_secret_value" not in bad_draft.text

            good_draft = client.post(
                "/api/server/nodes/test-draft",
                json={"url": srv_a.url, "token": token_a},
            )
            assert good_draft.status_code == 200
            assert good_draft.json()["ok"] is True
            assert good_draft.json()["status"] == "online"
            assert good_draft.json()["server_name"] == "Node Alpha"
            assert token_a not in good_draft.text

            # 2. URL validation rejects embedded credentials or query secrets
            assert (
                client.post(
                    "/api/server/nodes",
                    json={"name": "BadCreds", "url": "http://user:pass@127.0.0.1:9999"},
                ).status_code
                == 400
            )
            assert (
                client.post(
                    "/api/server/nodes",
                    json={"name": "BadQuery", "url": "http://127.0.0.1:9999?token=abc"},
                ).status_code
                == 400
            )

            # 3. Register Node A (persisted token) and Node B (RAM-only token: persist_token=False)
            add_a = client.post(
                "/api/server/nodes",
                json={
                    "name": "Alpha GPU Box",
                    "url": srv_a.url,
                    "token": token_a,
                    "persist_token": True,
                    "transport": "ssh_tunnel",
                    "ssh_hint": f"ssh -N -L {srv_a.port}:127.0.0.1:8420 user@alpha",
                },
            )
            assert add_a.status_code == 200, add_a.text
            node_a = add_a.json()["node"]
            node_a_id = node_a["id"]
            assert node_a["has_token"] is True
            assert token_a not in add_a.text

            add_b = client.post(
                "/api/server/nodes",
                json={
                    "name": "Beta GPU Box",
                    "url": srv_b.url,
                    "token": token_b,
                    "persist_token": False,
                    "transport": "ssh_tunnel",
                },
            )
            assert add_b.status_code == 200, add_b.text
            node_b = add_b.json()["node"]
            node_b_id = node_b["id"]
            assert node_b["has_token"] is True
            assert node_b["persist_token"] is False
            assert token_b not in add_b.text

            # Verify RAM-only token_b was NOT written to .fit_servers.json on disk
            disk_store = json.loads(
                (tmp_path / "local_projects" / ".fit_servers.json").read_text(encoding="utf-8")
            )
            by_id = {entry["id"]: entry for entry in disk_store["nodes"]}
            assert by_id[node_a_id]["token"] == token_a
            assert by_id[node_b_id]["token"] is None

            # Verify listing nodes never leaks raw tokens
            list_res = client.get("/api/server/nodes")
            assert list_res.status_code == 200
            assert token_a not in list_res.text
            assert token_b not in list_res.text
            assert len(list_res.json()["nodes"]) == 2

            # 4. Per-client isolated proxying across Local, Node A, and Node B
            h_local = {"X-FIT-Client-Id": "tab_local", "X-FIT-Target-Node": "local"}
            h_a = {"X-FIT-Client-Id": "tab_a", "X-FIT-Target-Node": node_a_id}
            h_b = {"X-FIT-Client-Id": "tab_b", "X-FIT-Target-Node": node_b_id}

            # Compose CPU simple_llm config once on local
            compose_res = client.post(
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
                            "batch": {"target_tokens_per_step": 64, "micro_batch_size": 1}
                        },
                    },
                },
                headers=h_local,
            )
            assert compose_res.status_code == 200, compose_res.text
            simple_cfg = compose_res.json()["config"]

            # Create distinct projects on each server via relative /api/projects
            p_local = client.post(
                "/api/projects",
                json={
                    "name": "proj_local",
                    "model_preset": "custom",
                    "language_preset": "th_en",
                    "overrides": simple_cfg,
                },
                headers=h_local,
            )
            assert p_local.status_code == 200

            p_a = client.post(
                "/api/projects",
                json={
                    "name": "proj_alpha",
                    "model_preset": "custom",
                    "language_preset": "th_en",
                    "overrides": simple_cfg,
                },
                headers=h_a,
            )
            assert p_a.status_code == 200
            assert p_a.headers.get("x-fit-proxied-node") == node_a_id
            proj_a_dir = p_a.json()["project_dir"]

            p_b = client.post(
                "/api/projects",
                json={
                    "name": "proj_beta",
                    "model_preset": "custom",
                    "language_preset": "th_en",
                    "overrides": simple_cfg,
                },
                headers=h_b,
            )
            assert p_b.status_code == 200
            assert p_b.headers.get("x-fit-proxied-node") == node_b_id
            proj_b_dir = p_b.json()["project_dir"]

            # Verify strict per-client isolation: each client sees ONLY its selected server's projects & future routes
            assert [
                p["name"] for p in client.get("/api/projects", headers=h_local).json()["projects"]
            ] == ["proj_local"]
            assert [
                p["name"] for p in client.get("/api/projects", headers=h_a).json()["projects"]
            ] == ["proj_alpha"]
            assert [
                p["name"] for p in client.get("/api/projects", headers=h_b).json()["projects"]
            ] == ["proj_beta"]

            assert (
                client.get("/api/posttrain/status", headers=h_local).json()["server"]
                == "local_studio"
            )
            assert client.get("/api/posttrain/status", headers=h_a).json()["server"] == "node_alpha"
            assert client.get("/api/posttrain/status", headers=h_b).json()["server"] == "node_beta"
            assert (
                client.get("/api/conversation/status", headers=h_a).json()["server"] == "node_alpha"
            )
            assert (
                client.get("/api/conversation/status", headers=h_b).json()["server"] == "node_beta"
            )

            # Verify /api/fs/roots proxies to remote server and reflects remote projects_root
            fs_a = client.get("/api/fs/roots", headers=h_a).json()
            assert str((tmp_path / "node_a_projects").resolve()) == fs_a["projects_root"]

            # 5. Proxied WebSockets (/ws/stream and future /ws/conversation) authenticate upstream via Bearer header
            with client.websocket_connect(f"/ws/stream?node={node_a_id}") as ws_a:
                hw_msg = ws_a.receive_json()
                assert hw_msg["channel"] == "hw"

            with client.websocket_connect(f"/ws/conversation?node={node_b_id}") as ws_conv:
                ready = ws_conv.receive_json()
                assert ready == {"channel": "conversation", "server": "node_beta", "ready": True}
                ws_conv.send_text("hello-beta")
                echo = ws_conv.receive_json()
                assert echo["server"] == "node_beta"
                assert echo["echo"] == "hello-beta"

            # Verify a node with wrong token fails proxied WS cleanly
            bad_node = client.post(
                "/api/server/nodes",
                json={"name": "BadTokenNode", "url": srv_a.url, "token": "wrong_tok_123456"},
            ).json()["node"]
            with (
                pytest.raises(Exception),  # noqa: B017
                client.websocket_connect(f"/ws/stream?node={bad_node['id']}"),
            ):
                pass
            assert client.delete(f"/api/server/nodes/{bad_node['id']}").status_code == 200

            # 6. Cluster overview probes all 3 nodes concurrently
            overview = client.get("/api/server/cluster/overview").json()
            assert overview["cluster_mode"] == "independent_job_nodes"
            assert overview["distributed_gradient_sync"] is False
            assert overview["summary"]["total_nodes"] == 3
            assert overview["summary"]["online_nodes"] == 3
            node_names = {n["name"] for n in overview["nodes"]}
            assert {"Local", "Alpha GPU Box", "Beta GPU Box"} <= node_names

            # 7. Real multi-node job dispatch: launch detached pre-flight probe jobs on BOTH Node A and Node B
            dispatch = client.post(
                "/api/server/cluster/dispatch",
                json={
                    "tasks": [
                        {
                            "node_id": node_a_id,
                            "action": "probe",
                            "project_path": proj_a_dir,
                            "params": {
                                "async_job": True,
                                "candidate_micro_batches": [1],
                                "grad_ckpt_modes": ["none"],
                            },
                        },
                        {
                            "node_id": node_b_id,
                            "action": "probe",
                            "project_path": proj_b_dir,
                            "params": {
                                "async_job": True,
                                "candidate_micro_batches": [1],
                                "grad_ckpt_modes": ["none"],
                            },
                        },
                    ]
                },
            )
            assert dispatch.status_code == 200, dispatch.text
            disp_body = dispatch.json()
            assert disp_body["total"] == 2
            assert disp_body["succeeded"] == 2
            assert disp_body["failed"] == 0
            assert disp_body["distributed_gradient_sync"] is False

            res_by_node = {r["node_id"]: r for r in disp_body["results"]}
            job_a_id = res_by_node[node_a_id]["job_id"]
            job_b_id = res_by_node[node_b_id]["job_id"]
            assert job_a_id and job_b_id

            # Wait for both independent worker processes to finish cleanly on their own servers
            done_a = _wait_remote_job(srv_a.url, token_a, job_a_id)
            done_b = _wait_remote_job(srv_b.url, token_b, job_b_id)
            assert done_a["status"] == "completed", done_a
            assert done_b["status"] == "completed", done_b

            # Verify each node independently persisted its own probe output
            assert client.get("/api/probe/latest", headers=h_a).json()["available"] is True
            assert client.get("/api/probe/latest", headers=h_b).json()["available"] is True
            assert client.get("/api/probe/latest", headers=h_local).json()["available"] is False

            # 8. Switching back cleanly and deleting a node resets client target to local
            client.post(
                "/api/server/target",
                json={"node_id": node_a_id, "set_cookie": False},
                headers={"X-FIT-Client-Id": "tab_switch"},
            )
            assert (
                client.get("/api/server/target", headers={"X-FIT-Client-Id": "tab_switch"}).json()[
                    "node_id"
                ]
                == node_a_id
            )
            assert client.delete(f"/api/server/nodes/{node_a_id}").status_code == 200
            assert (
                client.get("/api/server/target", headers={"X-FIT-Client-Id": "tab_switch"}).json()[
                    "node_id"
                ]
                == "local"
            )
    finally:
        srv_a.stop()
        srv_b.stop()


def test_headless_cli_subprocess_loopback_and_guardrails(tmp_path: Path) -> None:
    # 1. --help works standalone via python -m fit.server.headless
    help_res = subprocess.run(
        [sys.executable, "-m", "fit.server.headless", "--help"],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert help_res.returncode == 0, help_res.stderr
    assert "--projects-root" in help_res.stdout
    assert "--ssl-certfile" in help_res.stdout

    # 2. Refuses non-loopback --no-auth
    bad_no_auth = subprocess.run(
        [sys.executable, "-m", "fit.server.headless", "--host", "0.0.0.0", "--no-auth"],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert bad_no_auth.returncode != 0

    # 3. Refuses non-loopback plaintext HTTP without TLS or --allow-insecure-http
    bad_http = subprocess.run(
        [sys.executable, "-m", "fit.server.headless", "--host", "0.0.0.0"],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert bad_http.returncode != 0

    # 4. Real subprocess launch on loopback with --write-token-file and --quiet-token
    port = _free_port()
    token_file = tmp_path / "headless.token"
    projects_dir = tmp_path / "cli_projects"
    env = {k: v for k, v in os.environ.items() if k != "FIT_SERVER_TOKEN"}
    env["PYTHONUTF8"] = "1"

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "fit.server.headless",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--name",
            "CLI Loopback Node",
            "--projects-root",
            str(projects_dir),
            "--write-token-file",
            str(token_file),
            "--quiet-token",
            "--log-level",
            "warning",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        base_url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 25.0
        token = ""
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=5)
                raise AssertionError(
                    f"Headless CLI exited early (code={proc.returncode}): {out}\n{err}"
                )
            if token_file.is_file():
                token = token_file.read_text(encoding="utf-8").strip()
            if token:
                try:
                    unauth = httpx.get(f"{base_url}/api/server/health", timeout=2.0)
                    if unauth.status_code == 401:
                        auth = httpx.get(
                            f"{base_url}/api/server/health",
                            headers={"Authorization": f"Bearer {token}"},
                            timeout=2.0,
                        )
                        if auth.status_code == 200:
                            assert auth.json()["server_name"] == "CLI Loopback Node"
                            ready = True
                            break
                except httpx.HTTPError:
                    pass
            time.sleep(0.2)
        assert ready, "Headless CLI server did not become healthy on loopback"
    finally:
        proc.terminate()
        try:
            out, err = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, err = proc.communicate(timeout=5)

    # Confirm generated secret was never echoed when --quiet-token was passed
    assert token and token not in out and token not in err
