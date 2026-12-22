"""FastAPI application factory, WebSocket multiplexer, hardware poller, and UI static serving."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import yaml
from fastapi import APIRouter, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from fit.config.composer import load_config
from fit.core import hardware
from fit.orchestration.queue import JobQueue
from fit.server.nodes import NodeRegistry
from fit.server.proxy import RemoteProxyMiddleware
from fit.server.routes import register_routes
from fit.server.routes_remote import router as remote_router
from fit.server.security import (
    SecretRedactingFilter,
    SecurityMiddleware,
    ServerSecurityConfig,
)
from fit.server.supervisor import WorkerSupervisor


class WebSocketHub:
    """Thread/async-safe WebSocket broadcaster emitting typed FIT telemetry envelopes."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._clients.add(ws)

    async def disconnect(self, ws: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(ws)

    async def broadcast(self, envelope: dict[str, Any]) -> None:
        async with self._lock:
            clients = list(self._clients)
        if not clients:
            return
        payload = json.dumps(envelope, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        dead: list[WebSocket] = []
        for client in clients:
            try:
                await client.send_text(payload)
            except Exception:  # noqa: BLE001
                dead.append(client)
        if dead:
            async with self._lock:
                for client in dead:
                    self._clients.discard(client)


class AppState:
    """Mutable server control-plane state shared across route handlers."""

    def __init__(
        self,
        *,
        project_dir: Path | None = None,
        projects_root: Path | None = None,
        security: ServerSecurityConfig | None = None,
        nodes_store_path: Path | None = None,
        queue_db_path: Path | None = None,
    ) -> None:
        self.supervisor = WorkerSupervisor()
        self.ws_hub = WebSocketHub()
        self.started_at = time.time()
        self.security = security or ServerSecurityConfig()

        if projects_root is not None:
            self.projects_root = Path(projects_root).resolve()
        elif project_dir is not None:
            self.projects_root = Path(project_dir).resolve().parent
        else:
            self.projects_root = (Path.cwd() / "projects").resolve()
        self.projects_root.mkdir(parents=True, exist_ok=True)

        store_file = (
            Path(nodes_store_path).resolve()
            if nodes_store_path is not None
            else (self.projects_root / ".fit_servers.json")
        )
        self.nodes = NodeRegistry(store_path=store_file)
        queue_file = (
            Path(queue_db_path).resolve()
            if queue_db_path is not None
            else (self.projects_root / ".fit_queue.db")
        )
        self.queue = JobQueue(queue_file, nodes=self.nodes)
        import threading

        self.transfer_lock = threading.Lock()
        self.tunnels = {}

        self.active_project: Path | None = None
        if project_dir is not None:
            cand = Path(project_dir).resolve()
            if (cand / "fit.yaml").is_file():
                self.active_project = cand

    def require_project(self) -> Path:
        if self.active_project is None or not (self.active_project / "fit.yaml").is_file():
            raise HTTPException(
                status_code=400,
                detail="No active FIT project selected. Create or select a project first.",
            )
        return self.active_project

    def active_device(self) -> str:
        if self.active_project is not None and (self.active_project / "fit.yaml").is_file():
            try:
                return load_config(self.active_project / "fit.yaml").experiment.device
            except (OSError, ValueError, yaml.YAMLError):
                pass
        return "cpu" if os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1") else "cuda:0"


def _find_ui_dist() -> Path | None:
    repo_dist = Path(__file__).resolve().parents[2] / "ui" / "dist"
    if (repo_dist / "index.html").is_file():
        return repo_dist
    pkg_dist = Path(__file__).resolve().parent.parent / "ui_dist"
    if (pkg_dist / "index.html").is_file():
        return pkg_dist
    return None


def create_app(
    *,
    project_dir: Path | None = None,
    projects_root: Path | None = None,
    security: ServerSecurityConfig | None = None,
    nodes_store_path: Path | None = None,
    queue_db_path: Path | None = None,
    extra_routers: Sequence[APIRouter] | None = None,
) -> FastAPI:
    """Create the FastAPI Control Plane server with REST routes, `/ws/stream`, and UI serving."""
    state = AppState(
        project_dir=project_dir,
        projects_root=projects_root,
        security=security,
        nodes_store_path=nodes_store_path,
        queue_db_path=queue_db_path,
    )

    def _active_secrets() -> list[str]:
        tokens = state.nodes.all_tokens()
        if state.security.auth_token:
            tokens.append(state.security.auth_token)
        tokens.extend(state.queue.secrets.all_values())
        return tokens

    redactor = SecretRedactingFilter(_active_secrets)
    logging.getLogger("fit.server").addFilter(redactor)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        stop_event = asyncio.Event()

        async def _hw_poller() -> None:
            while not stop_event.is_set():
                try:
                    dev = state.active_device()
                    hw = await asyncio.to_thread(hardware.probe, dev, live=True)
                    await state.ws_hub.broadcast(
                        {
                            "channel": "hw",
                            "run_id": None,
                            "ts": time.time(),
                            "payload": hw,
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    logging.getLogger(__name__).debug("hw_poller iteration skipped: %s", exc)
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=1.0)
                except TimeoutError:
                    continue

        async def _worker_tailer() -> None:
            while not stop_event.is_set():
                try:
                    events = state.supervisor.poll_new_events(state.active_project)
                    for env in events:
                        await state.ws_hub.broadcast(env)
                except Exception as exc:  # noqa: BLE001
                    logging.getLogger(__name__).debug("worker_tailer iteration skipped: %s", exc)
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=0.25)
                except TimeoutError:
                    continue

        last_queue_seq = state.queue.store.max_event_seq()

        async def _queue_scheduler() -> None:
            nonlocal last_queue_seq
            while not stop_event.is_set():
                try:
                    await asyncio.to_thread(state.queue.tick)
                    events = await asyncio.to_thread(
                        state.queue.store.events_since, last_queue_seq, 200
                    )
                    for ev in events:
                        last_queue_seq = max(last_queue_seq, int(ev["seq"]))
                        await state.ws_hub.broadcast(
                            {
                                "channel": "queue",
                                "run_id": None,
                                "ts": ev["ts"],
                                "payload": ev,
                            }
                        )
                except Exception as exc:  # noqa: BLE001
                    logging.getLogger(__name__).debug("queue_scheduler iteration skipped: %s", exc)
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=0.25)
                except TimeoutError:
                    continue

        t_hw = asyncio.create_task(_hw_poller())
        t_tail = asyncio.create_task(_worker_tailer())
        t_queue = asyncio.create_task(_queue_scheduler())
        try:
            yield
        finally:
            from fit.server.bootstrap import stop

            for proc in list(state.tunnels.values()):
                stop(proc)
            stop_event.set()
            t_hw.cancel()
            t_tail.cancel()
            t_queue.cancel()
            await asyncio.gather(t_hw, t_tail, t_queue, return_exceptions=True)

    app = FastAPI(
        title="Forged In Tokens (FIT) Studio",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.state.fit = state

    # Middleware runs in LIFO order:
    # 1. SecurityMiddleware (outermost): Host/DNS-rebinding, Origin/CORS, no URL secrets, auth, FS guard.
    # 2. RemoteProxyMiddleware (inner): proxies /api/* and /ws/* to a client's chosen remote FIT node.
    # All existing and future routers (e.g. posttrain, conversation) inherit both automatically.
    app.add_middleware(RemoteProxyMiddleware)
    app.add_middleware(SecurityMiddleware)

    @app.exception_handler(ValueError)
    async def _value_error_handler(_req: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"error": "ValueError", "detail": str(exc)})

    @app.exception_handler(FileNotFoundError)
    async def _not_found_handler(_req: Request, exc: FileNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=404, content={"error": "FileNotFoundError", "detail": str(exc)}
        )

    register_routes(app)
    app.include_router(remote_router)
    for router in extra_routers or ():
        app.include_router(router)

    @app.websocket("/ws/stream")
    async def ws_stream(websocket: WebSocket) -> None:
        await state.ws_hub.connect(websocket)
        try:
            dev = state.active_device()
            hw = await asyncio.to_thread(hardware.probe, dev, live=True)
            await websocket.send_text(
                json.dumps(
                    {"channel": "hw", "run_id": None, "ts": time.time(), "payload": hw},
                    ensure_ascii=False,
                    allow_nan=False,
                )
            )
            while True:
                # Keep socket open; allow ping/pong or client filter messages
                _ = await websocket.receive_text()
        except WebSocketDisconnect:
            await state.ws_hub.disconnect(websocket)
        except Exception:  # noqa: BLE001
            await state.ws_hub.disconnect(websocket)

    ui_dist = _find_ui_dist() if state.security.serve_ui else None
    if ui_dist is not None:
        assets_dir = ui_dist / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        _no_cache_headers = {
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        }

        @app.get("/{full_path:path}", include_in_schema=False)
        async def _serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith(("api/", "ws/")):
                raise HTTPException(status_code=404, detail="Endpoint not found")
            candidate = (ui_dist / full_path).resolve()
            if (
                full_path
                and full_path != "index.html"
                and candidate.is_file()
                and candidate.is_relative_to(ui_dist.resolve())
            ):
                return FileResponse(candidate)
            return FileResponse(ui_dist / "index.html", headers=_no_cache_headers)

    return app


__all__ = ["AppState", "WebSocketHub", "create_app"]
