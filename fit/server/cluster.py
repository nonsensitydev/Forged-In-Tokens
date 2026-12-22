"""Local/remote server health probing and independent job-level multi-node cluster dispatch."""

from __future__ import annotations

import asyncio
import ctypes
import json
import logging
import os
import platform
import shutil
import socket
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx
import yaml
from fastapi import FastAPI

from fit.core import hardware
from fit.server.nodes import LOCAL_NODE_ID, NodeRecord, NodeRegistry, validate_node_url
from fit.server.proxy import is_local_only_api_path
from fit.server.security import PROXY_HOP_HEADER, redact_secrets
from fit.telemetry import storage

FIT_SERVER_VERSION = "0.2.0"
ACTIVE_JOB_STATUSES = frozenset({"starting", "running", "thermal_paused"})


def _system_memory_info() -> dict[str, int] | None:
    """Read host RAM stats with stdlib only (no psutil dependency)."""
    if os.name == "nt":

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MemoryStatusEx()
        stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
        try:
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                total = int(stat.ullTotalPhys)
                avail = int(stat.ullAvailPhys)
                return {
                    "total_bytes": total,
                    "available_bytes": avail,
                    "used_bytes": max(0, total - avail),
                }
        except Exception:  # noqa: BLE001
            return None
        return None

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            vals: dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ":" not in line:
                    continue
                key, rest = line.split(":", 1)
                parts = rest.strip().split()
                if parts and parts[0].isdigit():
                    vals[key] = int(parts[0]) * 1024
            if "MemTotal" in vals:
                total = vals["MemTotal"]
                avail = vals.get("MemAvailable", vals.get("MemFree", 0))
                return {
                    "total_bytes": total,
                    "available_bytes": avail,
                    "used_bytes": max(0, total - avail),
                }
        except OSError:
            return None

    if hasattr(os, "sysconf"):
        try:
            pages = int(os.sysconf("SC_PHYS_PAGES"))
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            total = pages * page_size
            return {"total_bytes": total, "available_bytes": 0, "used_bytes": 0}
        except (OSError, ValueError):
            return None
    return None


def _disk_usage_info(path: Path) -> dict[str, int] | None:
    try:
        usage = shutil.disk_usage(path)
        return {
            "total_bytes": int(usage.total),
            "used_bytes": int(usage.used),
            "free_bytes": int(usage.free),
        }
    except OSError:
        return None


def _discover_projects(state: Any) -> list[dict[str, Any]]:
    """Lightweight read-only scan of FIT projects registered on this server."""
    candidates: dict[Path, Path] = {}
    root: Path = state.projects_root
    if root.is_dir():
        try:
            for child in sorted(root.iterdir()):
                if child.is_dir() and (child / "fit.yaml").is_file():
                    resolved = child.resolve()
                    candidates[resolved] = resolved
        except OSError:
            pass
    reg_file = root.resolve() / ".fit_projects.json"
    if reg_file.is_file():
        try:
            raw = json.loads(reg_file.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for item in raw:
                    if isinstance(item, str) and item.strip():
                        p = Path(item).expanduser().resolve()
                        if p.is_dir() and (p / "fit.yaml").is_file():
                            candidates[p] = p
        except (OSError, json.JSONDecodeError):
            pass
    if state.active_project is not None and (state.active_project / "fit.yaml").is_file():
        resolved = state.active_project.resolve()
        candidates[resolved] = resolved

    out: list[dict[str, Any]] = []
    active_resolved = state.active_project.resolve() if state.active_project is not None else None
    for proj in sorted(candidates.values(), key=lambda p: p.name.lower()):
        name = proj.name
        runs_count = 0
        try:
            cfg = yaml.safe_load((proj / "fit.yaml").read_text(encoding="utf-8"))
            if isinstance(cfg, dict) and isinstance(cfg.get("project"), dict):
                name = str(cfg["project"].get("name") or proj.name)
        except (OSError, yaml.YAMLError):
            pass
        db_path = proj / "fit.db"
        if db_path.is_file():
            try:
                with closing(storage.connect(db_path)) as db:
                    runs_count = int(db.execute("SELECT COUNT(*) FROM runs").fetchone()[0])
            except Exception as exc:  # noqa: BLE001
                logging.getLogger(__name__).debug("Failed to count runs for %s: %s", proj, exc)
        out.append(
            {
                "name": name,
                "path": str(proj),
                "active": active_resolved is not None and proj == active_resolved,
                "runs_count": runs_count,
            }
        )
    return out


def _collect_jobs_across_projects(
    state: Any, projects: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Gather recent and active jobs across all discovered projects on this server."""
    all_jobs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    proj_paths = [Path(p["path"]) for p in projects]
    if state.active_project is not None:
        active_p = state.active_project.resolve()
        if active_p not in proj_paths:
            proj_paths.insert(0, active_p)
    for proj_path in proj_paths:
        for job in state.supervisor.list_jobs(proj_path):
            jid = str(job.get("job_id") or "")
            if jid and jid not in seen_ids:
                seen_ids.add(jid)
                all_jobs.append(job)
    all_jobs.sort(key=lambda item: float(item.get("started_at") or 0.0), reverse=True)
    active = [
        j for j in all_jobs if j.get("alive") or str(j.get("status", "")) in ACTIVE_JOB_STATUSES
    ]
    return active, all_jobs[:20]


def build_local_server_info(state: Any) -> dict[str, Any]:
    """Build non-sensitive server identity & capability summary for THIS process."""
    sec = state.security
    return {
        "server_name": sec.server_name,
        "mode": sec.mode,
        "version": FIT_SERVER_VERSION,
        "hostname": socket.gethostname(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "uptime_s": round(
            max(0.0, time.time() - float(getattr(state, "started_at", time.time()))), 2
        ),
        "projects_root": str(state.projects_root.resolve()),
        "active_project": str(state.active_project.resolve()) if state.active_project else None,
        "security": sec.public_summary(),
        "capabilities": {
            "job_level_cluster": True,
            "distributed_gradient_sync": False,
            "ws_stream": True,
            "fs_browse": sec.allow_fs_browse,
            "proxy_control_plane": sec.mode == "local",
        },
    }


def build_local_server_health(state: Any) -> dict[str, Any]:
    """Build live health, hardware, memory, disk, projects, and active job report for THIS server."""
    info = build_local_server_info(state)
    dev = state.active_device()
    hw = hardware.probe(dev, live=True)
    projects = _discover_projects(state)
    active_jobs, recent_jobs = _collect_jobs_across_projects(state, projects)
    disk = _disk_usage_info(state.active_project or state.projects_root)
    return {
        "ok": True,
        "status": "online",
        "checked_at": time.time(),
        **info,
        "device": dev,
        "hardware": hw,
        "cpu_count": os.cpu_count() or 1,
        "memory": _system_memory_info(),
        "disk": disk,
        "projects_count": len(projects),
        "projects": projects,
        "active_jobs_count": len(active_jobs),
        "active_jobs": active_jobs,
        "recent_jobs": recent_jobs,
    }


async def probe_remote_endpoint(
    *,
    url: str,
    token: str | None = None,
    tls_verify: bool = True,
    ca_bundle: str | None = None,
    node_id: str | None = None,
    name: str | None = None,
    transport: str = "ssh_tunnel",
    timeout_s: float = 8.0,
) -> dict[str, Any]:
    """Actively test connectivity, authentication, and live health of a remote FIT server."""
    norm_url, url_warning = validate_node_url(url)
    verify: bool | str = False if not tls_verify else (ca_bundle or True)
    headers: dict[str, str] = {PROXY_HOP_HEADER: "1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    tokens_to_scrub = [token] if token else []
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(
            verify=verify,
            timeout=httpx.Timeout(
                connect=timeout_s, read=timeout_s, write=timeout_s, pool=timeout_s
            ),
            follow_redirects=False,
        ) as client:
            resp = await client.get(f"{norm_url}/api/server/health", headers=headers)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    except httpx.ConnectError as exc:
        err_text = redact_secrets(str(exc), tokens_to_scrub)
        is_tls = "ssl" in err_text.lower() or "certificate" in err_text.lower()
        return {
            "ok": False,
            "status": "tls_error" if is_tls else "offline",
            "node_id": node_id,
            "name": name,
            "url": norm_url,
            "transport": transport,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "checked_at": time.time(),
            "security_warning": url_warning,
            "error": err_text,
        }
    except httpx.TimeoutException as exc:
        return {
            "ok": False,
            "status": "offline",
            "node_id": node_id,
            "name": name,
            "url": norm_url,
            "transport": transport,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "checked_at": time.time(),
            "security_warning": url_warning,
            "error": f"Connection timed out: {redact_secrets(str(exc), tokens_to_scrub)}",
        }
    except httpx.HTTPError as exc:
        return {
            "ok": False,
            "status": "offline",
            "node_id": node_id,
            "name": name,
            "url": norm_url,
            "transport": transport,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "checked_at": time.time(),
            "security_warning": url_warning,
            "error": redact_secrets(str(exc), tokens_to_scrub),
        }

    if resp.status_code in (401, 403):
        detail = ""
        try:
            detail = str(resp.json().get("detail") or "")
        except Exception:  # noqa: BLE001
            detail = resp.text[:200]
        return {
            "ok": False,
            "status": "auth_error",
            "http_status": resp.status_code,
            "node_id": node_id,
            "name": name,
            "url": norm_url,
            "transport": transport,
            "latency_ms": latency_ms,
            "checked_at": time.time(),
            "security_warning": url_warning,
            "error": redact_secrets(
                detail or f"Authentication rejected (HTTP {resp.status_code}). Check bearer token.",
                tokens_to_scrub,
            ),
        }

    if resp.status_code != 200:
        return {
            "ok": False,
            "status": "offline",
            "http_status": resp.status_code,
            "node_id": node_id,
            "name": name,
            "url": norm_url,
            "transport": transport,
            "latency_ms": latency_ms,
            "checked_at": time.time(),
            "security_warning": url_warning,
            "error": f"Unexpected response HTTP {resp.status_code} from {norm_url}/api/server/health",
        }

    try:
        data = resp.json()
    except ValueError:
        return {
            "ok": False,
            "status": "offline",
            "node_id": node_id,
            "name": name,
            "url": norm_url,
            "transport": transport,
            "latency_ms": latency_ms,
            "checked_at": time.time(),
            "security_warning": url_warning,
            "error": "Remote endpoint did not return valid FIT JSON health data.",
        }

    return {
        **data,
        "ok": True,
        "status": "online",
        "node_id": node_id,
        "name": name or data.get("server_name") or norm_url,
        "url": norm_url,
        "transport": transport,
        "latency_ms": latency_ms,
        "checked_at": time.time(),
        "security_warning": url_warning,
        "error": None,
    }


async def probe_node(
    node: NodeRecord, registry: NodeRegistry, *, timeout_s: float = 8.0
) -> dict[str, Any]:
    """Probe a registered NodeRecord and cache its latest health snapshot."""
    result = await probe_remote_endpoint(
        url=node.url,
        token=node.token,
        tls_verify=node.tls_verify,
        ca_bundle=node.ca_bundle,
        node_id=node.id,
        name=node.name,
        transport=node.transport,
        timeout_s=timeout_s,
    )
    registry.record_health(node.id, result)
    return result


async def gather_cluster_overview(app: FastAPI, *, timeout_s: float = 6.0) -> dict[str, Any]:
    """Concurrently probe Local + all registered remote FIT nodes for a live cluster view."""
    state = app.state.fit
    local_health = await asyncio.to_thread(build_local_server_health, state)
    local_entry = {
        **local_health,
        "node_id": LOCAL_NODE_ID,
        "name": state.security.server_name or "Local",
        "is_local": True,
        "url": None,
        "transport": "local",
        "latency_ms": 0.0,
        "has_token": bool(state.security.require_auth),
        "security_warning": None,
        "error": None,
    }

    remote_nodes = state.nodes.list_nodes()
    remote_results = await asyncio.gather(
        *(probe_node(node, state.nodes, timeout_s=timeout_s) for node in remote_nodes)
    )

    all_nodes = [local_entry]
    for node, probe in zip(remote_nodes, remote_results, strict=True):
        all_nodes.append(
            {
                **probe,
                "node_id": node.id,
                "name": node.name,
                "is_local": False,
                "url": node.url,
                "transport": node.transport,
                "has_token": bool(node.token),
                "ssh_hint": node.ssh_hint,
                "tags": list(node.tags),
            }
        )

    online_nodes = [n for n in all_nodes if n.get("status") == "online"]
    gpus_online = 0
    total_vram_bytes = 0
    free_vram_bytes = 0
    cluster_jobs: list[dict[str, Any]] = []

    for node_entry in all_nodes:
        if node_entry.get("status") != "online":
            continue
        hw = node_entry.get("hardware") or {}
        if hw.get("available") and str(hw.get("device", "")).startswith("cuda:"):
            gpus_online += 1
            total_vram_bytes += int(hw.get("total_bytes") or 0)
            free_vram_bytes += int(hw.get("free_bytes") or 0)
        for job in node_entry.get("recent_jobs") or node_entry.get("active_jobs") or []:
            cluster_jobs.append(
                {
                    **job,
                    "node_id": node_entry["node_id"],
                    "node_name": node_entry["name"],
                    "is_local": bool(node_entry.get("is_local")),
                }
            )

    cluster_jobs.sort(key=lambda j: float(j.get("started_at") or 0.0), reverse=True)
    active_jobs_total = sum(
        1 for j in cluster_jobs if j.get("alive") or str(j.get("status", "")) in ACTIVE_JOB_STATUSES
    )

    return {
        "cluster_mode": "independent_job_nodes",
        "distributed_gradient_sync": False,
        "note": (
            "Job-level multi-node execution across independent FIT servers. "
            "Each node runs standalone workers and local project storage; "
            "distributed multi-node gradient synchronization (DDP/FSDP) is not performed."
        ),
        "checked_at": time.time(),
        "summary": {
            "total_nodes": len(all_nodes),
            "online_nodes": len(online_nodes),
            "offline_nodes": len(all_nodes) - len(online_nodes),
            "gpus_online": gpus_online,
            "total_vram_bytes": total_vram_bytes,
            "free_vram_bytes": free_vram_bytes,
            "active_jobs": active_jobs_total,
        },
        "nodes": all_nodes,
        "jobs": cluster_jobs[:100],
    }


def _resolve_action_endpoint(action: str, params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    body = dict(params or {})
    if action in {"sft", "dpo"}:
        if not body.get("dataset_path"):
            raise ValueError("Set the training JSONL path on each selected node.")
        body["async_job"] = True
        body.setdefault("eval_every_steps", 500)
        body.setdefault("save_every_steps", 1000)
        return f"/api/posttrain/{action}/launch", body
    if action == "train":
        return "/api/runs/start", body
    if action == "prepare":
        return "/api/data/prepare", body
    if action == "probe":
        body.setdefault("async_job", True)
        return "/api/probe/run", body
    if action == "benchmark":
        run_id = str(body.pop("run_id", "")).strip()
        if not run_id:
            raise ValueError("benchmark action requires params.run_id")
        body.setdefault("async_job", True)
        return f"/api/runs/{run_id}/eval/benchmark", body
    if action == "export_hf":
        body.setdefault("async_job", True)
        return "/api/export/hf", body
    if action == "export_model_card":
        body.setdefault("async_job", True)
        return "/api/export/model-card", body
    if action == "custom":
        path = str(body.pop("path", "")).strip()
        payload = body.get("body", body)
        if not path.startswith("/api/") or is_local_only_api_path(path):
            raise ValueError("custom action requires a non-admin relative /api/... path")
        return path, payload if isinstance(payload, dict) else {}
    raise ValueError(
        f"Unsupported cluster action {action!r}. "
        "Choose train, sft, dpo, prepare, probe, benchmark, export_hf, export_model_card, or custom."
    )


def _node_lock(state: Any, node_id: str) -> asyncio.Lock:
    locks: dict[str, asyncio.Lock] = getattr(state, "_dispatch_locks", None)
    if locks is None:
        locks = {}
        state._dispatch_locks = locks
    lock = locks.get(node_id)
    if lock is None:
        lock = asyncio.Lock()
        locks[node_id] = lock
    return lock


async def _make_node_client(
    app: FastAPI,
    node_id: str,
    *,
    timeout_s: float = 30.0,
) -> tuple[httpx.AsyncClient, str, dict[str, str], list[str]]:
    state = app.state.fit
    if node_id == LOCAL_NODE_ID:
        headers: dict[str, str] = {}
        tokens: list[str] = []
        if state.security.require_auth and state.security.auth_token:
            headers["Authorization"] = f"Bearer {state.security.auth_token}"
            tokens.append(state.security.auth_token)
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1",
            timeout=timeout_s,
        )
        return client, state.security.server_name or "Local", headers, tokens

    node = state.nodes.get_node(node_id)
    if node is None:
        raise FileNotFoundError(f"Server node {node_id!r} not found.")
    headers = {**node.auth_headers(), PROXY_HOP_HEADER: "1"}
    tokens = [node.token] if node.token else []
    client = httpx.AsyncClient(
        base_url=node.url,
        verify=node.ssl_verify_arg(),
        timeout=timeout_s,
        follow_redirects=False,
    )
    return client, node.name, headers, tokens


async def dispatch_single_task(app: FastAPI, task: dict[str, Any]) -> dict[str, Any]:
    """Dispatch one real FIT job to a single node (Local or remote)."""
    state = app.state.fit
    node_id = str(task.get("node_id") or LOCAL_NODE_ID).strip()
    action = str(task.get("action") or "").strip()
    project_path = str(task["project_path"]).strip() if task.get("project_path") else None
    params = dict(task.get("params") or {})

    try:
        endpoint, payload = _resolve_action_endpoint(action, params)
    except ValueError as exc:
        return {
            "node_id": node_id,
            "node_name": node_id,
            "action": action,
            "project_path": project_path,
            "ok": False,
            "status_code": 400,
            "job_id": None,
            "run_id": None,
            "response": None,
            "error": str(exc),
        }

    lock = _node_lock(state, node_id)
    async with lock:
        try:
            client, node_name, headers, tokens = await _make_node_client(app, node_id)
        except FileNotFoundError as exc:
            return {
                "node_id": node_id,
                "node_name": node_id,
                "action": action,
                "project_path": project_path,
                "ok": False,
                "status_code": 404,
                "job_id": None,
                "run_id": None,
                "response": None,
                "error": str(exc),
            }

        try:
            async with client:
                if project_path:
                    sel = await client.post(
                        "/api/projects/select",
                        json={"path": project_path},
                        headers=headers,
                    )
                    if sel.status_code != 200:
                        detail = sel.text[:300]
                        try:
                            detail = str(sel.json().get("detail") or detail)
                        except ValueError:
                            detail = sel.text[:300]
                        return {
                            "node_id": node_id,
                            "node_name": node_name,
                            "action": action,
                            "project_path": project_path,
                            "ok": False,
                            "status_code": sel.status_code,
                            "job_id": None,
                            "run_id": None,
                            "response": None,
                            "error": redact_secrets(
                                f"Failed to select project {project_path!r}: {detail}",
                                tokens,
                            ),
                        }

                resp = await client.post(endpoint, json=payload, headers=headers)
                parsed: Any = None
                try:
                    parsed = resp.json()
                except ValueError:
                    parsed = {"detail": resp.text[:400]}

                if resp.status_code >= 400:
                    detail = parsed.get("detail") if isinstance(parsed, dict) else str(parsed)
                    return {
                        "node_id": node_id,
                        "node_name": node_name,
                        "action": action,
                        "project_path": project_path,
                        "ok": False,
                        "status_code": resp.status_code,
                        "job_id": None,
                        "run_id": None,
                        "response": parsed,
                        "error": redact_secrets(str(detail or f"HTTP {resp.status_code}"), tokens),
                    }

                job_id = None
                run_id = None
                if isinstance(parsed, dict):
                    run_id = parsed.get("run_id")
                    if isinstance(parsed.get("job"), dict):
                        job_id = parsed["job"].get("job_id")
                    elif parsed.get("job_id"):
                        job_id = parsed.get("job_id")
                return {
                    "node_id": node_id,
                    "node_name": node_name,
                    "action": action,
                    "project_path": project_path,
                    "ok": True,
                    "status_code": resp.status_code,
                    "job_id": job_id,
                    "run_id": run_id,
                    "response": parsed,
                    "error": None,
                }
        except httpx.HTTPError as exc:
            return {
                "node_id": node_id,
                "node_name": node_name,
                "action": action,
                "project_path": project_path,
                "ok": False,
                "status_code": 502,
                "job_id": None,
                "run_id": None,
                "response": None,
                "error": redact_secrets(str(exc), tokens),
            }


async def dispatch_cluster_jobs(app: FastAPI, tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Dispatch multiple independent FIT jobs across one or more nodes concurrently."""
    results = await asyncio.gather(*(dispatch_single_task(app, task) for task in tasks))
    ok_count = sum(1 for r in results if r["ok"])
    return {
        "dispatch_id": f"disp_{uuid.uuid4().hex[:10]}",
        "dispatched_at": time.time(),
        "cluster_mode": "independent_job_nodes",
        "distributed_gradient_sync": False,
        "total": len(results),
        "succeeded": ok_count,
        "failed": len(results) - ok_count,
        "results": list(results),
    }


async def cancel_node_job(
    app: FastAPI,
    node_id: str,
    job_id: str,
    *,
    force: bool = False,
    project_path: str | None = None,
) -> dict[str, Any]:
    """Cancel a job running on a specific node (Local or remote)."""
    client, node_name, headers, tokens = await _make_node_client(app, node_id)
    try:
        async with client:
            if project_path:
                await client.post(
                    "/api/projects/select",
                    json={"path": project_path},
                    headers=headers,
                )
            resp = await client.post(
                f"/api/jobs/{job_id}/cancel",
                json={"force": bool(force)},
                headers=headers,
            )
            parsed = resp.json() if resp.content else {}
            if resp.status_code >= 400:
                detail = parsed.get("detail") if isinstance(parsed, dict) else resp.text[:300]
                return {
                    "ok": False,
                    "node_id": node_id,
                    "node_name": node_name,
                    "job_id": job_id,
                    "status_code": resp.status_code,
                    "error": redact_secrets(str(detail or f"HTTP {resp.status_code}"), tokens),
                }
            return {
                "ok": True,
                "node_id": node_id,
                "node_name": node_name,
                "job_id": job_id,
                "status_code": resp.status_code,
                "result": parsed,
            }
    except httpx.HTTPError as exc:
        return {
            "ok": False,
            "node_id": node_id,
            "node_name": node_name,
            "job_id": job_id,
            "status_code": 502,
            "error": redact_secrets(str(exc), tokens),
        }


__all__ = [
    "FIT_SERVER_VERSION",
    "build_local_server_health",
    "build_local_server_info",
    "cancel_node_job",
    "dispatch_cluster_jobs",
    "dispatch_single_task",
    "gather_cluster_overview",
    "probe_node",
    "probe_remote_endpoint",
]
