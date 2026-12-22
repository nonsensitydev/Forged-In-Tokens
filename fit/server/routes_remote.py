"""Remote server identity, auth session, named node pool, target routing, and cluster routes."""

from __future__ import annotations

import hmac
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from fit.server import bootstrap
from fit.server.cluster import (
    build_local_server_health,
    build_local_server_info,
    cancel_node_job,
    dispatch_cluster_jobs,
    gather_cluster_overview,
    probe_node,
    probe_remote_endpoint,
)
from fit.server.nodes import LOCAL_NODE_ID
from fit.server.security import (
    CLIENT_ID_HEADER,
    SESSION_COOKIE_NAME,
    TARGET_NODE_COOKIE_NAME,
    authenticate_headers,
    compute_session_cookie_value,
)

router = APIRouter(prefix="/api/server", tags=["server"])


class AuthSessionRequest(BaseModel):
    token: str


class CreateNodeRequest(BaseModel):
    name: str
    url: str
    token: str | None = None
    persist_token: bool = False
    transport: str | None = None
    tls_verify: bool = True
    ca_bundle: str | None = None
    ssh_hint: str | None = None
    tags: list[str] = Field(default_factory=list)


class UpdateNodeRequest(BaseModel):
    name: str | None = None
    url: str | None = None
    token: str | None = None
    persist_token: bool | None = None
    transport: str | None = None
    tls_verify: bool | None = None
    ca_bundle: str | None = None
    ssh_hint: str | None = None
    tags: list[str] | None = None


class TestDraftNodeRequest(BaseModel):
    url: str
    token: str | None = None
    tls_verify: bool = True
    ca_bundle: str | None = None
    transport: str = "ssh_tunnel"
    name: str | None = None


class SetTargetRequest(BaseModel):
    node_id: str = LOCAL_NODE_ID
    set_cookie: bool = True


class ClusterTaskRequest(BaseModel):
    node_id: str = LOCAL_NODE_ID
    action: str
    project_path: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class ClusterDispatchRequest(BaseModel):
    tasks: list[ClusterTaskRequest] = Field(min_length=1, max_length=32)


class ClusterCancelJobRequest(BaseModel):
    force: bool = False
    project_path: str | None = None


def _request_headers_lower(request: Request) -> dict[str, str]:
    return {k.lower(): v for k, v in request.headers.items()}


def _is_secure_request(request: Request) -> bool:
    sec = request.app.state.fit.security
    return bool(sec.tls_enabled or request.url.scheme == "https")


@router.get("/auth/status")
def auth_status(request: Request) -> dict[str, Any]:
    """Minimal authentication status check (returns zero sensitive metadata when unauthenticated)."""
    sec = request.app.state.fit.security
    ok, _reason = authenticate_headers(_request_headers_lower(request), sec)
    return {
        "auth_required": sec.require_auth,
        "authenticated": ok,
        "mode": sec.mode,
    }


@router.post("/auth/session")
def create_auth_session(
    req: AuthSessionRequest, request: Request, response: Response
) -> dict[str, Any]:
    """Exchange a bearer token (in JSON body, never URL) for an HttpOnly SameSite=Strict cookie."""
    sec = request.app.state.fit.security
    if not sec.require_auth:
        return {"authenticated": True, "auth_required": False}
    expected = sec.auth_token or ""
    candidate = (req.token or "").strip()
    if not candidate or not hmac.compare_digest(candidate, expected):
        raise HTTPException(status_code=401, detail="Invalid server authentication token.")

    cookie_val = compute_session_cookie_value(expected)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=cookie_val,
        httponly=True,
        samesite="strict",
        secure=_is_secure_request(request),
        path="/",
    )
    return {"authenticated": True, "auth_required": True}


@router.delete("/auth/session")
def clear_auth_session(response: Response) -> dict[str, Any]:
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"authenticated": False}


@router.get("/info")
def server_info(request: Request) -> dict[str, Any]:
    """Return identity and capabilities of the active server (proxied if targeting a remote node)."""
    return build_local_server_info(request.app.state.fit)


@router.get("/health")
def server_health(request: Request) -> dict[str, Any]:
    """Return live hardware, RAM, disk, projects, and active jobs for this server."""
    return build_local_server_health(request.app.state.fit)


@router.get("/local/info")
def local_server_info(request: Request) -> dict[str, Any]:
    """Always returns metadata for THIS local control plane (never proxied)."""
    return build_local_server_info(request.app.state.fit)


def _resolve_active_target_summary(request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    cid = (request.headers.get(CLIENT_ID_HEADER) or "").strip()
    target_id = state.nodes.get_client_target(cid) if cid else LOCAL_NODE_ID
    if not cid:
        cookie_target = (request.cookies.get(TARGET_NODE_COOKIE_NAME) or "").strip()
        if cookie_target and (
            cookie_target == LOCAL_NODE_ID or state.nodes.get_node(cookie_target) is not None
        ):
            target_id = cookie_target

    if target_id == LOCAL_NODE_ID:
        return {
            "node_id": LOCAL_NODE_ID,
            "name": state.security.server_name or "Local",
            "is_local": True,
            "url": None,
            "transport": "local",
        }
    node = state.nodes.get_node(target_id)
    if node is None:
        return {
            "node_id": LOCAL_NODE_ID,
            "name": state.security.server_name or "Local",
            "is_local": True,
            "url": None,
            "transport": "local",
        }
    return {
        "node_id": node.id,
        "name": node.name,
        "is_local": False,
        "url": node.url,
        "transport": node.transport,
    }


@router.get("/target")
def get_target(request: Request) -> dict[str, Any]:
    return _resolve_active_target_summary(request)


@router.post("/target")
def set_target(req: SetTargetRequest, request: Request, response: Response) -> dict[str, Any]:
    state = request.app.state.fit
    target_id = (req.node_id or "").strip() or LOCAL_NODE_ID
    cid = (request.headers.get(CLIENT_ID_HEADER) or "").strip()
    try:
        resolved = state.nodes.set_client_target(cid, target_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if req.set_cookie:
        if resolved == LOCAL_NODE_ID:
            response.delete_cookie(key=TARGET_NODE_COOKIE_NAME, path="/")
        else:
            response.set_cookie(
                key=TARGET_NODE_COOKIE_NAME,
                value=resolved,
                httponly=False,
                samesite="strict",
                secure=_is_secure_request(request),
                path="/",
            )

    if resolved == LOCAL_NODE_ID:
        return {
            "node_id": LOCAL_NODE_ID,
            "name": state.security.server_name or "Local",
            "is_local": True,
            "url": None,
            "transport": "local",
        }
    node = state.nodes.get_node(resolved)
    assert node is not None
    return {
        "node_id": node.id,
        "name": node.name,
        "is_local": False,
        "url": node.url,
        "transport": node.transport,
    }


@router.get("/nodes")
def list_nodes(request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    return {
        "local": {
            "id": LOCAL_NODE_ID,
            "name": state.security.server_name or "Local",
            "is_local": True,
            "mode": state.security.mode,
            "projects_root": str(state.projects_root.resolve()),
        },
        "nodes": [n.to_public_dict() for n in state.nodes.list_nodes()],
        "active_target": _resolve_active_target_summary(request),
    }


@router.post("/local/ssh")
def ssh_connect(req: bootstrap.Install, request: Request):
    return {"node": bootstrap.connect(request.app.state.fit, req)}


@router.post("/nodes")
def add_node(req: CreateNodeRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    try:
        rec = state.nodes.add_node(
            name=req.name,
            url=req.url,
            token=req.token,
            persist_token=req.persist_token,
            transport=req.transport,
            tls_verify=req.tls_verify,
            ca_bundle=req.ca_bundle,
            ssh_hint=req.ssh_hint,
            tags=req.tags,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"node": rec.to_public_dict()}


@router.put("/nodes/{node_id}")
def update_node(node_id: str, req: UpdateNodeRequest, request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    fields = req.model_fields_set
    try:
        rec = state.nodes.update_node(
            node_id,
            name=req.name if "name" in fields else None,
            url=req.url if "url" in fields else None,
            token=req.token if "token" in fields else None,
            token_provided="token" in fields,
            persist_token=req.persist_token if "persist_token" in fields else None,
            transport=req.transport if "transport" in fields else None,
            tls_verify=req.tls_verify if "tls_verify" in fields else None,
            ca_bundle=req.ca_bundle if "ca_bundle" in fields else None,
            ca_bundle_provided="ca_bundle" in fields,
            ssh_hint=req.ssh_hint if "ssh_hint" in fields else None,
            ssh_hint_provided="ssh_hint" in fields,
            tags=req.tags if "tags" in fields else None,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"node": rec.to_public_dict()}


@router.delete("/nodes/{node_id}")
def delete_node(node_id: str, request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    if not state.nodes.delete_node(node_id):
        raise HTTPException(status_code=404, detail=f"Server node {node_id!r} not found.")
    bootstrap.stop(state.tunnels.pop(node_id, None))
    return {"deleted": node_id}


@router.post("/nodes/{node_id}/test")
async def test_node(node_id: str, request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    if node_id == LOCAL_NODE_ID:
        health = build_local_server_health(state)
        return {**health, "node_id": LOCAL_NODE_ID, "latency_ms": 0.0}
    node = state.nodes.get_node(node_id)
    if node is None:
        raise HTTPException(status_code=404, detail=f"Server node {node_id!r} not found.")
    return await probe_node(node, state.nodes)


@router.post("/nodes/test-draft")
async def test_draft_node(req: TestDraftNodeRequest) -> dict[str, Any]:
    try:
        return await probe_remote_endpoint(
            url=req.url,
            token=req.token,
            tls_verify=req.tls_verify,
            ca_bundle=req.ca_bundle,
            name=req.name,
            transport=req.transport,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/cluster/overview")
async def cluster_overview(request: Request) -> dict[str, Any]:
    return await gather_cluster_overview(request.app)


@router.post("/cluster/dispatch")
async def cluster_dispatch(req: ClusterDispatchRequest, request: Request) -> dict[str, Any]:
    tasks = [t.model_dump() for t in req.tasks]
    return await dispatch_cluster_jobs(request.app, tasks)


@router.post("/cluster/nodes/{node_id}/jobs/{job_id}/cancel")
async def cluster_cancel_job(
    node_id: str,
    job_id: str,
    request: Request,
    req: ClusterCancelJobRequest | None = None,
) -> dict[str, Any]:
    force = bool(req.force) if req is not None else False
    project_path = req.project_path if req is not None else None
    try:
        return await cancel_node_job(
            request.app,
            node_id,
            job_id,
            force=force,
            project_path=project_path,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


__all__ = ["router"]
