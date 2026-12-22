"""FastAPI router for per-project MCP server management, tool discovery, and tool execution."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from fit.posttrain.mcp_client import (
    McpServerConfig,
    call_mcp_tool,
    delete_mcp_server,
    discover_mcp_tools,
    load_mcp_servers,
    upsert_mcp_server,
)

router = APIRouter(prefix="/api/mcp", tags=["mcp"])


class UpsertMcpServerRequest(BaseModel):
    id: str | None = None
    name: str = Field(min_length=1, max_length=120)
    transport: Literal["http", "stdio"] = "http"
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    timeout_s: float = Field(default=15.0, ge=1.0, le=60.0)
    enabled: bool = True


class McpToolCallRequest(BaseModel):
    server_id: str
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


@router.get("/servers")
def api_list_mcp_servers(request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    servers = load_mcp_servers(proj)
    return {
        "project_dir": str(proj),
        "servers": [s.to_public_dict() for s in servers],
    }


@router.post("/servers")
def api_upsert_mcp_server(req: UpsertMcpServerRequest, request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    if req.transport == "http":
        url = (req.url or "").strip()
        if not url.startswith(("http://", "https://")):
            raise HTTPException(
                status_code=400,
                detail="HTTP/SSE MCP servers require a URL starting with http:// or https://.",
            )
    elif req.transport == "stdio" and not (req.command or "").strip():
        raise HTTPException(
            status_code=400,
            detail="Local stdio MCP servers require a non-empty command.",
        )

    kwargs: dict[str, Any] = {
        "name": req.name.strip(),
        "transport": req.transport,
        "url": req.url.strip() if req.url else None,
        "headers": dict(req.headers or {}),
        "command": req.command.strip() if req.command else None,
        "args": [str(a) for a in (req.args or [])],
        "env": dict(req.env or {}),
        "timeout_s": float(req.timeout_s),
        "enabled": bool(req.enabled),
    }
    if req.id and req.id.strip():
        kwargs["id"] = req.id.strip()

    saved = upsert_mcp_server(proj, McpServerConfig(**kwargs))
    return {"server": saved.to_public_dict()}


@router.delete("/servers/{server_id}")
def api_delete_mcp_server(server_id: str, request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    if not delete_mcp_server(proj, server_id):
        raise HTTPException(status_code=404, detail=f"MCP server {server_id!r} not found.")
    return {"deleted": server_id}


@router.post("/servers/{server_id}/discover")
def api_discover_mcp_server(server_id: str, request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    try:
        return discover_mcp_tools(proj, server_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/call")
def api_call_mcp_tool(req: McpToolCallRequest, request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    try:
        return call_mcp_tool(proj, req.server_id, req.tool_name, req.arguments)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


__all__ = ["router"]
