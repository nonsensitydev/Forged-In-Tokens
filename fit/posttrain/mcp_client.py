"""Model Context Protocol (MCP) JSON-RPC 2.0 client and per-project server config store.

Supports both HTTP/SSE JSON-RPC and local stdio MCP servers with strict timeouts.
Server configurations are persisted cleanly per-project in ``<project>/mcp_servers.json``
and never written into ``fit.yaml``.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

MCP_PROTOCOL_VERSION = "2024-11-05"
_CLIENT_INFO = {"name": "forged-in-tokens", "version": "0.2.0"}
_SENSITIVE_HEADER_TOKENS = ("auth", "token", "key", "secret", "cookie", "pass")


class McpServerConfig(BaseModel):
    """Persisted MCP server configuration (stored in <project>/mcp_servers.json)."""

    id: str = Field(default_factory=lambda: f"mcp_{uuid.uuid4().hex[:10]}")
    name: str
    transport: Literal["http", "stdio"] = "http"
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    timeout_s: float = Field(default=15.0, ge=1.0, le=60.0)
    enabled: bool = True
    created_at: str = Field(
        default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    )
    last_status: Literal["idle", "connected", "error"] = "idle"
    last_error: str | None = None
    last_checked_at: str | None = None
    tools: list[dict[str, Any]] = Field(default_factory=list)

    def to_public_dict(self) -> dict[str, Any]:
        """Return API-safe dict with sensitive header/env values masked."""
        data = self.model_dump(mode="json")
        masked_headers: dict[str, str] = {}
        for k, v in (self.headers or {}).items():
            if any(tok in k.lower() for tok in _SENSITIVE_HEADER_TOKENS):
                masked_headers[k] = "••••••••" if v else ""
            else:
                masked_headers[k] = v
        masked_env: dict[str, str] = {}
        for k, v in (self.env or {}).items():
            if any(tok in k.lower() for tok in _SENSITIVE_HEADER_TOKENS):
                masked_env[k] = "••••••••" if v else ""
            else:
                masked_env[k] = v
        data["headers"] = masked_headers
        data["env"] = masked_env
        data["has_auth_headers"] = any(
            any(tok in k.lower() for tok in _SENSITIVE_HEADER_TOKENS)
            for k in (self.headers or {})
        )
        data["openai_tools"] = [mcp_tool_to_openai(t) for t in self.tools]
        return data


def mcp_tool_to_openai(tool: Mapping[str, Any]) -> dict[str, Any]:
    """Convert an MCP tool descriptor into an OpenAI/Qwen function tool schema."""
    name = str(tool.get("name") or "").strip()
    description = str(tool.get("description") or "").strip()
    raw_schema = tool.get("inputSchema") or tool.get("parameters") or {}
    if not isinstance(raw_schema, Mapping):
        raw_schema = {}
    params = dict(raw_schema)
    params.setdefault("type", "object")
    params.setdefault("properties", {})
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": params,
        },
    }


def format_mcp_call_content(result: Mapping[str, Any]) -> str:
    """Flatten an MCP ``tools/call`` result payload into text suitable for a ``tool`` message."""
    if "structuredContent" in result and result["structuredContent"] is not None:
        try:
            return json.dumps(result["structuredContent"], ensure_ascii=False)
        except (TypeError, ValueError):
            pass
    content = result.get("content")
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                else:
                    parts.append(json.dumps(dict(item), ensure_ascii=False))
            else:
                parts.append(str(item))
        if parts:
            return "\n".join(parts)
    if isinstance(content, str):
        return content
    return json.dumps(dict(result), ensure_ascii=False)


def _store_path(project_dir: Path) -> Path:
    return Path(project_dir).resolve() / "mcp_servers.json"


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def load_mcp_servers(project_dir: Path) -> list[McpServerConfig]:
    """Load persisted MCP server configs from ``<project>/mcp_servers.json``."""
    path = _store_path(project_dir)
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    items = raw.get("servers", []) if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        return []
    out: list[McpServerConfig] = []
    for entry in items:
        if not isinstance(entry, Mapping):
            continue
        try:
            out.append(McpServerConfig.model_validate(entry))
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).debug("Skipping invalid MCP server entry: %s", exc)
            continue
    return out


def save_mcp_servers(project_dir: Path, servers: Sequence[McpServerConfig]) -> None:
    """Persist MCP server configs atomically to ``<project>/mcp_servers.json``."""
    payload = {
        "version": 1,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "servers": [s.model_dump(mode="json") for s in servers],
    }
    _atomic_write_json(_store_path(project_dir), payload)


def upsert_mcp_server(project_dir: Path, config: McpServerConfig) -> McpServerConfig:
    """Insert or update an MCP server config by ID, preserving masked secrets if unchanged."""
    servers = load_mcp_servers(project_dir)
    existing = next((s for s in servers if s.id == config.id), None)
    if existing is not None:
        merged_headers = dict(config.headers)
        for k, v in list(merged_headers.items()):
            if v == "••••••••" and k in existing.headers:
                merged_headers[k] = existing.headers[k]
        merged_env = dict(config.env)
        for k, v in list(merged_env.items()):
            if v == "••••••••" and k in existing.env:
                merged_env[k] = existing.env[k]
        config = config.model_copy(
            update={
                "headers": merged_headers,
                "env": merged_env,
                "created_at": existing.created_at,
                "tools": config.tools if config.tools else existing.tools,
                "last_status": existing.last_status,
                "last_error": existing.last_error,
                "last_checked_at": existing.last_checked_at,
            }
        )
        servers = [config if s.id == config.id else s for s in servers]
    else:
        servers.append(config)
    save_mcp_servers(project_dir, servers)
    return config


def delete_mcp_server(project_dir: Path, server_id: str) -> bool:
    """Delete an MCP server config by ID. Returns True if removed."""
    servers = load_mcp_servers(project_dir)
    kept = [s for s in servers if s.id != server_id]
    if len(kept) == len(servers):
        return False
    save_mcp_servers(project_dir, kept)
    return True


def get_mcp_server(project_dir: Path, server_id: str) -> McpServerConfig:
    """Return a single MCP server config or raise FileNotFoundError."""
    for s in load_mcp_servers(project_dir):
        if s.id == server_id:
            return s
    raise FileNotFoundError(f"MCP server {server_id!r} not found.")


class McpProtocolError(RuntimeError):
    """Raised when an MCP server returns a JSON-RPC error or malformed response."""


def _parse_sse_jsonrpc(body_text: str, expected_id: int) -> dict[str, Any]:
    """Extract a matching JSON-RPC envelope from a ``text/event-stream`` payload."""
    last_obj: dict[str, Any] | None = None
    data_lines: list[str] = []

    def _flush() -> dict[str, Any] | None:
        nonlocal data_lines, last_obj
        if not data_lines:
            return None
        chunk = "\n".join(data_lines).strip()
        data_lines = []
        if not chunk:
            return None
        try:
            obj = json.loads(chunk)
        except json.JSONDecodeError:
            return None
        if isinstance(obj, dict):
            last_obj = obj
            if obj.get("id") == expected_id:
                return obj
        return None

    for raw_line in body_text.splitlines():
        line = raw_line.strip()
        if not line:
            hit = _flush()
            if hit is not None:
                return hit
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    hit = _flush()
    if hit is not None:
        return hit
    if last_obj is not None:
        return last_obj
    raise McpProtocolError("MCP SSE response did not contain a valid JSON-RPC payload.")


def _unwrap_jsonrpc(envelope: Mapping[str, Any]) -> dict[str, Any]:
    if "error" in envelope and envelope["error"] is not None:
        err = envelope["error"]
        if isinstance(err, Mapping):
            code = err.get("code")
            msg = err.get("message") or str(err)
            raise McpProtocolError(f"MCP JSON-RPC error ({code}): {msg}")
        raise McpProtocolError(f"MCP JSON-RPC error: {err}")
    res = envelope.get("result")
    if isinstance(res, Mapping):
        return dict(res)
    return {"result": res}


def _http_rpc_session(
    server: McpServerConfig,
    method: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    if not server.url or not server.url.strip():
        raise ValueError("HTTP MCP server requires a non-empty 'url'.")
    url = server.url.strip()
    if not url.startswith(("http://", "https://")):
        raise ValueError("HTTP MCP server URL must start with http:// or https://.")

    base_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        **(server.headers or {}),
    }

    with httpx.Client(timeout=float(server.timeout_s), follow_redirects=True) as client:

        def _post_rpc(payload: dict[str, Any], session_id: str | None) -> tuple[dict[str, Any] | None, str | None]:
            hdrs = dict(base_headers)
            if session_id:
                hdrs["Mcp-Session-Id"] = session_id
            resp = client.post(url, json=payload, headers=hdrs)
            new_sid = resp.headers.get("mcp-session-id") or session_id
            if "id" not in payload:
                # Notification — ignore 202/204/405 responses
                return None, new_sid
            if resp.status_code >= 400:
                snippet = (resp.text or "").strip()[:300]
                raise McpProtocolError(
                    f"MCP HTTP {resp.status_code} from {url}: {snippet or resp.reason_phrase}"
                )
            ctype = (resp.headers.get("content-type") or "").lower()
            if "text/event-stream" in ctype:
                env = _parse_sse_jsonrpc(resp.text, int(payload["id"]))
            else:
                try:
                    env = resp.json()
                except ValueError as exc:
                    raise McpProtocolError(
                        f"MCP server returned non-JSON response ({resp.status_code}): {resp.text[:200]}"
                    ) from exc
            if not isinstance(env, Mapping):
                raise McpProtocolError("MCP server returned non-object JSON-RPC response.")
            return _unwrap_jsonrpc(env), new_sid

        init_payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": _CLIENT_INFO,
            },
        }
        _, sid = _post_rpc(init_payload, None)
        try:
            _post_rpc({"jsonrpc": "2.0", "method": "notifications/initialized"}, sid)
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).debug("Optional MCP initialized notification skipped: %s", exc)

        req_payload = {
            "jsonrpc": "2.0",
            "id": 2,
            "method": method,
            "params": params,
        }
        result, _ = _post_rpc(req_payload, sid)
        assert result is not None
        return result


def _read_stdio_message(
    proc: subprocess.Popen[bytes],
    deadline: float,
    expected_id: int,
) -> dict[str, Any]:
    """Read newline-delimited or Content-Length-framed JSON-RPC response before deadline."""
    assert proc.stdout is not None
    result_box: list[dict[str, Any]] = []
    err_box: list[Exception] = []

    def _reader() -> None:
        assert proc.stdout is not None
        try:
            while True:
                line_b = proc.stdout.readline()
                if not line_b:
                    err_box.append(McpProtocolError("MCP stdio server closed stdout before replying."))
                    return
                line_s = line_b.decode("utf-8", errors="replace").strip()
                if not line_s:
                    continue
                if line_s.lower().startswith("content-length:"):
                    length = int(line_s.split(":", 1)[1].strip())
                    # Consume remaining headers until blank line
                    while True:
                        hdr = proc.stdout.readline()
                        if not hdr or hdr in (b"\r\n", b"\n"):
                            break
                    body = proc.stdout.read(length).decode("utf-8", errors="replace")
                    obj = json.loads(body)
                else:
                    try:
                        obj = json.loads(line_s)
                    except json.JSONDecodeError:
                        # Skip non-JSON log lines emitted to stdout
                        continue
                if isinstance(obj, dict) and obj.get("id") == expected_id:
                    result_box.append(obj)
                    return
        except Exception as exc:  # noqa: BLE001
            err_box.append(exc)

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    remaining = max(0.05, deadline - time.monotonic())
    t.join(timeout=remaining)
    if t.is_alive():
        raise TimeoutError(f"MCP stdio server timed out waiting for JSON-RPC response id={expected_id}.")
    if err_box:
        raise err_box[0]
    if not result_box:
        raise McpProtocolError("MCP stdio server exited without sending a response.")
    return _unwrap_jsonrpc(result_box[0])


def _stdio_rpc_session(
    server: McpServerConfig,
    method: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    if not server.command or not server.command.strip():
        raise ValueError("Stdio MCP server requires a non-empty 'command'.")
    cmd = [server.command.strip(), *[str(a) for a in (server.args or [])]]
    proc_env = os.environ.copy()
    for k, v in (server.env or {}).items():
        if k:
            proc_env[str(k)] = str(v)

    deadline = time.monotonic() + float(server.timeout_s)
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=proc_env,
        )
    except OSError as exc:
        raise McpProtocolError(f"Failed to launch MCP stdio server {cmd[0]!r}: {exc}") from exc

    try:
        assert proc.stdin is not None
        init_msg = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": _CLIENT_INFO,
                },
            }
        )
        proc.stdin.write((init_msg + "\n").encode("utf-8"))
        proc.stdin.flush()
        _read_stdio_message(proc, deadline, expected_id=1)

        notif_msg = json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
        proc.stdin.write((notif_msg + "\n").encode("utf-8"))
        proc.stdin.flush()

        req_msg = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": method,
                "params": params,
            }
        )
        proc.stdin.write((req_msg + "\n").encode("utf-8"))
        proc.stdin.flush()
        return _read_stdio_message(proc, deadline, expected_id=2)
    finally:
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)


def _rpc_call(server: McpServerConfig, method: str, params: dict[str, Any]) -> dict[str, Any]:
    if server.transport == "http":
        return _http_rpc_session(server, method, params)
    if server.transport == "stdio":
        return _stdio_rpc_session(server, method, params)
    raise ValueError(f"Unsupported MCP transport: {server.transport!r}")


def discover_mcp_tools(project_dir: Path, server_id: str) -> dict[str, Any]:
    """Connect to a configured MCP server, run initialize + tools/list, and cache results."""
    server = get_mcp_server(project_dir, server_id)
    t0 = time.perf_counter()
    now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    try:
        res = _rpc_call(server, "tools/list", {})
        raw_tools = res.get("tools") or []
        if not isinstance(raw_tools, list):
            raise McpProtocolError("MCP tools/list result did not include a tools array.")
        tools = [dict(t) for t in raw_tools if isinstance(t, Mapping) and t.get("name")]
        updated = server.model_copy(
            update={
                "tools": tools,
                "last_status": "connected",
                "last_error": None,
                "last_checked_at": now_iso,
            }
        )
        servers = [updated if s.id == server.id else s for s in load_mcp_servers(project_dir)]
        save_mcp_servers(project_dir, servers)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": True,
            "server": updated.to_public_dict(),
            "tools": tools,
            "openai_tools": [mcp_tool_to_openai(t) for t in tools],
            "latency_ms": latency_ms,
        }
    except Exception as exc:  # noqa: BLE001
        updated = server.model_copy(
            update={
                "last_status": "error",
                "last_error": str(exc),
                "last_checked_at": now_iso,
            }
        )
        servers = [updated if s.id == server.id else s for s in load_mcp_servers(project_dir)]
        save_mcp_servers(project_dir, servers)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": False,
            "server": updated.to_public_dict(),
            "tools": updated.tools,
            "openai_tools": [mcp_tool_to_openai(t) for t in updated.tools],
            "latency_ms": latency_ms,
            "error": str(exc),
        }


def call_mcp_tool(
    project_dir: Path,
    server_id: str,
    tool_name: str,
    arguments: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a tool via MCP JSON-RPC ``tools/call`` with safe timeout and structured result."""
    server = get_mcp_server(project_dir, server_id)
    t0 = time.perf_counter()
    try:
        res = _rpc_call(
            server,
            "tools/call",
            {
                "name": str(tool_name),
                "arguments": dict(arguments or {}),
            },
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        content_text = format_mcp_call_content(res)
        is_error = bool(res.get("isError", False))
        return {
            "ok": not is_error,
            "server_id": server.id,
            "server_name": server.name,
            "tool_name": str(tool_name),
            "result": res,
            "content_text": content_text,
            "is_error": is_error,
            "latency_ms": latency_ms,
            "error": content_text if is_error else None,
        }
    except Exception as exc:  # noqa: BLE001
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": False,
            "server_id": server.id,
            "server_name": server.name,
            "tool_name": str(tool_name),
            "result": None,
            "content_text": json.dumps({"error": str(exc)}, ensure_ascii=False),
            "is_error": True,
            "latency_ms": latency_ms,
            "error": str(exc),
        }


__all__ = [
    "McpProtocolError",
    "McpServerConfig",
    "call_mcp_tool",
    "delete_mcp_server",
    "discover_mcp_tools",
    "format_mcp_call_content",
    "get_mcp_server",
    "load_mcp_servers",
    "mcp_tool_to_openai",
    "save_mcp_servers",
    "upsert_mcp_server",
]
