"""Transparent ASGI HTTP and WebSocket reverse proxy for per-client remote FIT node routing."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from urllib.parse import parse_qsl, urlencode

import httpx
import websockets
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send
from starlette.websockets import WebSocket, WebSocketDisconnect
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import InvalidStatus, WebSocketException

from fit.server.nodes import LOCAL_NODE_ID, NodeRecord, NodeRegistry
from fit.server.security import (
    CLIENT_ID_HEADER,
    PROXY_HOP_HEADER,
    TARGET_NODE_COOKIE_NAME,
    TARGET_NODE_HEADER,
    parse_cookies,
    redact_secrets,
)

logger = logging.getLogger(__name__)

# Routes that ALWAYS execute on the local control plane (never proxied to remote nodes).
LOCAL_ONLY_API_PREFIXES: tuple[str, ...] = (
    "/api/server/nodes",
    "/api/server/cluster",
    "/api/server/target",
    "/api/server/auth",
    "/api/server/local",
)

_HOP_BY_HOP_REQUEST_HEADERS = frozenset(
    {
        "host",
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "content-length",
        # Strip browser-local credentials and routing metadata before forwarding upstream
        "authorization",
        "x-fit-provider-key",
        "cookie",
        "origin",
        "referer",
        TARGET_NODE_HEADER,
        CLIENT_ID_HEADER,
    }
)

_HOP_BY_HOP_RESPONSE_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "content-encoding",
        "content-length",
        "set-cookie",
    }
)


def is_local_only_api_path(path: str) -> bool:
    for prefix in LOCAL_ONLY_API_PREFIXES:
        if path == prefix or path.startswith(prefix + "/"):
            return True
    return False


def _headers_from_scope(scope: Scope) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw_k, raw_v in scope.get("headers") or ():
        k = raw_k.decode("latin-1").lower()
        v = raw_v.decode("latin-1")
        if k in out and k == "cookie":
            out[k] = f"{out[k]}; {v}"
        else:
            out[k] = v
    return out


def resolve_target_node_id(
    scope: Scope,
    registry: NodeRegistry,
    *,
    is_websocket: bool = False,
) -> str:
    """Resolve the per-client target node ID with strict per-tab header/query precedence."""
    headers = _headers_from_scope(scope)
    query_str = bytes(scope.get("query_string") or b"").decode("utf-8", errors="replace")
    query_params = dict(parse_qsl(query_str, keep_blank_values=True)) if query_str else {}

    if is_websocket:
        q_node = (query_params.get("node") or "").strip()
        if q_node:
            return q_node

    h_node = (headers.get(TARGET_NODE_HEADER) or "").strip()
    if h_node:
        return h_node

    cid = ((query_params.get("client_id") or "").strip() if is_websocket else "") or (
        headers.get(CLIENT_ID_HEADER) or ""
    ).strip()
    if cid:
        return registry.get_client_target(cid)

    cookies = parse_cookies(headers.get("cookie"))
    c_node = (cookies.get(TARGET_NODE_COOKIE_NAME) or "").strip()
    if c_node:
        return c_node

    return LOCAL_NODE_ID


def _strip_routing_query_params(query_bytes: bytes) -> str:
    if not query_bytes:
        return ""
    raw = query_bytes.decode("utf-8", errors="replace")
    filtered = [
        (k, v)
        for k, v in parse_qsl(raw, keep_blank_values=True)
        if k.lower() not in ("node", "client_id")
    ]
    return urlencode(filtered, doseq=True)


async def _iter_request_body(receive: Receive) -> AsyncIterator[bytes]:
    while True:
        event = await receive()
        msg_type = event.get("type")
        if msg_type == "http.request":
            body = event.get("body", b"")
            if body:
                yield body
            if not event.get("more_body", False):
                break
        elif msg_type == "http.disconnect":
            break


class RemoteProxyMiddleware:
    """Proxies `/api/*` and `/ws/*` to the requesting client's chosen remote FIT server node."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    def _get_registry(self, scope: Scope) -> NodeRegistry | None:
        app_obj = scope.get("app")
        state = getattr(getattr(app_obj, "state", None), "fit", None)
        reg = getattr(state, "nodes", None)
        return reg if isinstance(reg, NodeRegistry) else None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        scope_type = scope.get("type")
        if scope_type not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", ""))
        registry = self._get_registry(scope)
        if registry is None:
            await self.app(scope, receive, send)
            return

        if scope_type == "http":
            if not path.startswith("/api/") or is_local_only_api_path(path):
                await self.app(scope, receive, send)
                return
            target_id = resolve_target_node_id(scope, registry, is_websocket=False)
            if target_id == LOCAL_NODE_ID:
                await self.app(scope, receive, send)
                return
            await self._proxy_http(scope, receive, send, registry, target_id)
            return

        # WebSocket
        if not path.startswith("/ws/"):
            await self.app(scope, receive, send)
            return
        target_id = resolve_target_node_id(scope, registry, is_websocket=True)
        if target_id == LOCAL_NODE_ID:
            await self.app(scope, receive, send)
            return
        await self._proxy_websocket(scope, receive, send, registry, target_id)

    async def _proxy_http(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
        registry: NodeRegistry,
        target_id: str,
    ) -> None:
        headers = _headers_from_scope(scope)
        try:
            hop = int(headers.get(PROXY_HOP_HEADER, "0"))
        except ValueError:
            hop = 1
        if hop >= 1:
            resp = JSONResponse(
                status_code=508,
                content={
                    "error": "ProxyLoopDetected",
                    "detail": "Refused recursive FIT proxy hop to prevent an infinite request loop.",
                },
            )
            await resp(scope, receive, send)
            return

        node = registry.get_node(target_id)
        if node is None:
            resp = JSONResponse(
                status_code=404,
                content={
                    "error": "UnknownTargetNode",
                    "detail": f"Selected FIT server node {target_id!r} was not found. Switch back to Local.",
                },
            )
            await resp(scope, receive, send)
            return

        path = str(scope.get("path", ""))
        query_bytes = bytes(scope.get("query_string") or b"")
        upstream_url = node.url + path
        if query_bytes:
            upstream_url += "?" + query_bytes.decode("utf-8", errors="replace")

        upstream_headers: list[tuple[str, str]] = []
        for raw_k, raw_v in scope.get("headers") or ():
            k_low = raw_k.decode("latin-1").lower()
            if k_low in _HOP_BY_HOP_REQUEST_HEADERS:
                continue
            upstream_headers.append((raw_k.decode("latin-1"), raw_v.decode("latin-1")))
        upstream_headers.append((PROXY_HOP_HEADER, str(hop + 1)))
        for k, v in node.auth_headers().items():
            upstream_headers.append((k, v))

        method = str(scope.get("method", "GET")).upper()
        timeout = httpx.Timeout(connect=10.0, read=300.0, write=300.0, pool=10.0)
        tokens_to_scrub = [node.token] if node.token else []

        try:
            async with httpx.AsyncClient(
                verify=node.ssl_verify_arg(),
                timeout=timeout,
                follow_redirects=False,
            ) as client:
                body_arg = (
                    _iter_request_body(receive)
                    if method not in ("GET", "HEAD", "OPTIONS")
                    else None
                )
                async with client.stream(
                    method,
                    upstream_url,
                    headers=upstream_headers,
                    content=body_arg,
                ) as upstream_resp:
                    resp_headers: list[tuple[bytes, bytes]] = []
                    for k, v in upstream_resp.headers.multi_items():
                        if k.lower() in _HOP_BY_HOP_RESPONSE_HEADERS:
                            continue
                        resp_headers.append((k.encode("latin-1"), v.encode("latin-1")))
                    resp_headers.append((b"x-fit-proxied-node", node.id.encode("latin-1")))

                    await send(
                        {
                            "type": "http.response.start",
                            "status": upstream_resp.status_code,
                            "headers": resp_headers,
                        }
                    )
                    async for chunk in upstream_resp.aiter_bytes():
                        if chunk:
                            await send(
                                {
                                    "type": "http.response.body",
                                    "body": chunk,
                                    "more_body": True,
                                }
                            )
                    await send({"type": "http.response.body", "body": b"", "more_body": False})
        except httpx.TimeoutException as exc:
            msg = redact_secrets(str(exc), tokens_to_scrub)
            resp = JSONResponse(
                status_code=504,
                content={
                    "error": "RemoteServerTimeout",
                    "detail": f"FIT server {node.name!r} timed out: {msg}",
                    "node_id": node.id,
                },
            )
            await resp(scope, receive, send)
        except httpx.HTTPError as exc:
            msg = redact_secrets(str(exc), tokens_to_scrub)
            resp = JSONResponse(
                status_code=502,
                content={
                    "error": "RemoteServerUnreachable",
                    "detail": f"Failed to reach FIT server {node.name!r} ({node.url}): {msg}",
                    "node_id": node.id,
                },
            )
            await resp(scope, receive, send)

    async def _proxy_websocket(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
        registry: NodeRegistry,
        target_id: str,
    ) -> None:
        headers = _headers_from_scope(scope)
        try:
            hop = int(headers.get(PROXY_HOP_HEADER, "0"))
        except ValueError:
            hop = 1
        if hop >= 1:
            await send({"type": "websocket.close", "code": 4508, "reason": "Proxy loop detected"})
            return

        node: NodeRecord | None = registry.get_node(target_id)
        if node is None:
            await send(
                {"type": "websocket.close", "code": 4404, "reason": "Unknown target FIT server"}
            )
            return

        path = str(scope.get("path", "/ws/stream"))
        clean_query = _strip_routing_query_params(bytes(scope.get("query_string") or b""))
        upstream_url = node.ws_url(path, clean_query)
        upstream_headers = {**node.auth_headers(), PROXY_HOP_HEADER: str(hop + 1)}
        ssl_ctx = node.ws_ssl_context()
        connect_kwargs: dict[str, object] = {
            "additional_headers": upstream_headers,
            "open_timeout": 10.0,
            "ping_interval": 20.0,
            "ping_timeout": 20.0,
            "max_size": 16 * 1024 * 1024,
        }
        if ssl_ctx is not None:
            connect_kwargs["ssl"] = ssl_ctx

        tokens_to_scrub = [node.token] if node.token else []

        try:
            upstream_cm = ws_connect(upstream_url, **connect_kwargs)  # type: ignore[arg-type]
            upstream_ws = await upstream_cm.__aenter__()
        except InvalidStatus as exc:
            status_code = getattr(getattr(exc, "response", None), "status_code", 502)
            close_code = 4401 if status_code in (401, 403) else 4502
            reason = (
                "Remote server rejected WebSocket authentication"
                if close_code == 4401
                else f"Remote WebSocket handshake failed (HTTP {status_code})"
            )
            await send({"type": "websocket.close", "code": close_code, "reason": reason})
            return
        except (OSError, WebSocketException, TimeoutError) as exc:
            logger.debug(
                "WebSocket proxy connect failed for %s: %s",
                node.id,
                redact_secrets(str(exc), tokens_to_scrub),
            )
            await send(
                {
                    "type": "websocket.close",
                    "code": 4502,
                    "reason": f"Remote server {node.name!r} WebSocket unreachable"[:120],
                }
            )
            return

        client_ws = WebSocket(scope=scope, receive=receive, send=send)
        try:
            await client_ws.accept()

            async def _upstream_to_client() -> None:
                try:
                    async for msg in upstream_ws:
                        if isinstance(msg, bytes):
                            await client_ws.send_bytes(msg)
                        else:
                            await client_ws.send_text(str(msg))
                except (websockets.ConnectionClosed, WebSocketDisconnect, RuntimeError):
                    pass

            async def _client_to_upstream() -> None:
                try:
                    while True:
                        msg = await client_ws.receive()
                        mtype = msg.get("type")
                        if mtype == "websocket.disconnect":
                            break
                        if msg.get("text") is not None:
                            await upstream_ws.send(msg["text"])
                        elif msg.get("bytes") is not None:
                            await upstream_ws.send(msg["bytes"])
                except (WebSocketDisconnect, websockets.ConnectionClosed, RuntimeError):
                    pass

            t_up = asyncio.create_task(_upstream_to_client())
            t_dn = asyncio.create_task(_client_to_upstream())
            done, pending = await asyncio.wait({t_up, t_dn}, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, *done, return_exceptions=True)
        finally:
            with contextlib.suppress(Exception):
                await upstream_cm.__aexit__(None, None, None)
            with contextlib.suppress(Exception):
                await client_ws.close()


__all__ = [
    "LOCAL_ONLY_API_PREFIXES",
    "RemoteProxyMiddleware",
    "is_local_only_api_path",
    "resolve_target_node_id",
]
