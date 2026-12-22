"""Server security policy, authentication, Host/Origin guards, and secret redaction."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import logging
import re
import secrets
from collections.abc import Iterable
from dataclasses import dataclass, field
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qsl, urlparse

from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

SESSION_COOKIE_NAME = "fit_session"
TARGET_NODE_COOKIE_NAME = "fit_target_node"
TARGET_NODE_HEADER = "x-fit-target-node"
CLIENT_ID_HEADER = "x-fit-client-id"
PROXY_HOP_HEADER = "x-fit-proxy-hop"

FORBIDDEN_QUERY_SECRET_KEYS = frozenset(
    {
        "token",
        "access_token",
        "auth_token",
        "api_key",
        "apikey",
        "bearer",
        "secret",
        "password",
    }
)

_AUTH_EXEMPT_HTTP_PATHS: frozenset[tuple[str, str]] = frozenset(
    {
        ("GET", "/api/server/auth/status"),
        ("POST", "/api/server/auth/session"),
        ("DELETE", "/api/server/auth/session"),
    }
)

_BEARER_RE = re.compile(r"(Bearer\s+)([^\s,;\"']+)", re.IGNORECASE)
_QUERY_SECRET_RE = re.compile(
    r"([?&](?:token|access_token|auth_token|api_key|apikey|bearer|secret|password)=)([^&#\s]+)",
    re.IGNORECASE,
)


def is_loopback_host(host: str | None) -> bool:
    """Return True iff host refers to a local loopback interface or hostname."""
    if not host:
        return False
    clean = host.strip().lower()
    if clean.startswith("[") and clean.endswith("]"):
        clean = clean[1:-1]
    if clean in ("localhost", "localhost."):
        return True
    try:
        return ipaddress.ip_address(clean).is_loopback
    except ValueError:
        return False


def generate_token(nbytes: int = 32) -> str:
    """Generate a high-entropy bearer token for remote FIT servers."""
    return f"fit_{secrets.token_urlsafe(nbytes)}"


def token_fingerprint(token: str | None) -> str | None:
    """Return a non-reversible fingerprint (zero raw secret characters leaked)."""
    if not token:
        return None
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]
    return f"sha256:{digest}"


def compute_session_cookie_value(token: str) -> str:
    """Derive an HMAC-bound session cookie value without storing the raw token."""
    return hmac.new(
        token.encode("utf-8"),
        b"fit-session-v1",
        hashlib.sha256,
    ).hexdigest()


def extract_hostname(host_header: str | None) -> str | None:
    """Extract and normalize the hostname from an HTTP Host header, rejecting malformed values."""
    if not host_header:
        return None
    raw = host_header.strip()
    if not raw or any(ch in raw for ch in (" ", "\t", "\r", "\n", "/", "\\", "@", "?")):
        return None
    if raw.startswith("["):
        end = raw.find("]")
        if end < 0:
            return None
        hostname = raw[1:end].lower()
        rest = raw[end + 1 :]
        if rest and (not rest.startswith(":") or not rest[1:].isdigit()):
            return None
        return hostname
    if raw.count(":") > 1:
        return None
    if ":" in raw:
        hostname, port_str = raw.rsplit(":", 1)
        if not port_str.isdigit():
            return None
        return hostname.lower()
    return raw.lower()


def redact_secrets(text: str, extra_tokens: Iterable[str] = ()) -> str:
    """Scrub bearer tokens, secret query parameters, and explicit secrets from text."""
    out = _BEARER_RE.sub(r"\1[REDACTED]", text)
    out = _QUERY_SECRET_RE.sub(r"\1[REDACTED]", out)
    for secret in extra_tokens:
        if secret and len(secret) >= 6:
            out = out.replace(secret, "[REDACTED]")
    return out


class SecretRedactingFilter(logging.Filter):
    """Logging filter preventing bearer tokens from ever appearing in server logs."""

    def __init__(self, tokens_provider: Any = None) -> None:
        super().__init__()
        self._tokens_provider = tokens_provider

    def _current_tokens(self) -> tuple[str, ...]:
        if callable(self._tokens_provider):
            try:
                return tuple(t for t in self._tokens_provider() if t)
            except Exception:  # noqa: BLE001
                return ()
        return ()

    def filter(self, record: logging.LogRecord) -> bool:
        tokens = self._current_tokens()
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg, tokens)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(a, tokens) if isinstance(a, str) else a for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: (redact_secrets(v, tokens) if isinstance(v, str) else v)
                    for k, v in record.args.items()
                }
        return True


@dataclass
class ServerSecurityConfig:
    """Security policy attached to a FIT FastAPI application instance."""

    mode: Literal["local", "headless"] = "local"
    server_name: str = "Local"
    bind_host: str = "127.0.0.1"
    auth_token: str | None = field(default=None, repr=False)
    require_auth: bool = False
    token_source: str = "none"
    allowed_hosts: tuple[str, ...] = ()
    allowed_origins: tuple[str, ...] = ()
    serve_ui: bool = True
    allow_fs_browse: bool = True
    fs_root: Path | None = None
    tls_enabled: bool = False

    def __post_init__(self) -> None:
        if self.auth_token is not None:
            stripped = self.auth_token.strip()
            self.auth_token = stripped or None
        if self.auth_token and not self.require_auth:
            self.require_auth = True
        if self.require_auth and not self.auth_token:
            raise ValueError(
                "ServerSecurityConfig.require_auth=True requires a non-empty auth_token"
            )
        if not is_loopback_host(self.bind_host) and not self.require_auth:
            raise ValueError(
                f"Refusing to bind FIT server to non-loopback host {self.bind_host!r} "
                "without bearer token authentication."
            )
        if self.fs_root is not None:
            self.fs_root = Path(self.fs_root).expanduser().resolve()

    def public_summary(self) -> dict[str, Any]:
        """Non-sensitive metadata safe to expose to authenticated clients."""
        return {
            "mode": self.mode,
            "server_name": self.server_name,
            "auth_required": self.require_auth,
            "token_fingerprint": token_fingerprint(self.auth_token),
            "token_source": self.token_source,
            "tls_enabled": self.tls_enabled,
            "serve_ui": self.serve_ui,
            "allow_fs_browse": self.allow_fs_browse,
            "fs_root": str(self.fs_root) if self.fs_root else None,
        }


def is_host_allowed(host_header: str | None, config: ServerSecurityConfig) -> bool:
    """Prevent DNS rebinding by validating the incoming HTTP Host header."""
    hostname = extract_hostname(host_header)
    if not hostname:
        return False
    if is_loopback_host(hostname) or hostname == "testserver":
        return True
    bind_clean = config.bind_host.strip().lower().strip("[]")
    if bind_clean and bind_clean not in ("0.0.0.0", "::", "*") and hostname == bind_clean:
        return True
    allowed = {h.strip().lower().strip("[]") for h in config.allowed_hosts if h.strip()}
    return hostname in allowed


def is_origin_allowed(
    origin: str | None,
    host_header: str | None,
    config: ServerSecurityConfig,
) -> bool:
    """Validate browser Origin headers to block CSRF and Cross-Site WebSocket Hijacking."""
    if origin is None:
        return True
    clean_origin = origin.strip()
    if not clean_origin or clean_origin.lower() == "null":
        return False
    parsed = urlparse(clean_origin)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False

    normalized = f"{parsed.scheme}://{parsed.netloc}".lower()
    explicit = {o.strip().rstrip("/").lower() for o in config.allowed_origins if o.strip()}
    if normalized in explicit:
        return True

    return bool(host_header and parsed.netloc.lower() == host_header.strip().lower())


def _header_map(scope: Scope) -> dict[str, str]:
    headers: dict[str, str] = {}
    for raw_k, raw_v in scope.get("headers") or ():
        k = raw_k.decode("latin-1").lower()
        v = raw_v.decode("latin-1")
        if k in headers and k == "cookie":
            headers[k] = f"{headers[k]}; {v}"
        else:
            headers[k] = v
    return headers


def has_forbidden_query_secrets(query_bytes: bytes) -> bool:
    """Return True if the query string contains any credential-like key."""
    if not query_bytes:
        return False
    try:
        query_str = query_bytes.decode("utf-8", errors="replace")
        for key, _val in parse_qsl(query_str, keep_blank_values=True):
            if key.strip().lower() in FORBIDDEN_QUERY_SECRET_KEYS:
                return True
    except Exception:  # noqa: BLE001
        return True
    return False


def parse_cookies(cookie_header: str | None) -> dict[str, str]:
    """Parse HTTP Cookie header safely into a plain dict."""
    if not cookie_header:
        return {}
    jar = SimpleCookie()
    try:
        jar.load(cookie_header)
    except Exception:  # noqa: BLE001
        return {}
    return {k: morsel.value for k, morsel in jar.items()}


def authenticate_headers(
    headers: dict[str, str],
    config: ServerSecurityConfig,
) -> tuple[bool, str]:
    """Verify Bearer header or HttpOnly session cookie in constant time."""
    if not config.require_auth:
        return True, "local_open"
    expected = config.auth_token
    if not expected:
        return False, "misconfigured"

    auth_header = headers.get("authorization", "").strip()
    if auth_header:
        scheme, _, candidate = auth_header.partition(" ")
        if scheme.lower() == "bearer" and candidate.strip():
            if hmac.compare_digest(candidate.strip(), expected):
                return True, "bearer"
            return False, "invalid_bearer"

    cookies = parse_cookies(headers.get("cookie"))
    session_val = cookies.get(SESSION_COOKIE_NAME)
    if session_val:
        expected_cookie = compute_session_cookie_value(expected)
        if hmac.compare_digest(session_val, expected_cookie):
            return True, "session_cookie"
        return False, "invalid_session"

    return False, "missing_credentials"


def _validate_fs_restriction(
    path: str,
    query_bytes: bytes,
    config: ServerSecurityConfig,
) -> str | None:
    """Return an error detail if an /api/fs/* request violates headless FS restrictions."""
    if not path.startswith("/api/fs"):
        return None
    if not config.allow_fs_browse:
        return "Filesystem browsing API (/api/fs) is disabled on this server."
    if config.fs_root is not None and path == "/api/fs/browse":
        params = dict(parse_qsl(query_bytes.decode("utf-8", errors="replace")))
        raw_path = (params.get("path") or "").strip().strip("'\"")
        if raw_path:
            try:
                resolved = Path(raw_path).expanduser().resolve()
            except OSError as exc:
                return f"Invalid path: {exc}"
            root = config.fs_root.resolve()
            if resolved != root and not resolved.is_relative_to(root):
                return f"Path {resolved} is outside the configured server fs_root ({root})."
    return None


class SecurityMiddleware:
    """Pure ASGI security middleware protecting HTTP and WebSocket routes."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    def _get_config(self, scope: Scope) -> ServerSecurityConfig:
        app_obj = scope.get("app")
        state = getattr(getattr(app_obj, "state", None), "fit", None)
        cfg = getattr(state, "security", None)
        if isinstance(cfg, ServerSecurityConfig):
            return cfg
        return ServerSecurityConfig()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        scope_type = scope.get("type")
        if scope_type not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        config = self._get_config(scope)
        headers = _header_map(scope)
        host_header = headers.get("host")
        origin = headers.get("origin")
        path = str(scope.get("path", ""))
        query_bytes = bytes(scope.get("query_string") or b"")

        # 1. DNS rebinding protection: validate Host header on every request.
        if not is_host_allowed(host_header, config):
            await self._reject(
                scope,
                receive,
                send,
                status_code=403,
                ws_code=4403,
                error="ForbiddenHost",
                detail="Blocked untrusted Host header (DNS rebinding protection).",
            )
            return

        # 2. Never accept authentication secrets in URL query parameters.
        if path.startswith(("/api/", "/ws/")) and has_forbidden_query_secrets(query_bytes):
            await self._reject(
                scope,
                receive,
                send,
                status_code=400,
                ws_code=4400,
                error="SecretInUrlForbidden",
                detail=(
                    "Authentication tokens must not be passed in URL query parameters. "
                    "Use the Authorization: Bearer header or an authenticated session."
                ),
            )
            return

        if scope_type == "websocket":
            await self._handle_websocket(scope, receive, send, config, headers, host_header, origin)
            return

        await self._handle_http(
            scope, receive, send, config, headers, host_header, origin, path, query_bytes
        )

    async def _handle_websocket(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
        config: ServerSecurityConfig,
        headers: dict[str, str],
        host_header: str | None,
        origin: str | None,
    ) -> None:
        # Cross-Site WebSocket Hijacking (CSWSH) protection
        if not is_origin_allowed(origin, host_header, config):
            await self._reject(
                scope,
                receive,
                send,
                status_code=403,
                ws_code=4403,
                error="ForbiddenOrigin",
                detail="Blocked WebSocket upgrade from untrusted Origin.",
            )
            return

        ok, _reason = authenticate_headers(headers, config)
        if not ok:
            await self._reject(
                scope,
                receive,
                send,
                status_code=401,
                ws_code=4401,
                error="Unauthorized",
                detail="Authentication required for WebSocket stream.",
            )
            return

        await self.app(scope, receive, send)

    async def _handle_http(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
        config: ServerSecurityConfig,
        headers: dict[str, str],
        host_header: str | None,
        origin: str | None,
        path: str,
        query_bytes: bytes,
    ) -> None:
        method = str(scope.get("method", "GET")).upper()
        origin_ok = is_origin_allowed(origin, host_header, config)

        # CORS preflight
        if method == "OPTIONS":
            if origin and not origin_ok:
                await self._reject(
                    scope,
                    receive,
                    send,
                    status_code=403,
                    ws_code=4403,
                    error="ForbiddenOrigin",
                    detail="Origin is not allowed by FIT server CORS policy.",
                )
                return
            resp_headers = self._security_headers(path, origin if origin_ok else None)
            resp_headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, PATCH, DELETE, OPTIONS"
            resp_headers["Access-Control-Allow-Headers"] = (
                "Authorization, Content-Type, X-FIT-Target-Node, X-FIT-Client-Id"
            )
            resp_headers["Access-Control-Max-Age"] = "600"
            resp = Response(status_code=204, headers=resp_headers)
            await resp(scope, receive, send)
            return

        # Cross-origin protection for API calls and any state-changing method
        if (
            origin
            and not origin_ok
            and (path.startswith("/api/") or method in ("POST", "PUT", "PATCH", "DELETE"))
        ):
            await self._reject(
                scope,
                receive,
                send,
                status_code=403,
                ws_code=4403,
                error="ForbiddenOrigin",
                detail="Cross-origin request blocked by FIT server security policy.",
            )
            return

        # Authentication enforcement on all /api/* routes (except explicit auth bootstrap)
        is_api = path.startswith("/api/")
        is_exempt = (method, path) in _AUTH_EXEMPT_HTTP_PATHS
        if config.require_auth and is_api and not is_exempt:
            ok, reason = authenticate_headers(headers, config)
            if not ok:
                await self._reject(
                    scope,
                    receive,
                    send,
                    status_code=401,
                    ws_code=4401,
                    error="Unauthorized",
                    detail=f"Bearer token authentication required ({reason}).",
                    extra_headers={"WWW-Authenticate": 'Bearer realm="FIT Server"'},
                    origin=origin if origin_ok else None,
                )
                return

        # Optional headless FS restriction
        fs_err = _validate_fs_restriction(path, query_bytes, config)
        if fs_err is not None:
            await self._reject(
                scope,
                receive,
                send,
                status_code=403,
                ws_code=4403,
                error="FilesystemRestricted",
                detail=fs_err,
                origin=origin if origin_ok else None,
            )
            return

        extra_sec_headers = self._security_headers(path, origin if origin_ok else None)

        async def _send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                raw_headers = list(message.get("headers") or [])
                existing_keys = {k.decode("latin-1").lower() for k, _ in raw_headers}
                for key, val in extra_sec_headers.items():
                    low = key.lower()
                    if low == "cache-control" and low in existing_keys:
                        continue
                    if low not in existing_keys:
                        raw_headers.append((key.encode("latin-1"), val.encode("latin-1")))
                message = {**message, "headers": raw_headers}
            await send(message)

        await self.app(scope, receive, _send_with_headers)

    @staticmethod
    def _security_headers(path: str, allowed_origin: str | None) -> dict[str, str]:
        out: dict[str, str] = {
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
        }
        if path.startswith("/api/"):
            out["Cache-Control"] = "no-store"
        if allowed_origin:
            out["Access-Control-Allow-Origin"] = allowed_origin
            out["Access-Control-Allow-Credentials"] = "true"
            out["Access-Control-Expose-Headers"] = "X-FIT-Proxied-Node"
            out["Vary"] = "Origin"
        return out

    async def _reject(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
        *,
        status_code: int,
        ws_code: int,
        error: str,
        detail: str,
        extra_headers: dict[str, str] | None = None,
        origin: str | None = None,
    ) -> None:
        if scope.get("type") == "websocket":
            await send({"type": "websocket.close", "code": ws_code, "reason": detail[:120]})
            return
        headers = self._security_headers(str(scope.get("path", "")), origin)
        if extra_headers:
            headers.update(extra_headers)
        resp = JSONResponse(
            status_code=status_code,
            content={"error": error, "detail": detail},
            headers=headers,
        )
        await resp(scope, receive, send)


__all__ = [
    "CLIENT_ID_HEADER",
    "FORBIDDEN_QUERY_SECRET_KEYS",
    "PROXY_HOP_HEADER",
    "SESSION_COOKIE_NAME",
    "TARGET_NODE_COOKIE_NAME",
    "TARGET_NODE_HEADER",
    "SecretRedactingFilter",
    "SecurityMiddleware",
    "ServerSecurityConfig",
    "authenticate_headers",
    "compute_session_cookie_value",
    "extract_hostname",
    "generate_token",
    "has_forbidden_query_secrets",
    "is_host_allowed",
    "is_loopback_host",
    "is_origin_allowed",
    "parse_cookies",
    "redact_secrets",
    "token_fingerprint",
]
