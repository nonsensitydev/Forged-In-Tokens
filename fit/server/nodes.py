"""Persistent server-side registry for named remote FIT nodes and per-client targets."""

from __future__ import annotations

import json
import os
import ssl
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from fit.server.security import is_loopback_host, token_fingerprint

LOCAL_NODE_ID = "local"
TransportKind = Literal["ssh_tunnel", "https", "http_local", "custom"]
_VALID_TRANSPORTS: frozenset[str] = frozenset({"ssh_tunnel", "https", "http_local", "custom"})
_MAX_CLIENT_TARGETS = 512


def validate_node_url(raw_url: str) -> tuple[str, str | None]:
    """Normalize and validate a FIT server base URL, forbidding credentials or query strings."""
    cleaned = (raw_url or "").strip().rstrip("/")
    if not cleaned:
        raise ValueError("Server URL must not be empty.")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Server URL must use http:// or https://.")
    if not parsed.hostname:
        raise ValueError("Server URL must include a valid hostname or IP address.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(
            "Do not embed credentials in the server URL. Provide the bearer token separately."
        )
    if parsed.query or parsed.fragment:
        raise ValueError(
            "Server URL must not contain query parameters or fragments (secrets are forbidden in URLs)."
        )
    if parsed.path and parsed.path != "/":
        # Preserve optional reverse-proxy path prefix, stripped of trailing slash
        path = parsed.path.rstrip("/")
    else:
        path = ""
    normalized = f"{parsed.scheme}://{parsed.netloc}{path}"

    warning: str | None = None
    if parsed.scheme == "http" and not is_loopback_host(parsed.hostname):
        raise ValueError("For remote FIT nodes, use HTTPS or an SSH tunnel to a loopback port.")
    return normalized, warning


def _infer_transport(url: str, requested: str | None) -> TransportKind:
    if requested and requested in _VALID_TRANSPORTS:
        return requested  # type: ignore[return-value]
    parsed = urlparse(url)
    if parsed.scheme == "https":
        return "https"
    if is_loopback_host(parsed.hostname):
        return "ssh_tunnel"
    return "custom"


def _write_secure_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON with owner-only (0600) permissions on POSIX."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}")
    raw = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if os.name != "nt":
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, raw)
        finally:
            os.close(fd)
        os.chmod(tmp, 0o600)
    else:
        tmp.write_bytes(raw)
    os.replace(tmp, path)
    if os.name != "nt":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


@dataclass
class NodeRecord:
    """Internal representation of a named remote FIT server node."""

    id: str
    name: str
    url: str
    transport: TransportKind = "ssh_tunnel"
    token: str | None = field(default=None, repr=False)
    persist_token: bool = False
    tls_verify: bool = True
    ca_bundle: str | None = None
    ssh_hint: str | None = None
    tags: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    last_health: dict[str, Any] | None = None

    @property
    def security_warning(self) -> str | None:
        _, url_warn = validate_node_url(self.url)
        if url_warn:
            return url_warn
        parsed = urlparse(self.url)
        if parsed.scheme == "https" and not self.tls_verify:
            return "TLS certificate verification is disabled for this HTTPS server."
        return None

    def ssl_verify_arg(self) -> bool | str:
        """Value suitable for httpx.AsyncClient(verify=...)."""
        if not self.tls_verify:
            return False
        if self.ca_bundle:
            return self.ca_bundle
        return True

    def ws_ssl_context(self) -> ssl.SSLContext | None:
        """SSLContext for websockets client when connecting to wss:// endpoints."""
        parsed = urlparse(self.url)
        if parsed.scheme != "https":
            return None
        if not self.tls_verify:
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            return ctx
        if self.ca_bundle:
            return ssl.create_default_context(cafile=self.ca_bundle)
        return ssl.create_default_context()

    def ws_url(self, path: str, query: str = "") -> str:
        """Build upstream ws:// or wss:// URL for a given path (never embedding secrets)."""
        if self.url.startswith("https://"):
            base = "wss://" + self.url[len("https://") :]
        elif self.url.startswith("http://"):
            base = "ws://" + self.url[len("http://") :]
        else:
            raise ValueError(f"Unsupported node URL scheme: {self.url!r}")
        clean_path = path if path.startswith("/") else f"/{path}"
        return f"{base}{clean_path}" + (f"?{query}" if query else "")

    def auth_headers(self) -> dict[str, str]:
        if not self.token:
            return {}
        return {"Authorization": f"Bearer {self.token}"}

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize node metadata for API responses without ever exposing the raw token."""
        return {
            "id": self.id,
            "name": self.name,
            "url": self.url,
            "transport": self.transport,
            "is_local": False,
            "has_token": bool(self.token),
            "token_fingerprint": token_fingerprint(self.token),
            "persist_token": self.persist_token,
            "tls_verify": self.tls_verify,
            "ca_bundle": self.ca_bundle,
            "ssh_hint": self.ssh_hint,
            "tags": list(self.tags),
            "security_warning": self.security_warning,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "last_health": self.last_health,
        }

    def to_disk_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "url": self.url,
            "transport": self.transport,
            "token": self.token if self.persist_token else None,
            "persist_token": self.persist_token,
            "tls_verify": self.tls_verify,
            "ca_bundle": self.ca_bundle,
            "ssh_hint": self.ssh_hint,
            "tags": list(self.tags),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class NodeRegistry:
    """Thread-safe persistent registry of remote FIT servers and per-client target choices."""

    def __init__(self, store_path: Path | None = None) -> None:
        self.store_path = Path(store_path).resolve() if store_path is not None else None
        self._lock = threading.RLock()
        self._nodes: dict[str, NodeRecord] = {}
        self._client_targets: dict[str, str] = {}
        if self.store_path is not None:
            self._load()

    def _load(self) -> None:
        if self.store_path is None or not self.store_path.is_file():
            return
        try:
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        items = raw.get("nodes", []) if isinstance(raw, dict) else []
        if not isinstance(items, list):
            return
        for item in items:
            if not isinstance(item, dict):
                continue
            nid = str(item.get("id") or "").strip()
            name = str(item.get("name") or "").strip()
            raw_url = str(item.get("url") or "").strip()
            if not nid or nid == LOCAL_NODE_ID or not name or not raw_url:
                continue
            try:
                norm_url, _ = validate_node_url(raw_url)
            except ValueError:
                continue
            transport = _infer_transport(norm_url, item.get("transport"))
            tok = item.get("token")
            token_str = str(tok).strip() if isinstance(tok, str) and tok.strip() else None
            tags = [str(t).strip() for t in (item.get("tags") or []) if str(t).strip()]
            self._nodes[nid] = NodeRecord(
                id=nid,
                name=name,
                url=norm_url,
                transport=transport,
                token=token_str,
                persist_token=bool(item.get("persist_token", True)),
                tls_verify=bool(item.get("tls_verify", True)),
                ca_bundle=(str(item["ca_bundle"]).strip() or None)
                if item.get("ca_bundle")
                else None,
                ssh_hint=(str(item["ssh_hint"]).strip() or None) if item.get("ssh_hint") else None,
                tags=tags,
                created_at=float(item.get("created_at") or time.time()),
                updated_at=float(item.get("updated_at") or time.time()),
            )

    def _save_locked(self) -> None:
        if self.store_path is None:
            return
        payload = {
            "version": 1,
            "nodes": [n.to_disk_dict() for n in self._nodes.values()],
        }
        _write_secure_json(self.store_path, payload)

    def all_tokens(self) -> list[str]:
        with self._lock:
            return [n.token for n in self._nodes.values() if n.token]

    def list_nodes(self) -> list[NodeRecord]:
        with self._lock:
            return sorted(self._nodes.values(), key=lambda n: (n.created_at, n.name.lower()))

    def get_node(self, node_id: str) -> NodeRecord | None:
        with self._lock:
            return self._nodes.get(node_id)

    def add_node(
        self,
        *,
        name: str,
        url: str,
        token: str | None = None,
        persist_token: bool = False,
        transport: str | None = None,
        tls_verify: bool = True,
        ca_bundle: str | None = None,
        ssh_hint: str | None = None,
        tags: list[str] | None = None,
        node_id: str | None = None,
    ) -> NodeRecord:
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValueError("Server name must not be empty.")
        if clean_name.lower() == "local":
            raise ValueError("Server name 'Local' is reserved for this machine.")
        norm_url, _ = validate_node_url(url)
        clean_ca = (ca_bundle or "").strip() or None
        if clean_ca and not Path(clean_ca).expanduser().is_file():
            raise ValueError(f"CA bundle file not found: {clean_ca}")
        clean_token = (token or "").strip() or None
        clean_ssh = (ssh_hint or "").strip() or None
        clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()][:12]
        resolved_transport = _infer_transport(norm_url, transport)
        now = time.time()

        with self._lock:
            for existing in self._nodes.values():
                if existing.name.lower() == clean_name.lower():
                    raise ValueError(f"A server named {clean_name!r} already exists.")
            nid = (node_id or "").strip() or f"node_{uuid.uuid4().hex[:8]}"
            if nid == LOCAL_NODE_ID or nid in self._nodes:
                raise ValueError(f"Server node ID {nid!r} is already in use or reserved.")
            rec = NodeRecord(
                id=nid,
                name=clean_name,
                url=norm_url,
                transport=resolved_transport,
                token=clean_token,
                persist_token=bool(persist_token),
                tls_verify=bool(tls_verify),
                ca_bundle=clean_ca,
                ssh_hint=clean_ssh,
                tags=clean_tags,
                created_at=now,
                updated_at=now,
            )
            self._nodes[nid] = rec
            self._save_locked()
            return rec

    def update_node(
        self,
        node_id: str,
        *,
        name: str | None = None,
        url: str | None = None,
        token: str | None = None,
        token_provided: bool = False,
        persist_token: bool | None = None,
        transport: str | None = None,
        tls_verify: bool | None = None,
        ca_bundle: str | None = None,
        ca_bundle_provided: bool = False,
        ssh_hint: str | None = None,
        ssh_hint_provided: bool = False,
        tags: list[str] | None = None,
    ) -> NodeRecord:
        with self._lock:
            rec = self._nodes.get(node_id)
            if rec is None:
                raise FileNotFoundError(f"Server node {node_id!r} not found.")

            if name is not None:
                clean_name = name.strip()
                if not clean_name:
                    raise ValueError("Server name must not be empty.")
                if clean_name.lower() == "local":
                    raise ValueError("Server name 'Local' is reserved for this machine.")
                for other in self._nodes.values():
                    if other.id != node_id and other.name.lower() == clean_name.lower():
                        raise ValueError(f"A server named {clean_name!r} already exists.")
                rec.name = clean_name

            if url is not None:
                norm_url, _ = validate_node_url(url)
                if rec.url != norm_url:
                    # Credentials are scoped to the URL for which the user supplied them.
                    rec.token = None
                rec.url = norm_url

            if transport is not None:
                rec.transport = _infer_transport(rec.url, transport)
            elif url is not None:
                rec.transport = _infer_transport(rec.url, rec.transport)

            if token_provided:
                rec.token = (token or "").strip() or None

            if persist_token is not None:
                rec.persist_token = bool(persist_token)

            if tls_verify is not None:
                rec.tls_verify = bool(tls_verify)

            if ca_bundle_provided:
                clean_ca = (ca_bundle or "").strip() or None
                if clean_ca and not Path(clean_ca).expanduser().is_file():
                    raise ValueError(f"CA bundle file not found: {clean_ca}")
                rec.ca_bundle = clean_ca

            if ssh_hint_provided:
                rec.ssh_hint = (ssh_hint or "").strip() or None

            if tags is not None:
                rec.tags = [str(t).strip() for t in tags if str(t).strip()][:12]

            rec.updated_at = time.time()
            self._save_locked()
            return rec

    def delete_node(self, node_id: str) -> bool:
        with self._lock:
            if node_id not in self._nodes:
                return False
            del self._nodes[node_id]
            for cid, target in list(self._client_targets.items()):
                if target == node_id:
                    self._client_targets[cid] = LOCAL_NODE_ID
            self._save_locked()
            return True

    def record_health(self, node_id: str, health: dict[str, Any]) -> None:
        with self._lock:
            rec = self._nodes.get(node_id)
            if rec is not None:
                rec.last_health = health

    def set_client_target(self, client_id: str, node_id: str) -> str:
        clean_cid = (client_id or "").strip()
        target = (node_id or "").strip() or LOCAL_NODE_ID
        with self._lock:
            if target != LOCAL_NODE_ID and target not in self._nodes:
                raise FileNotFoundError(f"Server node {target!r} not found.")
            if clean_cid:
                if (
                    len(self._client_targets) >= _MAX_CLIENT_TARGETS
                    and clean_cid not in self._client_targets
                ):
                    oldest = next(iter(self._client_targets))
                    self._client_targets.pop(oldest, None)
                self._client_targets[clean_cid] = target
            return target

    def get_client_target(self, client_id: str | None) -> str:
        clean_cid = (client_id or "").strip()
        if not clean_cid:
            return LOCAL_NODE_ID
        with self._lock:
            target = self._client_targets.get(clean_cid, LOCAL_NODE_ID)
            if target != LOCAL_NODE_ID and target not in self._nodes:
                self._client_targets[clean_cid] = LOCAL_NODE_ID
                return LOCAL_NODE_ID
            return target


__all__ = [
    "LOCAL_NODE_ID",
    "NodeRecord",
    "NodeRegistry",
    "TransportKind",
    "validate_node_url",
]
