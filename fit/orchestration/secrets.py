"""Encrypted local secrets store for cloud compute and storage credentials.

Credentials live strictly outside fit.yaml, job_spec.json, and the SQLite queue DB.
Uses OS keyring when installed and functional; otherwise uses Fernet encryption
backed by a sibling owner-only key file.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

_KEYRING_SERVICE = "forged-in-tokens-studio"
logger = logging.getLogger(__name__)


def _write_private_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes with 0600 permissions on POSIX."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}")
    if os.name != "nt":
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, data)
        finally:
            os.close(fd)
        os.chmod(tmp, 0o600)
    else:
        tmp.write_bytes(data)
    os.replace(tmp, path)
    if os.name != "nt":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def mask_secret(value: str) -> str:
    """Mask a secret value for safe display in API responses."""
    cleaned = value or ""
    if len(cleaned) <= 6:
        return "••••"
    return f"••••{cleaned[-4:]}"


_ENV_FALLBACKS: dict[tuple[str, str], str] = {
    ("provider:vast_ai", "api_key"): "VAST_API_KEY",
    ("provider:vast_ai", "ssh_key_path"): "VAST_SSH_KEY_PATH",
    ("storage:hf", "token"): "HF_TOKEN",
}


class SecretsStore:
    """Thread-safe encrypted credential vault scoped by provider/storage ID."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.enc_path = self.base_dir / ".fit_secrets.enc"
        self.key_path = self.base_dir / ".fit_secrets.key"
        self._lock = threading.RLock()
        self._keyring = self._probe_keyring()

    @staticmethod
    def _probe_keyring() -> Any | None:
        try:
            import keyring  # type: ignore[import-not-found]
            from keyring.backends.fail import Keyring as FailKeyring  # type: ignore[import-not-found]

            backend = keyring.get_keyring()
            if isinstance(backend, FailKeyring):
                return None
            return keyring
        except Exception:  # noqa: BLE001 - optional dependency or headless backend
            return None

    def _keyring_user(self, scope: str) -> str:
        return f"{self.base_dir.name}:{scope}"

    def _load_or_create_fernet(self) -> Fernet:
        if self.key_path.is_file():
            raw_key = self.key_path.read_bytes().strip()
            return Fernet(raw_key)
        raw_key = Fernet.generate_key()
        _write_private_bytes(self.key_path, raw_key)
        return Fernet(raw_key)

    def _read_all_file(self) -> dict[str, dict[str, str]]:
        if not self.enc_path.is_file():
            return {}
        try:
            fernet = self._load_or_create_fernet()
            decrypted = fernet.decrypt(self.enc_path.read_bytes())
            data = json.loads(decrypted.decode("utf-8"))
        except (OSError, InvalidToken, ValueError, json.JSONDecodeError):
            return {}
        if not isinstance(data, dict):
            return {}
        out: dict[str, dict[str, str]] = {}
        for scope, mapping in data.items():
            if isinstance(scope, str) and isinstance(mapping, dict):
                out[scope] = {
                    str(k): str(v) for k, v in mapping.items() if isinstance(k, str) and v
                }
        return out

    def _write_all_file(self, data: dict[str, dict[str, str]]) -> None:
        fernet = self._load_or_create_fernet()
        payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        _write_private_bytes(self.enc_path, fernet.encrypt(payload))

    def _read_scope_unlocked(self, scope: str) -> dict[str, str]:
        if self._keyring is not None:
            try:
                raw = self._keyring.get_password(_KEYRING_SERVICE, self._keyring_user(scope))
                if raw:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        return {str(k): str(v) for k, v in parsed.items() if v}
                return {}
            except Exception as exc:  # noqa: BLE001
                logger.debug("Keyring read failed for %s: %s", scope, exc)
        return dict(self._read_all_file().get(scope) or {})

    def _write_scope_unlocked(self, scope: str, values: dict[str, str]) -> None:
        clean = {str(k): str(v) for k, v in values.items() if str(k).strip() and v}
        if self._keyring is not None:
            try:
                if clean:
                    self._keyring.set_password(
                        _KEYRING_SERVICE,
                        self._keyring_user(scope),
                        json.dumps(clean, ensure_ascii=False),
                    )
                else:
                    try:
                        self._keyring.delete_password(
                            _KEYRING_SERVICE, self._keyring_user(scope)
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("Keyring delete skipped for %s: %s", scope, exc)
                # Also mirror scope keys in encrypted index so all_values() stays complete.
                data = self._read_all_file()
                if clean:
                    data[scope] = clean
                else:
                    data.pop(scope, None)
                self._write_all_file(data)
                return
            except Exception as exc:  # noqa: BLE001
                logger.debug("Keyring write failed for %s: %s", scope, exc)
        data = self._read_all_file()
        if clean:
            data[scope] = clean
        else:
            data.pop(scope, None)
        self._write_all_file(data)

    def get_scope(self, scope: str) -> dict[str, str]:
        with self._lock:
            return self._read_scope_unlocked(scope)

    def get_secret(self, scope: str, key: str) -> str | None:
        with self._lock:
            val = self._read_scope_unlocked(scope).get(key)
            if val:
                return val
        env_name = _ENV_FALLBACKS.get((scope, key))
        if env_name:
            return os.environ.get(env_name) or None
        if scope.startswith("storage:"):
            if key == "token":
                return os.environ.get("HF_TOKEN") or None
            if key == "access_key_id":
                return os.environ.get("AWS_ACCESS_KEY_ID") or None
            if key == "secret_access_key":
                return os.environ.get("AWS_SECRET_ACCESS_KEY") or None
        return None

    def set_secret(self, scope: str, key: str, value: str) -> None:
        with self._lock:
            cur = self._read_scope_unlocked(scope)
            if value:
                cur[key] = value
            else:
                cur.pop(key, None)
            self._write_scope_unlocked(scope, cur)

    def set_scope(self, scope: str, values: dict[str, str]) -> None:
        with self._lock:
            cur = self._read_scope_unlocked(scope)
            for k, v in values.items():
                cleaned_k = str(k).strip()
                if not cleaned_k:
                    continue
                cleaned_v = str(v).strip() if v is not None else ""
                if cleaned_v:
                    cur[cleaned_k] = cleaned_v
            self._write_scope_unlocked(scope, cur)

    def delete_scope(self, scope: str) -> None:
        with self._lock:
            self._write_scope_unlocked(scope, {})

    def has_scope(self, scope: str) -> bool:
        with self._lock:
            return bool(self._read_scope_unlocked(scope))

    def masked_summary(self, scope: str) -> dict[str, str]:
        with self._lock:
            cur = self._read_scope_unlocked(scope)
            return {k: mask_secret(v) for k, v in cur.items() if v}

    def all_values(self) -> list[str]:
        """Return all stored secret strings for log/response redaction filters."""
        with self._lock:
            values: list[str] = []
            for mapping in self._read_all_file().values():
                for val in mapping.values():
                    if val and len(val) >= 4:
                        values.append(val)
            return values
