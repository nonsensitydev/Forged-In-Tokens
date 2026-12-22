"""Unified storage sync engine with SHA-256 manifests and delta skip-existing transfers.

Supports local, Hugging Face Hub, S3-compatible (S3, Cloudflare R2, Backblaze B2, GCS),
and Google Drive (rclone locally / native drivemount on Colab).
Credentials are read exclusively from SecretsStore, never from fit.yaml or job_spec.json.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import os
import re
import shlex
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from fit.core.lineage import sha256 as file_sha256
from fit.orchestration.providers import Execution, StorageProvider
from fit.orchestration.secrets import SecretsStore
from fit.orchestration.spec import JobSpec

MANIFEST_NAME = "artifact_manifest.json"
SyncCallback = Callable[[dict[str, Any]], None]


def build_artifact_manifest(root: Path, *, include_suffixes: tuple[str, ...] | None = None) -> dict[str, Any]:
    """Build a deterministic SHA-256 manifest of all regular files under root."""
    root = Path(root).resolve()
    files: list[dict[str, Any]] = []
    total_bytes = 0
    if root.is_dir():
        for path in sorted(root.rglob("*"), key=lambda p: p.as_posix()):
            if not path.is_file() or path.is_symlink() or path.name == MANIFEST_NAME:
                continue
            if include_suffixes and path.suffix.lower() not in include_suffixes:
                continue
            rel = path.relative_to(root).as_posix()
            size = int(path.stat().st_size)
            digest = file_sha256(path)
            files.append({"path": rel, "size": size, "sha256": digest})
            total_bytes += size
    return {
        "version": 1,
        "generated_at": time.time(),
        "total_bytes": total_bytes,
        "file_count": len(files),
        "files": files,
    }


def diff_manifests(
    source_manifest: dict[str, Any],
    dest_manifest: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (to_transfer, skipped) using SHA-256 + size equality."""
    dest_by_path: dict[str, dict[str, Any]] = {}
    if dest_manifest:
        for item in dest_manifest.get("files") or []:
            if isinstance(item, dict) and item.get("path"):
                dest_by_path[str(item["path"])] = item

    to_transfer: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for item in source_manifest.get("files") or []:
        path = str(item["path"])
        existing = dest_by_path.get(path)
        if (
            existing
            and existing.get("sha256") == item.get("sha256")
            and int(existing.get("size", -1)) == int(item.get("size", -2))
        ):
            skipped.append(item)
        else:
            to_transfer.append(item)
    return to_transfer, skipped


class SyncReporter:
    """Emits structured sync progress events suitable for SQLite job_events + WS broadcast."""

    def __init__(self, emit_fn: SyncCallback | None = None, *, direction: str = "in") -> None:
        self.emit_fn = emit_fn
        self.direction = direction

    def emit(
        self,
        *,
        phase: str,
        bytes_done: int,
        bytes_total: int,
        files_transferred: int,
        files_skipped: int,
        current_file: str = "",
    ) -> None:
        if self.emit_fn is None:
            return
        pct = 100.0 if bytes_total <= 0 else min(100.0, max(0.0, bytes_done * 100.0 / bytes_total))
        self.emit_fn(
            {
                "direction": self.direction,
                "phase": phase,
                "pct": round(pct, 2),
                "bytes_done": int(bytes_done),
                "bytes_total": int(bytes_total),
                "files_transferred": int(files_transferred),
                "files_skipped": int(files_skipped),
                "current_file": current_file,
            }
        )


def _estimate_dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return int(path.stat().st_size)
    total = 0
    for child in path.rglob("*"):
        if child.is_file() and not child.is_symlink():
            try:
                total += int(child.stat().st_size)
            except OSError:
                pass
    return total


def _job_artifact_dirs(execution: Execution) -> tuple[list[tuple[str, Path]], Path | None]:
    """Identify local input directories to sync for a task and optional checkpoint marker."""
    task = execution.spec.task
    proj = execution.project
    inputs: list[tuple[str, Path]] = []

    def _add(prefix: str, rel_or_abs: str | None) -> None:
        if not rel_or_abs:
            return
        p = Path(rel_or_abs)
        resolved = p.resolve() if p.is_absolute() else (proj / p).resolve()
        if resolved.exists():
            inputs.append((prefix, resolved))

    if task.kind == "pretrain":
        _add("pack", task.pack_dir)
        _add("tokenizer", str(Path(task.tokenizer_path).parent) if task.tokenizer_path else None)
        _add("resume", task.resume_checkpoint)
    elif task.kind == "sft":
        _add("dataset", task.dataset_path)
        _add("parent", task.parent_checkpoint_path)
        _add("tokenizer", str(Path(task.tokenizer_path).parent) if task.tokenizer_path else None)
    elif task.kind in ("eval", "export"):
        _add("checkpoint", task.checkpoint_path)
        _add("tokenizer", str(Path(task.tokenizer_path).parent) if task.tokenizer_path else None)
        if task.kind == "eval":
            _add("benchmark", task.benchmark_path)
    elif task.kind in ("prep", "tokenize", "pack"):
        _add("raw", task.parquet)

    marker = execution.folder / "checkpoint.json"
    ckpt_dir: Path | None = None
    if marker.is_file():
        try:
            raw_uri = json.loads(marker.read_bytes()).get("checkpoint_uri", "")
            parts = urlsplit(raw_uri)
            if parts.scheme == "file":
                from urllib.request import url2pathname

                cand = Path(url2pathname(parts.path)).resolve()
                if cand.is_dir():
                    ckpt_dir = cand
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    return inputs, ckpt_dir


def _sigv4_sign(
    *,
    method: str,
    url: str,
    headers: dict[str, str],
    payload_hash: str,
    access_key: str,
    secret_key: str,
    region: str,
    service: str = "s3",
    session_token: str | None = None,
) -> dict[str, str]:
    """Pure-Python AWS Signature Version 4 header signer for S3 / R2 / B2 / GCS-HMAC."""
    parts = urlsplit(url)
    now = dt.datetime.now(dt.UTC)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = now.strftime("%Y%m%d")

    req_headers = {k.lower(): v.strip() for k, v in headers.items()}
    req_headers["host"] = parts.netloc
    req_headers["x-amz-date"] = amz_date
    req_headers["x-amz-content-sha256"] = payload_hash
    if session_token:
        req_headers["x-amz-security-token"] = session_token

    canonical_uri = quote(parts.path or "/", safe="/-_.~")
    if parts.query:
        pairs = sorted(
            (quote(k, safe="-_.~"), quote(v, safe="-_.~"))
            for item in parts.query.split("&")
            if item
            for k, _, v in [item.partition("=")]
        )
        canonical_query = "&".join(f"{k}={v}" for k, v in pairs)
    else:
        canonical_query = ""

    sorted_keys = sorted(req_headers)
    canonical_headers = "".join(f"{k}:{req_headers[k]}\n" for k in sorted_keys)
    signed_headers = ";".join(sorted_keys)
    canonical_request = (
        f"{method.upper()}\n{canonical_uri}\n{canonical_query}\n"
        f"{canonical_headers}\n{signed_headers}\n{payload_hash}"
    )
    scope = f"{date_stamp}/{region}/{service}/aws4_request"
    string_to_sign = "\n".join(
        [
            "AWS4-HMAC-SHA256",
            amz_date,
            scope,
            hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        ]
    )

    def _hmac(key: bytes, msg: str) -> bytes:
        return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()

    k_date = _hmac(f"AWS4{secret_key}".encode(), date_stamp)
    k_region = _hmac(k_date, region)
    k_service = _hmac(k_region, service)
    k_signing = _hmac(k_service, "aws4_request")
    signature = hmac.new(k_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

    out = dict(req_headers)
    out["authorization"] = (
        f"AWS4-HMAC-SHA256 Credential={access_key}/{scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )
    return out


class _PureS3Client:
    """Minimal SigV4 S3-compatible object client using httpx (works without boto3 or rclone)."""

    def __init__(
        self,
        *,
        endpoint_url: str,
        bucket: str,
        access_key: str,
        secret_key: str,
        region: str = "auto",
        session_token: str | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.endpoint_url = endpoint_url.rstrip("/")
        self.bucket = bucket
        self.access_key = access_key
        self.secret_key = secret_key
        self.region = region or "auto"
        self.session_token = session_token
        self.http = client or httpx.Client(timeout=120, trust_env=False)

    def _object_url(self, key: str) -> str:
        clean_key = key.lstrip("/")
        return f"{self.endpoint_url}/{self.bucket}/{quote(clean_key, safe='/-_.~')}"

    def head_bucket(self) -> None:
        url = f"{self.endpoint_url}/{self.bucket}"
        signed = _sigv4_sign(
            method="HEAD",
            url=url,
            headers={},
            payload_hash=hashlib.sha256(b"").hexdigest(),
            access_key=self.access_key,
            secret_key=self.secret_key,
            region=self.region,
            session_token=self.session_token,
        )
        r = self.http.head(url, headers=signed)
        r.raise_for_status()

    def get_bytes(self, key: str) -> bytes | None:
        url = self._object_url(key)
        signed = _sigv4_sign(
            method="GET",
            url=url,
            headers={},
            payload_hash=hashlib.sha256(b"").hexdigest(),
            access_key=self.access_key,
            secret_key=self.secret_key,
            region=self.region,
            session_token=self.session_token,
        )
        r = self.http.get(url, headers=signed)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.content

    def download_file(self, key: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".partial")
        url = self._object_url(key)
        signed = _sigv4_sign(
            method="GET",
            url=url,
            headers={},
            payload_hash=hashlib.sha256(b"").hexdigest(),
            access_key=self.access_key,
            secret_key=self.secret_key,
            region=self.region,
            session_token=self.session_token,
        )
        with self.http.stream("GET", url, headers=signed) as r:
            r.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in r.iter_bytes(1024 * 1024):
                    fh.write(chunk)
        os.replace(tmp, dest)

    def put_file(self, key: str, src: Path) -> None:
        data = src.read_bytes()
        self.put_bytes(key, data)

    def put_bytes(self, key: str, data: bytes) -> None:
        url = self._object_url(key)
        digest = hashlib.sha256(data).hexdigest()
        signed = _sigv4_sign(
            method="PUT",
            url=url,
            headers={"content-length": str(len(data))},
            payload_hash=digest,
            access_key=self.access_key,
            secret_key=self.secret_key,
            region=self.region,
            session_token=self.session_token,
        )
        r = self.http.put(url, headers=signed, content=data)
        r.raise_for_status()

    def list_keys(self, prefix: str) -> list[str]:
        url = f"{self.endpoint_url}/{self.bucket}?list-type=2&prefix={quote(prefix, safe='')}"
        signed = _sigv4_sign(
            method="GET",
            url=url,
            headers={},
            payload_hash=hashlib.sha256(b"").hexdigest(),
            access_key=self.access_key,
            secret_key=self.secret_key,
            region=self.region,
            session_token=self.session_token,
        )
        r = self.http.get(url, headers=signed)
        r.raise_for_status()
        root = ET.fromstring(r.text)
        keys: list[str] = []
        for elem in root.iter():
            if elem.tag.endswith("Key") and elem.text:
                keys.append(elem.text)
        return keys


def _run_rclone(args: list[str], env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    rclone = shutil.which("rclone")
    if not rclone:
        raise FileNotFoundError("rclone is not installed on PATH")
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [rclone, *args],
        env=env,
        text=True,
        capture_output=True,
        check=True,
        timeout=3600,
    )


def _sync_dir_delta(
    local_dir: Path,
    remote_manifest: dict[str, Any] | None,
    upload_fn: Callable[[Path, str], None],
    upload_manifest_fn: Callable[[dict[str, Any]], None],
    reporter: SyncReporter,
    *,
    phase: str = "upload",
) -> dict[str, Any]:
    local_manifest = build_artifact_manifest(local_dir)
    to_transfer, skipped = diff_manifests(local_manifest, remote_manifest)
    total_bytes = sum(int(item["size"]) for item in local_manifest["files"])
    done_bytes = sum(int(item["size"]) for item in skipped)
    files_skipped = len(skipped)
    files_transferred = 0

    reporter.emit(
        phase=phase,
        bytes_done=done_bytes,
        bytes_total=total_bytes,
        files_transferred=0,
        files_skipped=files_skipped,
    )
    for item in to_transfer:
        rel = str(item["path"])
        src = local_dir / rel
        reporter.emit(
            phase=phase,
            bytes_done=done_bytes,
            bytes_total=total_bytes,
            files_transferred=files_transferred,
            files_skipped=files_skipped,
            current_file=rel,
        )
        upload_fn(src, rel)
        done_bytes += int(item["size"])
        files_transferred += 1
        reporter.emit(
            phase=phase,
            bytes_done=done_bytes,
            bytes_total=total_bytes,
            files_transferred=files_transferred,
            files_skipped=files_skipped,
            current_file=rel,
        )
    upload_manifest_fn(local_manifest)
    return {
        "manifest": local_manifest,
        "files_transferred": files_transferred,
        "files_skipped": files_skipped,
        "bytes_total": total_bytes,
    }


def _pull_dir_delta(
    local_dir: Path,
    remote_manifest: dict[str, Any] | None,
    download_fn: Callable[[str, Path], None],
    reporter: SyncReporter,
    *,
    phase: str = "download",
) -> dict[str, Any]:
    local_dir.mkdir(parents=True, exist_ok=True)
    if not remote_manifest:
        return {"files_transferred": 0, "files_skipped": 0, "bytes_total": 0}
    local_manifest = build_artifact_manifest(local_dir)
    to_transfer, skipped = diff_manifests(remote_manifest, local_manifest)
    total_bytes = sum(int(item["size"]) for item in remote_manifest.get("files") or [])
    done_bytes = sum(int(item["size"]) for item in skipped)
    files_skipped = len(skipped)
    files_transferred = 0

    reporter.emit(
        phase=phase,
        bytes_done=done_bytes,
        bytes_total=total_bytes,
        files_transferred=0,
        files_skipped=files_skipped,
    )
    for item in to_transfer:
        rel = str(item["path"])
        dest = local_dir / rel
        reporter.emit(
            phase=phase,
            bytes_done=done_bytes,
            bytes_total=total_bytes,
            files_transferred=files_transferred,
            files_skipped=files_skipped,
            current_file=rel,
        )
        download_fn(rel, dest)
        if file_sha256(dest) != item["sha256"]:
            raise ValueError(f"SHA-256 mismatch after downloading {rel}")
        done_bytes += int(item["size"])
        files_transferred += 1
        reporter.emit(
            phase=phase,
            bytes_done=done_bytes,
            bytes_total=total_bytes,
            files_transferred=files_transferred,
            files_skipped=files_skipped,
            current_file=rel,
        )
    return {
        "files_transferred": files_transferred,
        "files_skipped": files_skipped,
        "bytes_total": total_bytes,
    }


def _bind_local_passthrough(
    execution: Execution, parent: Execution | None, checkpoint_uri: str | None
) -> JobSpec:
    from fit.orchestration.local import LocalStorage

    return LocalStorage().bind_inputs(execution, parent, checkpoint_uri)


class HFHubStorage:
    """Hugging Face Hub dataset repo storage with SHA-256 manifest delta sync."""

    kind = "hf_hub"

    def __init__(
        self,
        storage_id: str,
        uri: str,
        *,
        secrets: SecretsStore,
        config: dict[str, Any] | None = None,
        api: Any | None = None,
        emit_sync: SyncCallback | None = None,
    ) -> None:
        self.storage_id = storage_id
        self.uri = uri.rstrip("/")
        self.secrets = secrets
        self.config = config or {}
        self._api = api
        self.emit_sync = emit_sync
        self.repo_id, self.prefix = self._parse_uri(self.uri)

    @staticmethod
    def _parse_uri(uri: str) -> tuple[str, str]:
        m = re.fullmatch(r"hf://([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)(?:/(.*))?", uri.strip())
        if not m:
            raise ValueError("HF Hub URI must be hf://<owner>/<repo>[/<prefix>]")
        return m.group(1), (m.group(2) or "").strip("/")

    def _scope(self) -> str:
        return f"storage:{self.storage_id}"

    def _token(self) -> str | None:
        return self.secrets.get_secret(self._scope(), "token") or os.environ.get("HF_TOKEN")

    def _get_api(self) -> Any:
        if self._api is not None:
            return self._api
        from huggingface_hub import HfApi

        token = self._token()
        if not token:
            raise ValueError("Hugging Face token missing. Configure it in Providers & Storage.")
        return HfApi(token=token)

    def _remote_key(self, rel: str) -> str:
        return "/".join(filter(None, [self.prefix, rel.lstrip("/")]))

    def validate_auth(self) -> None:
        api = self._get_api()
        repo_type = str(self.config.get("repo_type") or "dataset")
        if repo_type == "model":
            info = api.model_info(self.repo_id)
        else:
            info = api.dataset_info(self.repo_id)
        if not self.config.get("allow_public", False) and not getattr(info, "private", False):
            raise ValueError("HF storage requires a private repository (or enable allow_public).")

    def estimate_transfer_bytes(self, execution: Execution) -> int:
        inputs, ckpt = _job_artifact_dirs(execution)
        total = sum(_estimate_dir_bytes(path) for _, path in inputs)
        if ckpt:
            total += _estimate_dir_bytes(ckpt)
        return total

    def bind_inputs(self, execution: Execution, parent: Execution | None, checkpoint_uri: str | None) -> JobSpec:
        return _bind_local_passthrough(execution, parent, checkpoint_uri)

    def _fetch_manifest(self, prefix_rel: str, cache_dir: Path) -> dict[str, Any] | None:
        api = self._get_api()
        key = self._remote_key(f"{prefix_rel}/{MANIFEST_NAME}")
        repo_type = str(self.config.get("repo_type") or "dataset")
        try:
            if not api.file_exists(self.repo_id, key, repo_type=repo_type):
                return None
            local_path = api.hf_hub_download(
                repo_id=self.repo_id,
                filename=key,
                repo_type=repo_type,
                local_dir=str(cache_dir),
            )
            return json.loads(Path(local_path).read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None

    def sync_in(self, execution: Execution) -> None:
        api = self._get_api()
        repo_type = str(self.config.get("repo_type") or "dataset")
        reporter = SyncReporter(self.emit_sync, direction="in")
        inputs, _ = _job_artifact_dirs(execution)
        cache_dir = execution.folder / ".sync_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        for label, local_path in inputs:
            if not local_path.is_dir():
                continue
            remote_sub = f"jobs/{execution.spec.job_id}/in/{label}"
            remote_manifest = self._fetch_manifest(remote_sub, cache_dir)
            _sync_dir_delta(
                local_path,
                remote_manifest,
                lambda src, rel, sub=remote_sub: api.upload_file(
                    repo_id=self.repo_id,
                    repo_type=repo_type,
                    path_in_repo=self._remote_key(f"{sub}/{rel}"),
                    path_or_fileobj=str(src),
                    commit_message=f"FIT sync {execution.spec.job_id} {sub}/{rel}",
                ),
                lambda m, sub=remote_sub: api.upload_file(
                    repo_id=self.repo_id,
                    repo_type=repo_type,
                    path_in_repo=self._remote_key(f"{sub}/{MANIFEST_NAME}"),
                    path_or_fileobj=json.dumps(m, indent=2).encode("utf-8"),
                    commit_message=f"FIT manifest {execution.spec.job_id} {sub}",
                ),
                reporter,
                phase=f"sync_in:{label}",
            )

    def sync_out(self, execution: Execution) -> str | None:
        api = self._get_api()
        repo_type = str(self.config.get("repo_type") or "dataset")
        reporter = SyncReporter(self.emit_sync, direction="out")
        _, ckpt_dir = _job_artifact_dirs(execution)
        if ckpt_dir is None:
            return None
        remote_sub = f"jobs/{execution.spec.job_id}/checkpoints/{ckpt_dir.name}"
        cache_dir = execution.folder / ".sync_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        remote_manifest = self._fetch_manifest(remote_sub, cache_dir)
        _sync_dir_delta(
            ckpt_dir,
            remote_manifest,
            lambda src, rel, sub=remote_sub: api.upload_file(
                repo_id=self.repo_id,
                repo_type=repo_type,
                path_in_repo=self._remote_key(f"{sub}/{rel}"),
                path_or_fileobj=str(src),
                commit_message=f"FIT ckpt {execution.spec.job_id} {rel}",
            ),
            lambda m, sub=remote_sub: api.upload_file(
                repo_id=self.repo_id,
                repo_type=repo_type,
                path_in_repo=self._remote_key(f"{sub}/{MANIFEST_NAME}"),
                path_or_fileobj=json.dumps(m, indent=2).encode("utf-8"),
                commit_message=f"FIT ckpt manifest {execution.spec.job_id}",
            ),
            reporter,
            phase="sync_out:checkpoint",
        )
        return f"hf://{self.repo_id}/{self._remote_key(remote_sub)}"

    def resolve(self, uri: str) -> Path:
        if uri.startswith("file://"):
            from fit.orchestration.local import LocalStorage

            return LocalStorage().resolve(uri)
        repo_id, prefix = self._parse_uri(uri)
        api = self._get_api()
        repo_type = str(self.config.get("repo_type") or "dataset")
        dest = Path.home() / ".cache" / "fit_storage" / re.sub(r"[^A-Za-z0-9_-]", "_", f"{repo_id}_{prefix}")
        dest.mkdir(parents=True, exist_ok=True)
        api.snapshot_download(
            repo_id=repo_id,
            repo_type=repo_type,
            allow_patterns=[f"{prefix}/**"] if prefix else None,
            local_dir=str(dest),
        )
        resolved = dest / prefix if prefix else dest
        return resolved.resolve()

    def remote_sync_command(self, direction: str, remote_sub: str, local_dir: str) -> str:
        """Build a secret-free command executed on the remote compute node (token passed via env)."""
        repo = shlex.quote(self.repo_id)
        key = shlex.quote(self._remote_key(remote_sub))
        target = shlex.quote(local_dir)
        if direction == "in":
            return (
                f"python3 -c \"import os; from huggingface_hub import snapshot_download; "
                f"snapshot_download(repo_id={repo}, repo_type='dataset', "
                f"allow_patterns=[{key}+'/**'], local_dir={target}, token=os.environ['HF_TOKEN'])\""
            )
        return (
            f"python3 -c \"import os; from huggingface_hub import HfApi; "
            f"HfApi(token=os.environ['HF_TOKEN']).upload_folder(repo_id={repo}, repo_type='dataset', "
            f"folder_path={target}, path_in_repo={key})\""
        )

    def remote_env(self) -> dict[str, str]:
        tok = self._token()
        return {"HF_TOKEN": tok} if tok else {}


class S3CompatibleStorage:
    """S3 / Cloudflare R2 / Backblaze B2 / GCS storage with rclone or pure-Python SigV4 sync."""

    kind = "s3_compatible"

    def __init__(
        self,
        storage_id: str,
        uri: str,
        *,
        secrets: SecretsStore,
        config: dict[str, Any] | None = None,
        http_client: httpx.Client | None = None,
        emit_sync: SyncCallback | None = None,
    ) -> None:
        self.storage_id = storage_id
        self.uri = uri.rstrip("/")
        self.secrets = secrets
        self.config = config or {}
        self._http_client = http_client
        self.emit_sync = emit_sync
        self.scheme, self.bucket, self.prefix = self._parse_uri(self.uri)

    @staticmethod
    def _parse_uri(uri: str) -> tuple[str, str, str]:
        m = re.fullmatch(r"(s3|r2|b2|gs)://([A-Za-z0-9][A-Za-z0-9._-]*)(?:/(.*))?", uri.strip())
        if not m:
            raise ValueError("Storage URI must be s3://, r2://, b2://, or gs://<bucket>[/<prefix>]")
        return m.group(1), m.group(2), (m.group(3) or "").strip("/")

    def _scope(self) -> str:
        return f"storage:{self.storage_id}"

    def _remote_key(self, rel: str) -> str:
        return "/".join(filter(None, [self.prefix, rel.lstrip("/")]))

    def _s3_client(self) -> _PureS3Client:
        creds = self.secrets.get_scope(self._scope())
        access_key = creds.get("access_key_id") or os.environ.get("AWS_ACCESS_KEY_ID") or ""
        secret_key = creds.get("secret_access_key") or os.environ.get("AWS_SECRET_ACCESS_KEY") or ""
        endpoint = str(self.config.get("endpoint_url") or "")
        region = str(self.config.get("region") or "auto")
        if not endpoint:
            if self.scheme == "s3":
                endpoint = f"https://s3.{region if region != 'auto' else 'us-east-1'}.amazonaws.com"
            else:
                raise ValueError(f"endpoint_url is required for {self.scheme}:// storage targets")
        if not access_key or not secret_key:
            raise ValueError("Access key ID and secret access key are required for S3-compatible storage.")
        return _PureS3Client(
            endpoint_url=endpoint,
            bucket=self.bucket,
            access_key=access_key,
            secret_key=secret_key,
            region=region,
            session_token=creds.get("session_token"),
            client=self._http_client,
        )

    def _rclone_remote(self, sub: str = "") -> str | None:
        name = str(self.config.get("rclone_remote") or "").strip()
        if not name or not shutil.which("rclone"):
            return None
        path = "/".join(filter(None, [self.bucket, self._remote_key(sub)]))
        return f"{name}:{path}"

    def validate_auth(self) -> None:
        rclone_dst = self._rclone_remote()
        if rclone_dst:
            _run_rclone(["lsd", rclone_dst])
            return
        if self.scheme == "gs":
            from google.cloud import storage as gcs

            creds = self.secrets.get_scope(self._scope())
            token = creds.get("oauth_token")
            if token:
                from google.oauth2.credentials import Credentials

                client = gcs.Client(credentials=Credentials(token))
            else:
                client = gcs.Client()
            bucket = client.get_bucket(self.bucket)
            needed = ["storage.objects.get", "storage.objects.create"]
            if not set(needed).issubset(set(bucket.test_iam_permissions(needed))):
                raise ValueError("GCS bucket requires storage.objects.get and create permissions.")
            return
        self._s3_client().head_bucket()

    def estimate_transfer_bytes(self, execution: Execution) -> int:
        inputs, ckpt = _job_artifact_dirs(execution)
        total = sum(_estimate_dir_bytes(path) for _, path in inputs)
        if ckpt:
            total += _estimate_dir_bytes(ckpt)
        return total

    def bind_inputs(self, execution: Execution, parent: Execution | None, checkpoint_uri: str | None) -> JobSpec:
        return _bind_local_passthrough(execution, parent, checkpoint_uri)

    def sync_in(self, execution: Execution) -> None:
        reporter = SyncReporter(self.emit_sync, direction="in")
        inputs, _ = _job_artifact_dirs(execution)
        for label, local_path in inputs:
            if not local_path.is_dir():
                continue
            remote_sub = f"jobs/{execution.spec.job_id}/in/{label}"
            rclone_dst = self._rclone_remote(remote_sub)
            if rclone_dst:
                _run_rclone(["copy", "--checksum", str(local_path), rclone_dst])
                reporter.emit(
                    phase=f"sync_in:{label}",
                    bytes_done=1,
                    bytes_total=1,
                    files_transferred=1,
                    files_skipped=0,
                )
                continue
            if self.scheme == "gs":
                self._gcs_sync_dir(local_path, remote_sub, reporter, phase=f"sync_in:{label}")
                continue
            s3 = self._s3_client()
            manifest_key = self._remote_key(f"{remote_sub}/{MANIFEST_NAME}")
            raw_manifest = s3.get_bytes(manifest_key)
            remote_manifest = json.loads(raw_manifest) if raw_manifest else None
            _sync_dir_delta(
                local_path,
                remote_manifest,
                lambda src, rel, sub=remote_sub, client=s3: client.put_file(self._remote_key(f"{sub}/{rel}"), src),
                lambda m, mk=manifest_key, client=s3: client.put_bytes(mk, json.dumps(m, indent=2).encode("utf-8")),
                reporter,
                phase=f"sync_in:{label}",
            )

    def sync_out(self, execution: Execution) -> str | None:
        reporter = SyncReporter(self.emit_sync, direction="out")
        _, ckpt_dir = _job_artifact_dirs(execution)
        if ckpt_dir is None:
            return None
        remote_sub = f"jobs/{execution.spec.job_id}/checkpoints/{ckpt_dir.name}"
        rclone_dst = self._rclone_remote(remote_sub)
        if rclone_dst:
            _run_rclone(["copy", "--checksum", str(ckpt_dir), rclone_dst])
            reporter.emit(
                phase="sync_out:checkpoint",
                bytes_done=1,
                bytes_total=1,
                files_transferred=1,
                files_skipped=0,
            )
            return f"{self.scheme}://{self.bucket}/{self._remote_key(remote_sub)}"
        if self.scheme == "gs":
            self._gcs_sync_dir(ckpt_dir, remote_sub, reporter, phase="sync_out:checkpoint")
            return f"{self.scheme}://{self.bucket}/{self._remote_key(remote_sub)}"
        s3 = self._s3_client()
        manifest_key = self._remote_key(f"{remote_sub}/{MANIFEST_NAME}")
        raw_manifest = s3.get_bytes(manifest_key)
        remote_manifest = json.loads(raw_manifest) if raw_manifest else None
        _sync_dir_delta(
            ckpt_dir,
            remote_manifest,
            lambda src, rel, sub=remote_sub: s3.put_file(self._remote_key(f"{sub}/{rel}"), src),
            lambda m, mk=manifest_key: s3.put_bytes(mk, json.dumps(m, indent=2).encode("utf-8")),
            reporter,
            phase="sync_out:checkpoint",
        )
        return f"{self.scheme}://{self.bucket}/{self._remote_key(remote_sub)}"

    def _gcs_sync_dir(
        self, local_dir: Path, remote_sub: str, reporter: SyncReporter, *, phase: str
    ) -> None:
        from google.cloud import storage as gcs

        creds = self.secrets.get_scope(self._scope())
        token = creds.get("oauth_token")
        if token:
            from google.oauth2.credentials import Credentials

            client = gcs.Client(credentials=Credentials(token))
        else:
            client = gcs.Client()
        bucket = client.get_bucket(self.bucket)
        manifest_blob = bucket.blob(self._remote_key(f"{remote_sub}/{MANIFEST_NAME}"))
        remote_manifest = (
            json.loads(manifest_blob.download_as_text()) if manifest_blob.exists() else None
        )
        _sync_dir_delta(
            local_dir,
            remote_manifest,
            lambda src, rel: bucket.blob(
                self._remote_key(f"{remote_sub}/{rel}")
            ).upload_from_filename(str(src)),
            lambda m: manifest_blob.upload_from_string(
                json.dumps(m, indent=2), content_type="application/json"
            ),
            reporter,
            phase=phase,
        )

    def resolve(self, uri: str) -> Path:
        if uri.startswith("file://"):
            from fit.orchestration.local import LocalStorage

            return LocalStorage().resolve(uri)
        scheme, bucket, prefix = self._parse_uri(uri)
        dest = Path.home() / ".cache" / "fit_storage" / re.sub(r"[^A-Za-z0-9_-]", "_", f"{scheme}_{bucket}_{prefix}")
        dest.mkdir(parents=True, exist_ok=True)
        rclone_name = str(self.config.get("rclone_remote") or "").strip()
        if rclone_name and shutil.which("rclone"):
            _run_rclone(["copy", "--checksum", f"{rclone_name}:{bucket}/{prefix}", str(dest)])
            return dest.resolve()
        s3 = self._s3_client()
        raw_manifest = s3.get_bytes(f"{prefix}/{MANIFEST_NAME}" if prefix else MANIFEST_NAME)
        remote_manifest = json.loads(raw_manifest) if raw_manifest else None
        reporter = SyncReporter(self.emit_sync, direction="in")
        _pull_dir_delta(
            dest,
            remote_manifest,
            lambda rel, target: s3.download_file(f"{prefix}/{rel}" if prefix else rel, target),
            reporter,
            phase="pull",
        )
        return dest.resolve()

    def remote_sync_command(self, direction: str, remote_sub: str, local_dir: str) -> str:
        name = str(self.config.get("rclone_remote") or "fitremote")
        remote = shlex.quote(f"{name}:{self.bucket}/{self._remote_key(remote_sub)}")
        target = shlex.quote(local_dir)
        if direction == "in":
            return f"rclone copy --checksum {remote} {target}"
        return f"rclone copy --checksum {target} {remote}"

    def remote_env(self) -> dict[str, str]:
        creds = self.secrets.get_scope(self._scope())
        env: dict[str, str] = {}
        if creds.get("access_key_id"):
            env["AWS_ACCESS_KEY_ID"] = creds["access_key_id"]
        if creds.get("secret_access_key"):
            env["AWS_SECRET_ACCESS_KEY"] = creds["secret_access_key"]
        return env


class GDriveStorage:
    """Google Drive storage via rclone locally/Vast/SSH or native drivemount on Colab."""

    kind = "gdrive"

    def __init__(
        self,
        storage_id: str,
        uri: str,
        *,
        secrets: SecretsStore,
        config: dict[str, Any] | None = None,
        emit_sync: SyncCallback | None = None,
    ) -> None:
        self.storage_id = storage_id
        self.uri = uri.rstrip("/")
        self.secrets = secrets
        self.config = config or {}
        self.emit_sync = emit_sync
        self.remote_name, self.remote_path = self._parse_uri(self.uri)

    @staticmethod
    def _parse_uri(uri: str) -> tuple[str, str]:
        m = re.fullmatch(r"gdrive://([A-Za-z0-9._-]+)(?:/(.*))?", uri.strip())
        if not m:
            raise ValueError("Google Drive URI must be gdrive://<rclone_remote_or_MyDrive>/<path>")
        return m.group(1), (m.group(2) or "").strip("/")

    def validate_auth(self) -> None:
        if self.config.get("colab_drivemount"):
            return
        if not shutil.which("rclone"):
            raise FileNotFoundError(
                "rclone is not installed. Install rclone and configure a Google Drive remote, "
                "or enable Colab drivemount mode for Google Colab jobs."
            )
        _run_rclone(["lsd", f"{self.remote_name}:{self.remote_path}"])

    def estimate_transfer_bytes(self, execution: Execution) -> int:
        inputs, ckpt = _job_artifact_dirs(execution)
        total = sum(_estimate_dir_bytes(path) for _, path in inputs)
        if ckpt:
            total += _estimate_dir_bytes(ckpt)
        return total

    def bind_inputs(self, execution: Execution, parent: Execution | None, checkpoint_uri: str | None) -> JobSpec:
        return _bind_local_passthrough(execution, parent, checkpoint_uri)

    def sync_in(self, execution: Execution) -> None:
        if self.config.get("colab_drivemount") and not shutil.which("rclone"):
            return
        reporter = SyncReporter(self.emit_sync, direction="in")
        inputs, _ = _job_artifact_dirs(execution)
        for label, local_path in inputs:
            if not local_path.is_dir():
                continue
            remote_sub = "/".join(filter(None, [self.remote_path, f"jobs/{execution.spec.job_id}/in/{label}"]))
            _run_rclone(["copy", "--checksum", str(local_path), f"{self.remote_name}:{remote_sub}"])
            reporter.emit(
                phase=f"sync_in:{label}",
                bytes_done=1,
                bytes_total=1,
                files_transferred=1,
                files_skipped=0,
            )

    def sync_out(self, execution: Execution) -> str | None:
        _, ckpt_dir = _job_artifact_dirs(execution)
        if ckpt_dir is None:
            return None
        remote_sub = "/".join(
            filter(None, [self.remote_path, f"jobs/{execution.spec.job_id}/checkpoints/{ckpt_dir.name}"])
        )
        if self.config.get("colab_drivemount") and not shutil.which("rclone"):
            return f"gdrive://{self.remote_name}/{remote_sub}"
        _run_rclone(["copy", "--checksum", str(ckpt_dir), f"{self.remote_name}:{remote_sub}"])
        reporter = SyncReporter(self.emit_sync, direction="out")
        reporter.emit(
            phase="sync_out:checkpoint",
            bytes_done=1,
            bytes_total=1,
            files_transferred=1,
            files_skipped=0,
        )
        return f"gdrive://{self.remote_name}/{remote_sub}"

    def resolve(self, uri: str) -> Path:
        if uri.startswith("file://"):
            from fit.orchestration.local import LocalStorage

            return LocalStorage().resolve(uri)
        remote_name, remote_path = self._parse_uri(uri)
        # On Colab with mounted Drive, return the local mount directly.
        colab_mount = Path("/content/drive") / remote_name / remote_path
        if colab_mount.exists():
            return colab_mount.resolve()
        dest = Path.home() / ".cache" / "fit_storage" / re.sub(r"[^A-Za-z0-9_-]", "_", f"gdrive_{remote_name}_{remote_path}")
        dest.mkdir(parents=True, exist_ok=True)
        _run_rclone(["copy", "--checksum", f"{remote_name}:{remote_path}", str(dest)])
        return dest.resolve()

    def remote_sync_command(self, direction: str, remote_sub: str, local_dir: str) -> str:
        full_path = "/".join(filter(None, [self.remote_path, remote_sub]))
        remote = shlex.quote(f"{self.remote_name}:{full_path}")
        target = shlex.quote(local_dir)
        if direction == "in":
            return f"rclone copy --checksum {remote} {target}"
        return f"rclone copy --checksum {target} {remote}"

    def remote_env(self) -> dict[str, str]:
        return {}


def build_storage_provider(
    target_row: dict[str, Any],
    secrets: SecretsStore,
    *,
    emit_sync: SyncCallback | None = None,
) -> StorageProvider:
    """Instantiate a StorageProvider adapter from a storage_targets DB row."""
    sid = str(target_row["id"])
    kind = str(target_row["kind"])
    uri = str(target_row["uri"])
    cfg = target_row.get("config") or {}
    if kind == "local":
        from fit.orchestration.local import LocalStorage

        return LocalStorage()
    if kind == "hf_hub":
        return HFHubStorage(sid, uri, secrets=secrets, config=cfg, emit_sync=emit_sync)
    if kind == "s3_compatible":
        return S3CompatibleStorage(sid, uri, secrets=secrets, config=cfg, emit_sync=emit_sync)
    if kind == "gdrive":
        return GDriveStorage(sid, uri, secrets=secrets, config=cfg, emit_sync=emit_sync)
    raise ValueError(f"Unsupported storage target kind: {kind!r}")
