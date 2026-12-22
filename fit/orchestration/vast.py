"""Vast.ai REST client and ComputeProvider adapter with full provisioning, volumes, and teardown."""

from __future__ import annotations

import json
import logging
import math
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

from fit.modeling.calculator import analyze_config
from fit.orchestration.providers import Estimate, Execution, Poll, StorageProvider
from fit.orchestration.secrets import SecretsStore
from fit.orchestration.spec import State, Telemetry
from fit.orchestration.storage_sync import _job_artifact_dirs

VAST_BASE_URL = "https://console.vast.ai"
DEFAULT_VAST_IMAGE = "pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime"
logger = logging.getLogger(__name__)


def parse_vast_user_funds(data: dict[str, Any]) -> dict[str, Any]:
    """Extract true available funds from Vast.ai /api/v0/users/current/ payload.

    Vast.ai credit-only accounts report ``balance: 0`` while putting actual funds
    in ``credit`` (e.g. ``6.34``) and lifetime usage as negative ``total_spend``
    (e.g. ``-3.66``). Adding both preserves compatibility with balance-only accounts.
    """
    raw_bal = data.get("balance")
    raw_cred = data.get("credit")
    bal_val = float(raw_bal) if raw_bal is not None else 0.0
    cred_val = float(raw_cred) if raw_cred is not None else 0.0
    if not math.isfinite(bal_val):
        bal_val = 0.0
    if not math.isfinite(cred_val):
        cred_val = 0.0
    available = round(bal_val + cred_val, 4)
    raw_spend = float(data.get("total_spend") or 0.0)
    total_spend = round(abs(raw_spend), 4) if math.isfinite(raw_spend) else 0.0
    ssh_raw = str(data.get("ssh_key") or "").strip()
    preview = (ssh_raw[:32] + "…" + ssh_raw[-16:]) if len(ssh_raw) > 52 else ssh_raw
    return {
        "balance": available,
        "cash_balance": round(bal_val, 4),
        "credit": round(cred_val, 4),
        "total_spend": total_spend,
        "billing_creditonly": bool(data.get("billing_creditonly")),
        "has_ssh_key": bool(ssh_raw),
        "ssh_key_preview": preview,
    }


def discover_local_ssh_keys() -> list[dict[str, Any]]:
    """Discover existing SSH key pairs under ~/.ssh/ without reading private key contents."""
    ssh_dir = Path.home() / ".ssh"
    if not ssh_dir.is_dir():
        return []
    candidates = ("id_ed25519_fit", "id_ed25519", "id_ecdsa", "id_rsa")
    found: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for name in candidates:
        priv = ssh_dir / name
        pub = ssh_dir / f"{name}.pub"
        if priv.is_file() or pub.is_file():
            seen.add(priv)
            pub_text = pub.read_text(encoding="utf-8", errors="replace").strip() if pub.is_file() else ""
            preview = (pub_text[:36] + "…" + pub_text[-18:]) if len(pub_text) > 58 else pub_text
            found.append(
                {
                    "name": name,
                    "private_key_path": str(priv) if priv.is_file() else None,
                    "public_key_path": str(pub) if pub.is_file() else None,
                    "public_key": pub_text,
                    "public_key_preview": preview,
                    "has_private_key": priv.is_file(),
                    "has_public_key": pub.is_file(),
                }
            )
    for pub in sorted(ssh_dir.glob("*.pub")):
        priv = pub.with_suffix("")
        if priv in seen:
            continue
        pub_text = pub.read_text(encoding="utf-8", errors="replace").strip()
        preview = (pub_text[:36] + "…" + pub_text[-18:]) if len(pub_text) > 58 else pub_text
        found.append(
            {
                "name": priv.name,
                "private_key_path": str(priv) if priv.is_file() else None,
                "public_key_path": str(pub),
                "public_key": pub_text,
                "public_key_preview": preview,
                "has_private_key": priv.is_file(),
                "has_public_key": True,
            }
        )
    return found


def generate_fit_ssh_key() -> dict[str, str]:
    """Create a dedicated passwordless ed25519 SSH key pair for FIT if missing."""
    ssh_dir = Path.home() / ".ssh"
    ssh_dir.mkdir(parents=True, exist_ok=True)
    priv = ssh_dir / "id_ed25519_fit"
    pub = ssh_dir / "id_ed25519_fit.pub"
    if not (priv.is_file() and pub.is_file()):
        keygen = shutil.which("ssh-keygen")
        if not keygen:
            raise FileNotFoundError("ssh-keygen is not installed on PATH.")
        proc = subprocess.run(
            [keygen, "-t", "ed25519", "-N", "", "-f", str(priv), "-C", "fit-studio"],
            capture_output=True,
            text=True,
            check=False,
            timeout=20,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"ssh-keygen failed: {(proc.stderr or proc.stdout).strip()}")
    return {
        "name": priv.name,
        "private_key_path": str(priv),
        "public_key_path": str(pub),
        "public_key": pub.read_text(encoding="utf-8").strip(),
    }


class VastClient:
    """Thin REST wrapper around Vast.ai API (always uses trailing slashes to avoid HTTP 301)."""

    def __init__(
        self,
        api_key: str,
        *,
        client: httpx.Client | None = None,
        timeout: float = 20.0,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.timeout = timeout
        self._client = client

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise ValueError("Vast.ai API key is not configured.")
        return {"Authorization": f"Bearer {self.api_key}"}

    def _request(self, method: str, path: str, *, json_body: dict[str, Any] | None = None) -> Any:
        norm_path = path if path.startswith("/") else f"/{path}"
        if not norm_path.endswith("/"):
            norm_path += "/"
        url = f"{VAST_BASE_URL}{norm_path}"
        headers = self._headers()
        if self._client is not None:
            resp = self._client.request(method, url, headers=headers, json=json_body, timeout=self.timeout)
        else:
            with httpx.Client(timeout=self.timeout, trust_env=False) as client:
                resp = client.request(method, url, headers=headers, json=json_body)
        resp.raise_for_status()
        if not resp.content:
            return {}
        return resp.json()

    def current_user(self) -> dict[str, Any]:
        data = self._request("GET", "/api/v0/users/current/")
        funds = parse_vast_user_funds(data)
        return {
            "id": data.get("id"),
            "email": data.get("email"),
            "username": data.get("username"),
            **funds,
        }

    def list_ssh_keys(self) -> list[dict[str, Any]]:
        data = self._request("GET", "/api/v0/ssh/")
        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict)]
        if isinstance(data, dict):
            return [x for x in (data.get("keys") or data.get("ssh_keys") or []) if isinstance(x, dict)]
        return []

    def add_ssh_key(self, public_key: str) -> dict[str, Any]:
        cleaned = (public_key or "").strip()
        if not cleaned or not cleaned.startswith(("ssh-ed25519", "ssh-rsa", "ecdsa-sha2-")):
            raise ValueError("Provide a valid OpenSSH public key (ssh-ed25519 / ssh-rsa / ecdsa).")
        return self._request("POST", "/api/v0/ssh/", json_body={"ssh_key": cleaned})

    def search_offers(
        self,
        *,
        gpu_name: str | None = None,
        min_vram_gb: float | None = None,
        max_dph: float | None = None,
        min_reliability: float = 0.95,
        disk_gb: float = 40.0,
        interruptible: bool = False,
        verified_only: bool = True,
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        query: dict[str, Any] = {
            "limit": max(1, min(int(limit), 100)),
            "type": "bid" if interruptible else "on-demand",
            "rentable": {"eq": True},
            "disk_space": {"gte": float(disk_gb)},
            "reliability2": {"gte": float(min_reliability)},
            "order": [["dph_total", "asc"]],
        }
        if verified_only:
            query["verified"] = {"eq": True}
        if min_vram_gb is not None and min_vram_gb > 0:
            query["gpu_ram"] = {"gte": float(min_vram_gb) * 1024.0}
        if max_dph is not None and max_dph > 0:
            query["dph_total"] = {"lte": float(max_dph)}
        if gpu_name and gpu_name.strip():
            query["gpu_name"] = {"eq": gpu_name.strip()}

        data = self._request("POST", "/api/v0/bundles/", json_body=query)
        offers = data.get("offers") or []
        out: list[dict[str, Any]] = []
        for item in offers:
            dph = float(item.get("dph_total") or 0.0)
            if not math.isfinite(dph) or dph <= 0:
                continue
            out.append(
                {
                    "id": int(item["id"]),
                    "gpu_name": str(item.get("gpu_name") or "GPU"),
                    "num_gpus": int(item.get("num_gpus") or 1),
                    "vram_gb": round(float(item.get("gpu_ram") or 0.0) / 1024.0, 2),
                    "cpu_cores": float(item.get("cpu_cores_effective") or item.get("cpu_cores") or 0.0),
                    "ram_gb": round(float(item.get("cpu_ram") or 0.0) / 1024.0, 2),
                    "disk_gb": round(float(item.get("disk_space") or 0.0), 1),
                    "dph_total": round(dph, 4),
                    "min_bid": float(item.get("min_bid") or 0.0) or None,
                    "reliability": round(float(item.get("reliability2") or item.get("reliability") or 0.0), 4),
                    "inet_down_mbps": round(float(item.get("inet_down") or 0.0), 1),
                    "inet_up_mbps": round(float(item.get("inet_up") or 0.0), 1),
                    "geolocation": str(item.get("geolocation") or ""),
                    "verified": bool(item.get("verified")),
                    "interruptible": interruptible,
                }
            )
        return out

    def list_instances(self) -> list[dict[str, Any]]:
        data = self._request("GET", "/api/v1/instances/")
        raw_items = data.get("instances") if isinstance(data, dict) else data
        out: list[dict[str, Any]] = []
        for item in raw_items or []:
            direct = (item.get("ports") or {}).get("22/tcp") or []
            host = item.get("public_ipaddr") if direct else item.get("ssh_host")
            port = direct[0].get("HostPort") if direct else item.get("ssh_port")
            dph = float(item.get("dph_total") or 0.0)
            out.append(
                {
                    "id": int(item["id"]),
                    "label": str(item.get("label") or ""),
                    "status": str(item.get("actual_status") or item.get("cur_state") or "unknown"),
                    "gpu_name": str(item.get("gpu_name") or "GPU"),
                    "num_gpus": int(item.get("num_gpus") or 1),
                    "disk_gb": float(item.get("disk_space") or 0.0),
                    "ssh_host": str(host or ""),
                    "ssh_port": int(port) if port and str(port).isdigit() else None,
                    "dph_total": round(dph, 4) if math.isfinite(dph) else 0.0,
                    "image": str(item.get("image_uuid") or ""),
                    "volume_id": item.get("volume_info", {}).get("id") if isinstance(item.get("volume_info"), dict) else item.get("volume_id"),
                }
            )
        return out

    def create_instance(
        self,
        offer_id: int,
        *,
        image: str = DEFAULT_VAST_IMAGE,
        disk_gb: float = 40.0,
        onstart: str | None = None,
        label: str | None = None,
        env: dict[str, str] | None = None,
        volume_id: int | None = None,
        mount_path: str = "/workspace/data",
        interruptible: bool = False,
        bid_price: float | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "client_id": "me",
            "image": image,
            "disk": float(disk_gb),
            "ssh": True,
            "direct": True,
        }
        if label:
            body["label"] = label
        if onstart:
            body["onstart"] = onstart
        if env:
            body["env"] = env
        if interruptible and bid_price is not None:
            body["price"] = float(bid_price)
        if volume_id is not None:
            body["volume_info"] = {
                "create_new": False,
                "volume_id": int(volume_id),
                "mount_path": mount_path,
            }
        return self._request("PUT", f"/api/v0/asks/{int(offer_id)}/", json_body=body)

    def stop_instance(self, instance_id: int) -> dict[str, Any]:
        return self._request("PUT", f"/api/v0/instances/{int(instance_id)}/", json_body={"state": "stopped"})

    def start_instance(self, instance_id: int) -> dict[str, Any]:
        return self._request("PUT", f"/api/v0/instances/{int(instance_id)}/", json_body={"state": "running"})

    def destroy_instance(self, instance_id: int) -> dict[str, Any]:
        return self._request("DELETE", f"/api/v0/instances/{int(instance_id)}/")

    def request_logs(self, instance_id: int, *, tail: int = 200) -> dict[str, Any]:
        return self._request(
            "PUT",
            f"/api/v0/instances/request_logs/{int(instance_id)}/",
            json_body={"tail": str(max(10, min(tail, 2000)))},
        )

    def list_volumes(self) -> list[dict[str, Any]]:
        data = self._request("GET", "/api/v0/volumes/")
        volumes = data.get("volumes") if isinstance(data, dict) else data
        return [
            {
                "id": int(v["id"]),
                "name": str(v.get("name") or f"vol-{v['id']}"),
                "size_gb": float(v.get("size") or v.get("disk_space") or 0.0),
                "status": str(v.get("status") or "unknown"),
                "machine_id": v.get("machine_id"),
                "dph": float(v.get("dph_total") or v.get("storage_cost") or 0.0),
            }
            for v in (volumes or [])
            if isinstance(v, dict) and v.get("id") is not None
        ]

    def create_volume(self, *, size_gb: int, name: str = "", offer_id: int | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"size": int(size_gb)}
        if name:
            body["name"] = name
        if offer_id is not None:
            body["id"] = int(offer_id)
        return self._request("PUT", "/api/v0/volumes/", json_body=body)

    def delete_volume(self, volume_id: int) -> dict[str, Any]:
        return self._request("DELETE", f"/api/v0/volumes/{int(volume_id)}/")

    def cloud_copy(self, *, src: str, dst: str, instance_id: int) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v0/commands/copy_direct/",
            json_body={
                "src": src,
                "dst": dst,
                "instance_id": int(instance_id),
            },
        )


def _ssh_exec(host: str, port: int, command: str, *, stdin_data: str | None = None, key_path: str | None = None, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    ssh = shutil.which("ssh")
    if not ssh:
        raise FileNotFoundError("OpenSSH client (ssh) is required for Vast.ai remote execution.")
    args = [
        ssh,
        "-oBatchMode=yes",
        "-oStrictHostKeyChecking=accept-new",
        "-oConnectTimeout=10",
        "-p",
        str(port),
    ]
    if key_path:
        args.extend(["-i", key_path])
    args.extend([f"root@{host}", command])
    return subprocess.run(
        args,
        input=stdin_data,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


class VastAIProvider:
    """Ephemeral/spot GPU execution via Vast.ai REST API + SSH + direct cloud storage sync."""

    provider_id = "vast_ai"

    def __init__(
        self,
        secrets: SecretsStore,
        *,
        get_config: Any | None = None,
        client_factory: Any | None = None,
        ssh_runner: Any | None = None,
        record_instance: Any | None = None,
        mark_verified: Any | None = None,
    ) -> None:
        self.secrets = secrets
        self._get_config = get_config
        self._client_factory = client_factory
        self._ssh_runner = ssh_runner or _ssh_exec
        self._record_instance = record_instance
        self._mark_verified = mark_verified

    def _scope(self) -> str:
        return f"provider:{self.provider_id}"

    def _cfg(self) -> dict[str, Any]:
        if callable(self._get_config):
            raw = self._get_config() or {}
            return raw.get("config", raw) if isinstance(raw, dict) else {}
        return {}

    def _api_key(self) -> str | None:
        return self.secrets.get_secret(self._scope(), "api_key")

    def _ssh_key_path(self) -> str | None:
        return self.secrets.get_secret(self._scope(), "ssh_key_path") or self._cfg().get("ssh_key_path")

    def is_available(self) -> bool:
        return bool(self._api_key())

    def client(self) -> VastClient:
        key = self._api_key()
        if not key:
            raise ValueError("Vast.ai API key is not configured. Add it in Providers & Storage.")
        if callable(self._client_factory):
            return self._client_factory(key)
        return VastClient(key)

    def validate_auth(self) -> None:
        self.client().current_user()

    def get_quota_or_balance(self) -> dict[str, Any]:
        if not self.is_available():
            return {"metered": True, "unit": "USD", "configured": False, "balance": None}
        try:
            user = self.client().current_user()
            return {"metered": True, "unit": "USD", "configured": True, **user}
        except Exception as exc:  # noqa: BLE001
            return {"metered": True, "unit": "USD", "configured": True, "balance": None, "error": str(exc)}

    def list_hardware_options(self) -> list[dict[str, Any]]:
        if not self.is_available():
            return []
        cfg = self._cfg()
        return self.client().search_offers(
            disk_gb=float(cfg.get("default_disk_gb") or 40.0),
            min_reliability=float(cfg.get("min_reliability") or 0.95),
            limit=25,
        )

    def list_active_instances(self) -> list[dict[str, Any]]:
        if not self.is_available():
            return []
        return [
            inst
            for inst in self.client().list_instances()
            if inst.get("status") not in ("exited", "destroyed", "offline")
        ]

    def estimate_cost(self, execution: Execution) -> Estimate:
        cfg = execution.spec.read_config(execution.folder) if (execution.folder / "fit.yaml").is_file() else None
        vram_req = None
        est_hours = None
        warnings: list[str] = []
        if cfg is not None:
            analysis = analyze_config(cfg, gpu_vram_gb=24.0)
            vram_req = round(float(analysis["vram"]["total_gb"]), 2)
            toks = int(cfg.optimizer.schedule.total_tokens)
            est_hours = round(max(0.05, toks / 15_000 / 3600), 2) if execution.spec.task.kind == "pretrain" else 0.15

        opts = execution.target_options or {}
        hourly = float(opts.get("hourly_rate") or 0.0)
        offer_vram = None
        if hourly <= 0 and self.is_available():
            try:
                offers = self.client().search_offers(
                    gpu_name=opts.get("gpu_name"),
                    min_vram_gb=max(vram_req or 0.0, float(opts.get("min_vram_gb") or 0.0)) or None,
                    max_dph=opts.get("max_dph"),
                    disk_gb=float(opts.get("disk_gb") or self._cfg().get("default_disk_gb") or 40.0),
                    interruptible=bool(opts.get("interruptible", False)),
                    limit=5,
                )
                if offers:
                    best = offers[0]
                    hourly = float(best["dph_total"])
                    offer_vram = float(best["vram_gb"])
                else:
                    warnings.append("No matching Vast.ai offers found for the requested VRAM/budget.")
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"Could not fetch live Vast.ai offer pricing: {exc}")
        elif not self.is_available():
            warnings.append("Vast.ai API key is not configured.")

        if opts.get("interruptible"):
            warnings.append("Interruptible/spot instance may be preempted; checkpoints sync out automatically.")
        inputs, _ = _job_artifact_dirs(execution)
        transfer = sum(
            int(f.stat().st_size)
            for _, p in inputs
            for f in (p.rglob("*") if p.is_dir() else [p])
            if f.is_file()
        )
        vram_fits = (offer_vram >= vram_req) if (offer_vram is not None and vram_req is not None) else None
        total = round(hourly * est_hours, 4) if (hourly > 0 and est_hours is not None) else None
        return Estimate(
            transfer_bytes=transfer,
            vram_fits=vram_fits,
            hourly_rate=round(hourly, 4),
            unit="USD",
            total=total,
            vram_required_gb=vram_req,
            estimated_duration_hours=est_hours,
            warnings=warnings,
        )

    def provision(self, execution: Execution) -> dict[str, Any]:
        cli = self.client()
        label = f"fit:{execution.spec.job_id}"
        for inst in cli.list_instances():
            if inst.get("label") == label and inst.get("status") not in ("destroyed",):
                if callable(self._record_instance):
                    self._record_instance(self.provider_id, str(inst["id"]), execution.spec.job_id, inst["status"])
                return {
                    **execution.handle,
                    "instance_id": inst["id"],
                    "ssh_host": inst.get("ssh_host"),
                    "ssh_port": inst.get("ssh_port"),
                    "hourly_rate": inst.get("dph_total") or execution.handle.get("hourly_rate", 0.0),
                    "unit": "USD",
                    "label": label,
                }

        opts = execution.target_options or {}
        cfg_defaults = self._cfg()
        disk_gb = float(opts.get("disk_gb") or cfg_defaults.get("default_disk_gb") or 40.0)
        image = str(opts.get("image") or cfg_defaults.get("default_image") or DEFAULT_VAST_IMAGE)
        interruptible = bool(opts.get("interruptible", False))
        offer_id = opts.get("offer_id")
        hourly_rate = float(opts.get("hourly_rate") or 0.0)
        bid_price = opts.get("bid_price")

        if offer_id is None:
            fit_cfg = execution.spec.read_config(execution.folder)
            req_vram = float(analyze_config(fit_cfg, gpu_vram_gb=24.0)["vram"]["total_gb"])
            min_vram = max(req_vram, float(opts.get("min_vram_gb") or 0.0))
            offers = cli.search_offers(
                gpu_name=opts.get("gpu_name"),
                min_vram_gb=min_vram,
                max_dph=opts.get("max_dph"),
                disk_gb=disk_gb,
                interruptible=interruptible,
                min_reliability=float(opts.get("min_reliability") or cfg_defaults.get("min_reliability") or 0.95),
                limit=10,
            )
            if not offers:
                raise RuntimeError("No rentable Vast.ai GPU offers match the VRAM and cost constraints.")
            chosen = offers[0]
            offer_id = int(chosen["id"])
            hourly_rate = float(chosen["dph_total"])
            if interruptible and bid_price is None:
                bid_price = chosen.get("min_bid") or hourly_rate

        onstart = (
            "mkdir -p /workspace/fit_job && "
            "echo FIT_BOOTSTRAPPED > /workspace/fit_job/.boot"
        )
        res = cli.create_instance(
            int(offer_id),
            image=image,
            disk_gb=disk_gb,
            onstart=onstart,
            label=label,
            volume_id=opts.get("volume_id"),
            mount_path=str(opts.get("mount_path") or "/workspace/data"),
            interruptible=interruptible,
            bid_price=bid_price,
        )
        instance_id = res.get("new_contract") or res.get("id")
        if instance_id is None:
            raise RuntimeError(f"Vast.ai did not return an instance ID: {res}")
        if callable(self._record_instance):
            self._record_instance(self.provider_id, str(instance_id), execution.spec.job_id, "creating")
        return {
            **execution.handle,
            "instance_id": int(instance_id),
            "offer_id": int(offer_id),
            "hourly_rate": hourly_rate,
            "unit": "USD",
            "label": label,
            "image": image,
            "disk_gb": disk_gb,
            "volume_id": opts.get("volume_id"),
            "interruptible": interruptible,
        }

    def _resolve_ssh(self, execution: Execution) -> tuple[str, int]:
        host = execution.handle.get("ssh_host")
        port = execution.handle.get("ssh_port")
        if host and port:
            return str(host), int(port)
        inst_id = execution.handle.get("instance_id")
        if inst_id is not None:
            for inst in self.client().list_instances():
                if inst["id"] == int(inst_id) and inst.get("ssh_host") and inst.get("ssh_port"):
                    return str(inst["ssh_host"]), int(inst["ssh_port"])
        raise RuntimeError("Waiting for Vast.ai instance SSH endpoint to become ready.")

    def sync_in(self, execution: Execution, storage: StorageProvider) -> None:
        # Large artifacts sync Cloud Storage <-> Vast Node directly; only tiny job_spec/fit.yaml go over SSH.
        storage.sync_in(execution)
        host, port = self._resolve_ssh(execution)
        spec_json = (execution.folder / "job_spec.json").read_text(encoding="utf-8")
        fit_yaml = (execution.folder / "fit.yaml").read_text(encoding="utf-8")
        remote_dir = f"/workspace/fit_job/{execution.spec.job_id}"
        self._ssh_runner(
            host,
            port,
            f"mkdir -p {shlex.quote(remote_dir)} && cat > {shlex.quote(remote_dir + '/job_spec.json')}",
            stdin_data=spec_json,
            key_path=self._ssh_key_path(),
        )
        self._ssh_runner(
            host,
            port,
            f"cat > {shlex.quote(remote_dir + '/fit.yaml')}",
            stdin_data=fit_yaml,
            key_path=self._ssh_key_path(),
        )
        if hasattr(storage, "remote_sync_command"):
            remote_cmd = storage.remote_sync_command("in", f"jobs/{execution.spec.job_id}/in", f"{remote_dir}/inputs")
            env_map = storage.remote_env() if hasattr(storage, "remote_env") else {}
            env_lines = "\n".join(f"export {k}={shlex.quote(v)}" for k, v in env_map.items())
            self._ssh_runner(
                host,
                port,
                "bash -s",
                stdin_data=f"{env_lines}\n{remote_cmd}\n",
                key_path=self._ssh_key_path(),
                timeout=1800,
            )

    def start_job(self, execution: Execution) -> dict[str, Any]:
        host, port = self._resolve_ssh(execution)
        remote_dir = f"/workspace/fit_job/{execution.spec.job_id}"
        cmd = (
            f"mkdir -p {shlex.quote(remote_dir)} && "
            f"nohup python3 -m fit.workers.runner --job-spec {shlex.quote(remote_dir + '/job_spec.json')} "
            f"--project-dir {shlex.quote(remote_dir)} > {shlex.quote(remote_dir + '/stdout.log')} 2>&1 < /dev/null & "
            f"echo $! > {shlex.quote(remote_dir + '/runner.pid')}"
        )
        self._ssh_runner(host, port, cmd, key_path=self._ssh_key_path())
        return {**execution.handle, "ssh_host": host, "ssh_port": port, "remote_dir": remote_dir}

    def poll_telemetry(self, execution: Execution, cursor: int) -> Poll:
        inst_id = execution.handle.get("instance_id")
        if inst_id is not None:
            instances = {i["id"]: i for i in self.client().list_instances()}
            inst = instances.get(int(inst_id))
            if inst is None or inst.get("status") in ("exited", "destroyed"):
                return Poll(State.PREEMPTED, [], cursor, "Vast.ai instance disappeared or was preempted.")
            if callable(self._record_instance):
                self._record_instance(self.provider_id, str(inst_id), execution.spec.job_id, inst["status"])

        host, port = self._resolve_ssh(execution)
        remote_dir = execution.handle.get("remote_dir") or f"/workspace/fit_job/{execution.spec.job_id}"
        probe_cmd = (
            f"python3 -c \"import json,os; from pathlib import Path; "
            f"d=Path({remote_dir!r}); t=d/'telemetry.jsonl'; "
            f"rows=[]; cur={int(cursor)}; "
            f"if t.exists(): "
            f"  f=t.open('rb'); f.seek(cur); "
            f"  [rows.append(json.loads(l)) for l in (f.readline() for _ in range(100)) if l.endswith(b'\\n')]; cur=f.tell(); "
            f"done=(d/'runner.done').is_file(); "
            f"st=json.loads((d/'status.json').read_text()) if (d/'status.json').is_file() else None; "
            f"print(json.dumps({{'rows':rows,'cursor':cur,'done':done,'status':st}}))\""
        )
        proc = self._ssh_runner(host, port, probe_cmd, key_path=self._ssh_key_path())
        if proc.returncode != 0 or not (proc.stdout or "").strip():
            return Poll(None, [], cursor)
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        samples = [Telemetry.model_validate(s) for s in payload.get("rows") or []]
        next_cursor = int(payload.get("cursor", cursor))
        if not payload.get("done"):
            return Poll(None, samples, next_cursor)
        st = payload.get("status") or {}
        outcome = {
            "completed": State.COMPLETED,
            "failed": State.FAILED,
            "cancelled": State.CANCELLED,
            "paused": State.PREEMPTED,
        }.get(st.get("status"), State.FAILED)
        return Poll(outcome, samples, next_cursor, (st.get("error") or {}).get("message"))

    def stream_logs(self, execution: Execution, cursor: int) -> tuple[list[dict[str, Any]], int]:
        inst_id = execution.handle.get("instance_id")
        if inst_id is None:
            return [], cursor
        try:
            res = self.client().request_logs(int(inst_id), tail=200)
            text = str(res.get("result_url") or res.get("logs") or "")
            lines = [ln for ln in text.splitlines() if ln.strip()]
            new_lines = lines[cursor:]
            entries = [{"ts": time.time(), "level": "INFO", "message": ln} for ln in new_lines]
            return entries, len(lines)
        except Exception:  # noqa: BLE001
            return [], cursor

    def sync_out(self, execution: Execution, storage: StorageProvider) -> str | None:
        try:
            host, port = self._resolve_ssh(execution)
            remote_dir = execution.handle.get("remote_dir") or f"/workspace/fit_job/{execution.spec.job_id}"
            if hasattr(storage, "remote_sync_command"):
                remote_cmd = storage.remote_sync_command(
                    "out", f"jobs/{execution.spec.job_id}/checkpoints", f"{remote_dir}/checkpoints"
                )
                env_map = storage.remote_env() if hasattr(storage, "remote_env") else {}
                env_lines = "\n".join(f"export {k}={shlex.quote(v)}" for k, v in env_map.items())
                self._ssh_runner(
                    host,
                    port,
                    "bash -s",
                    stdin_data=f"{env_lines}\n{remote_cmd}\n",
                    key_path=self._ssh_key_path(),
                    timeout=1800,
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Vast remote sync_out best-effort skipped: %s", exc)
        return storage.sync_out(execution)

    def request_cancel(self, execution: Execution, *, force: bool = False) -> None:
        try:
            host, port = self._resolve_ssh(execution)
            remote_dir = execution.handle.get("remote_dir") or f"/workspace/fit_job/{execution.spec.job_id}"
            self._ssh_runner(
                host,
                port,
                f"mkdir -p {shlex.quote(remote_dir)} && touch {shlex.quote(remote_dir + '/cancel.request')}",
                key_path=self._ssh_key_path(),
            )
            if force:
                self._ssh_runner(
                    host,
                    port,
                    f"test -f {shlex.quote(remote_dir + '/runner.pid')} && kill -TERM $(cat {shlex.quote(remote_dir + '/runner.pid')}) || true",
                    key_path=self._ssh_key_path(),
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Vast SSH cancel best-effort skipped: %s", exc)

    def cancel_and_teardown(self, execution: Execution, outcome: State, *, force: bool = False) -> None:
        inst_id = execution.handle.get("instance_id")
        if inst_id is None:
            return
        if outcome == State.FAILED and execution.limits.keep_alive_on_failure and not force:
            return
        cli = self.client()
        cli.destroy_instance(int(inst_id))
        remaining = {inst["id"] for inst in cli.list_instances() if inst.get("status") != "destroyed"}
        if int(inst_id) in remaining:
            raise RuntimeError(f"Vast.ai instance {inst_id} still listed as active after destroy request.")
        if callable(self._mark_verified):
            self._mark_verified(self.provider_id, str(inst_id), "destroyed")
