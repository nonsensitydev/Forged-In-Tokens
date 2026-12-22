"""Durable job queue, providers, storage sync, Vast.ai fleet, and orphan sweep REST API."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from fit.orchestration.spec import Limits, Submission, reject_secrets
from fit.orchestration.storage_sync import build_storage_provider
from fit.server.security import is_loopback_host

router = APIRouter(prefix="/api/queue", tags=["queue"])


class CancelQueueJobRequest(BaseModel):
    force: bool = False


class ResumeQueueJobRequest(BaseModel):
    provider_id: str | None = None
    limits: Limits | None = None


class ReassignQueueJobRequest(BaseModel):
    provider_id: str | None = None
    storage_id: str | None = None
    limits: Limits | None = None
    target_options: dict[str, Any] | None = None


class UpdateProviderLimitRequest(BaseModel):
    max_concurrent: int = Field(ge=1)


class UpdateProviderConfigRequest(BaseModel):
    enabled: bool | None = None
    config: dict[str, Any] | None = None


class ProviderCredentialsRequest(BaseModel):
    credentials: dict[str, str]


class CreateStorageTargetRequest(BaseModel):
    id: str = Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,63}$")
    kind: Literal["hf_hub", "s3_compatible", "gdrive"]
    uri: str = Field(min_length=4)
    config: dict[str, Any] = Field(default_factory=dict)
    credentials: dict[str, str] = Field(default_factory=dict)


class CreateVastInstanceRequest(BaseModel):
    offer_id: int
    disk_gb: float = Field(default=40.0, ge=5.0, le=4000.0)
    image: str | None = None
    label: str | None = None
    volume_id: int | None = None
    mount_path: str = "/workspace/data"
    interruptible: bool = False
    bid_price: float | None = None


class CreateVastVolumeRequest(BaseModel):
    size_gb: int = Field(ge=1, le=10000)
    name: str = ""
    offer_id: int | None = None


class SweepOrphansRequest(BaseModel):
    provider_id: str | None = None


class VastSshKeyRequest(BaseModel):
    action: Literal["generate", "sync", "save"] = "sync"
    private_key_path: str | None = None
    public_key: str | None = None


class VastAutoConnectRequest(BaseModel):
    api_key: str | None = None
    ssh_key_path: str | None = None
    sync_ssh: bool = True
    import_instances: bool = True


class PruneQueueJobsRequest(BaseModel):
    states: list[str] = Field(default_factory=lambda: ["CANCELLED", "FAILED"])
    all_projects: bool = False


def _require_credential_access(request: Request) -> None:
    policy = request.app.state.fit.security
    if policy.mode == "local" and not is_loopback_host(policy.bind_host):
        raise HTTPException(
            status_code=403,
            detail="Manage cloud credentials from a local loopback client or authenticated headless server.",
        )


def _serialize_job(row: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in row.items() if k not in ("lease", "lease_until", "limits_json")}
    out["spec"] = json.loads(row["spec"]) if row.get("spec") else None
    out["limits"] = json.loads(row["limits_json"]) if row.get("limits_json") else None
    out["handle"] = json.loads(row["handle"]) if row.get("handle") else {}
    out["telemetry"] = json.loads(row["telemetry"]) if row.get("telemetry") else None
    out["target_options"] = row.get("target_options") or {}
    return out


def _serialize_provider(queue: Any, item: dict[str, Any]) -> dict[str, Any]:
    pid = item["id"]
    prov = queue.providers.get(pid)
    registered = prov is not None or pid == "auto"
    is_avail = (
        True
        if pid == "auto"
        else bool(prov.is_available())
        if (prov is not None and hasattr(prov, "is_available"))
        else registered
    )
    scope = f"provider:{pid}"
    cred_summary = queue.secrets.masked_summary(scope) if pid != "auto" else {}
    quota = None
    if prov is not None:
        try:
            quota = prov.get_quota_or_balance()
        except Exception as exc:  # noqa: BLE001
            quota = {"error": str(exc)}
    active_instances_count = 0
    for inst in queue.store.list_remote_instances():
        if inst["provider_id"] == pid and inst["status"] not in ("destroyed", "stopped", "exited"):
            active_instances_count += 1
    return {
        **item,
        "registered": registered,
        "configured": is_avail,
        "has_credentials": bool(cred_summary),
        "credential_summary": cred_summary,
        "quota": quota,
        "active_instances_count": active_instances_count,
    }


@router.get("/jobs")
def list_queue_jobs(
    request: Request,
    all_projects: bool = False,
    state: str | None = None,
    provider_id: str | None = None,
    limit: int = 200,
) -> dict[str, Any]:
    app_state = request.app.state.fit
    active = app_state.active_project
    if not all_projects and active is None:
        return {"jobs": [], "active_project": None}
    rows = app_state.queue.store.list_jobs(None if all_projects else active)
    if state:
        wanted = state.strip().upper()
        rows = [r for r in rows if r["state"] == wanted]
    if provider_id:
        wanted_provider = provider_id.strip()
        rows = [r for r in rows if r["provider_id"] == wanted_provider]
    rows = rows[: max(1, limit)]
    return {
        "jobs": [_serialize_job(r) for r in rows],
        "active_project": str(active) if active else None,
    }


@router.post("/jobs")
def enqueue_job(req: Submission, request: Request) -> dict[str, Any]:
    app_state = request.app.state.fit
    proj = app_state.require_project()
    row = app_state.queue.enqueue(proj, req)
    return {"job": _serialize_job(row)}


@router.post("/preflight")
def preflight_job(req: Submission, request: Request) -> dict[str, Any]:
    app_state = request.app.state.fit
    proj = app_state.require_project()
    return app_state.queue.preflight(proj, req)


@router.get("/jobs/{job_id}")
def get_queue_job(job_id: str, request: Request, events_limit: int = 200) -> dict[str, Any]:
    queue = request.app.state.fit.queue
    row = queue.store.get(job_id)
    events = queue.store.events(job_id, after=0, limit=max(1, events_limit))
    return {"job": _serialize_job(row), "events": events}


@router.patch("/jobs/{job_id}")
def reassign_queue_job(
    job_id: str, req: ReassignQueueJobRequest, request: Request
) -> dict[str, Any]:
    queue = request.app.state.fit.queue
    row = queue.reassign_job(
        job_id,
        provider_id=req.provider_id,
        storage_id=req.storage_id,
        limits=req.limits,
        target_options=req.target_options,
    )
    return {"job": _serialize_job(row)}


@router.get("/jobs/{job_id}/events")
def get_queue_job_events(
    job_id: str, request: Request, after: int = 0, limit: int = 500
) -> dict[str, Any]:
    queue = request.app.state.fit.queue
    events = queue.store.events(job_id, after=after, limit=max(1, limit))
    return {"job_id": job_id, "events": events}


@router.get("/jobs/{job_id}/logs")
def get_queue_job_logs(job_id: str, request: Request, cursor: int = 0) -> dict[str, Any]:
    queue = request.app.state.fit.queue
    entries, next_cursor = queue.logs(job_id, cursor)
    return {"job_id": job_id, "logs": entries, "cursor": next_cursor}


@router.get("/jobs/{job_id}/colab-notebook")
def download_colab_notebook(job_id: str, request: Request) -> JSONResponse:
    queue = request.app.state.fit.queue
    row = queue.store.get(job_id)
    nb_path = Path(row["project"]) / "jobs" / job_id / "colab_launcher.ipynb"
    if not nb_path.is_file():
        from fit.orchestration.colab import build_colab_notebook

        storage_uri = getattr(queue.storage.get(row["storage_id"]), "uri", "file:.")
        opts = row.get("target_options") or {}
        handle = json.loads(row["handle"] or "{}")
        content = build_colab_notebook(
            job_id=job_id,
            storage_uri=storage_uri,
            runtime_shape=str(handle.get("runtime_shape") or opts.get("runtime_shape") or "T4"),
            mount_drive=bool(handle.get("mount_drive", opts.get("mount_drive", True))),
        )
    else:
        content = json.loads(nb_path.read_text(encoding="utf-8"))
    safe_name = re.sub(r"[^A-Za-z0-9_-]", "_", job_id)
    return JSONResponse(
        content=content,
        headers={"Content-Disposition": f'attachment; filename="FIT_{safe_name}.ipynb"'},
    )


@router.post("/jobs/{job_id}/cancel")
def cancel_queue_job(
    job_id: str,
    request: Request,
    req: CancelQueueJobRequest | None = None,
) -> dict[str, Any]:
    queue = request.app.state.fit.queue
    force = bool(req.force) if req is not None else False
    row = queue.cancel(job_id, force=force)
    return {"job": _serialize_job(row)}


@router.post("/jobs/{job_id}/resume")
def resume_queue_job(
    job_id: str,
    request: Request,
    req: ResumeQueueJobRequest | None = None,
) -> dict[str, Any]:
    queue = request.app.state.fit.queue
    row = queue.resume(
        job_id,
        provider_id=req.provider_id if req is not None else None,
        limits=req.limits if req is not None else None,
    )
    return {"job": _serialize_job(row)}


@router.get("/providers")
def list_queue_providers(request: Request) -> dict[str, Any]:
    queue = request.app.state.fit.queue
    providers = [_serialize_provider(queue, item) for item in queue.store.list_providers()]
    storage_targets = [
        {
            **item,
            "registered": item["id"] in queue.storage,
            "has_credentials": queue.secrets.has_scope(f"storage:{item['id']}"),
            "credential_summary": queue.secrets.masked_summary(f"storage:{item['id']}"),
        }
        for item in queue.store.list_storage_targets()
    ]
    orphans = queue.detect_orphans()
    return {
        "providers": providers,
        "storage_targets": storage_targets,
        "remote_instances": queue.store.list_remote_instances(),
        "orphans_count": len(orphans),
    }


@router.get("/providers/{provider_id}/hardware")
def list_provider_hardware(provider_id: str, request: Request) -> dict[str, Any]:
    queue = request.app.state.fit.queue
    provider = queue.providers.get(provider_id)
    if provider is None:
        raise HTTPException(
            status_code=404,
            detail=f"Compute provider {provider_id!r} is not registered",
        )
    return {"provider_id": provider_id, "hardware": provider.list_hardware_options()}


@router.patch("/providers/{provider_id}")
def update_provider_limit(
    provider_id: str, req: UpdateProviderLimitRequest, request: Request
) -> dict[str, Any]:
    queue = request.app.state.fit.queue
    queue.store.set_limit(provider_id, req.max_concurrent)
    row = next(item for item in queue.store.list_providers() if item["id"] == provider_id)
    return {"provider": _serialize_provider(queue, row)}


@router.put("/providers/{provider_id}/config")
def update_provider_config(
    provider_id: str, req: UpdateProviderConfigRequest, request: Request
) -> dict[str, Any]:
    queue = request.app.state.fit.queue
    if req.config:
        reject_secrets(req.config)
    queue.store.upsert_provider_config(provider_id, enabled=req.enabled, config=req.config)
    row = next(item for item in queue.store.list_providers() if item["id"] == provider_id)
    return {"provider": _serialize_provider(queue, row)}


@router.post("/providers/{provider_id}/credentials")
def set_provider_credentials(
    provider_id: str, req: ProviderCredentialsRequest, request: Request
) -> dict[str, Any]:
    _require_credential_access(request)
    queue = request.app.state.fit.queue
    if provider_id not in queue.providers:
        raise HTTPException(status_code=404, detail=f"Unknown provider {provider_id!r}")
    queue.secrets.set_scope(f"provider:{provider_id}", req.credentials)
    row = next(item for item in queue.store.list_providers() if item["id"] == provider_id)
    return {"provider": _serialize_provider(queue, row)}


@router.delete("/providers/{provider_id}/credentials")
def delete_provider_credentials(provider_id: str, request: Request) -> dict[str, Any]:
    _require_credential_access(request)
    queue = request.app.state.fit.queue
    queue.secrets.delete_scope(f"provider:{provider_id}")
    row = next(
        (item for item in queue.store.list_providers() if item["id"] == provider_id),
        None,
    )
    if row is None:
        raise HTTPException(status_code=404, detail=f"Unknown provider {provider_id!r}")
    return {"provider": _serialize_provider(queue, row)}


@router.post("/providers/{provider_id}/test")
def test_provider_connection(provider_id: str, request: Request) -> dict[str, Any]:
    queue = request.app.state.fit.queue
    return queue.test_provider(provider_id)


# ---- Vast.ai Direct Fleet & Persistent Volume Endpoints ----

def _vast_client(request: Request):
    vast = request.app.state.fit.queue.providers.get("vast_ai")
    if vast is None or not hasattr(vast, "client"):
        raise HTTPException(status_code=404, detail="Vast.ai provider not registered")
    return vast.client()


@router.get("/providers/vast_ai/offers")
def list_vast_offers(
    request: Request,
    gpu_name: str | None = None,
    min_vram_gb: float | None = None,
    max_dph: float | None = None,
    disk_gb: float = 40.0,
    interruptible: bool = False,
    verified_only: bool = True,
    limit: int = 25,
) -> dict[str, Any]:
    cli = _vast_client(request)
    offers = cli.search_offers(
        gpu_name=gpu_name,
        min_vram_gb=min_vram_gb,
        max_dph=max_dph,
        disk_gb=disk_gb,
        interruptible=interruptible,
        verified_only=verified_only,
        limit=limit,
    )
    return {"offers": offers}


@router.get("/providers/vast_ai/instances")
def list_vast_instances(request: Request) -> dict[str, Any]:
    return {"instances": _vast_client(request).list_instances()}


@router.post("/providers/vast_ai/instances")
def create_vast_instance(req: CreateVastInstanceRequest, request: Request) -> dict[str, Any]:
    cli = _vast_client(request)
    kwargs: dict[str, Any] = {
        "disk_gb": req.disk_gb,
        "label": req.label,
        "volume_id": req.volume_id,
        "mount_path": req.mount_path,
        "interruptible": req.interruptible,
        "bid_price": req.bid_price,
    }
    if req.image:
        kwargs["image"] = req.image
    res = cli.create_instance(req.offer_id, **kwargs)
    return {"result": res}


@router.post("/providers/vast_ai/instances/{instance_id}/{action}")
def control_vast_instance(
    instance_id: int,
    action: Literal["stop", "start", "destroy"],
    request: Request,
) -> dict[str, Any]:
    cli = _vast_client(request)
    queue = request.app.state.fit.queue
    if action == "stop":
        res = cli.stop_instance(instance_id)
    elif action == "start":
        res = cli.start_instance(instance_id)
    else:
        res = cli.destroy_instance(instance_id)
        queue.store.mark_remote_instance_verified("vast_ai", str(instance_id), "destroyed")
    return {"instance_id": instance_id, "action": action, "result": res}


@router.get("/providers/vast_ai/volumes")
def list_vast_volumes(request: Request) -> dict[str, Any]:
    return {"volumes": _vast_client(request).list_volumes()}


@router.post("/providers/vast_ai/volumes")
def create_vast_volume(req: CreateVastVolumeRequest, request: Request) -> dict[str, Any]:
    res = _vast_client(request).create_volume(
        size_gb=req.size_gb, name=req.name, offer_id=req.offer_id
    )
    return {"result": res}


@router.delete("/providers/vast_ai/volumes/{volume_id}")
def delete_vast_volume(volume_id: int, request: Request) -> dict[str, Any]:
    res = _vast_client(request).delete_volume(volume_id)
    return {"volume_id": volume_id, "result": res}


@router.get("/providers/vast_ai/ssh-keys")
def get_vast_ssh_keys(request: Request) -> dict[str, Any]:
    from fit.orchestration.vast import discover_local_ssh_keys

    queue = request.app.state.fit.queue
    local_keys = discover_local_ssh_keys()
    saved_path = queue.secrets.get_secret("provider:vast_ai", "ssh_key_path")
    remote_keys: list[dict[str, Any]] = []
    account_has_ssh = False
    account_ssh_preview = ""
    vast = queue.providers.get("vast_ai")
    if vast is not None and getattr(vast, "is_available", lambda: False)():
        try:
            user = vast.client().current_user()
            account_has_ssh = bool(user.get("has_ssh_key"))
            account_ssh_preview = str(user.get("ssh_key_preview") or "")
            remote_keys = vast.client().list_ssh_keys()
        except Exception as exc:  # noqa: BLE001
            remote_keys = [{"error": str(exc)}]
    return {
        "local_keys": local_keys,
        "saved_private_key_path": saved_path,
        "account_has_ssh_key": account_has_ssh,
        "account_ssh_preview": account_ssh_preview,
        "remote_keys": remote_keys,
    }


@router.post("/providers/vast_ai/ssh-keys")
def manage_vast_ssh_key(req: VastSshKeyRequest, request: Request) -> dict[str, Any]:
    from fit.orchestration.vast import discover_local_ssh_keys, generate_fit_ssh_key

    _require_credential_access(request)
    queue = request.app.state.fit.queue
    if req.action == "generate":
        created = generate_fit_ssh_key()
        queue.secrets.set_secret("provider:vast_ai", "ssh_key_path", created["private_key_path"])
        synced = False
        sync_error = None
        vast = queue.providers.get("vast_ai")
        if vast is not None and getattr(vast, "is_available", lambda: False)():
            try:
                vast.client().add_ssh_key(created["public_key"])
                synced = True
            except Exception as exc:  # noqa: BLE001
                sync_error = str(exc)
        return {"generated": created, "synced": synced, "sync_error": sync_error}
    if req.action == "save":
        if not req.private_key_path:
            raise HTTPException(status_code=400, detail="private_key_path is required")
        queue.secrets.set_secret("provider:vast_ai", "ssh_key_path", req.private_key_path.strip())
        return {"saved_private_key_path": req.private_key_path.strip()}
    # action == "sync"
    pub = (req.public_key or "").strip()
    if not pub:
        local_keys = discover_local_ssh_keys()
        if req.private_key_path:
            match = next((k for k in local_keys if k["private_key_path"] == req.private_key_path), None)
            if match and match["public_key"]:
                pub = match["public_key"]
        elif local_keys:
            first_pub = next((k for k in local_keys if k["public_key"]), None)
            if first_pub:
                pub = first_pub["public_key"]
                if first_pub["private_key_path"]:
                    queue.secrets.set_secret("provider:vast_ai", "ssh_key_path", first_pub["private_key_path"])
    if not pub:
        created = generate_fit_ssh_key()
        pub = created["public_key"]
        queue.secrets.set_secret("provider:vast_ai", "ssh_key_path", created["private_key_path"])
    res = _vast_client(request).add_ssh_key(pub)
    return {"synced": True, "result": res}


@router.post("/providers/vast_ai/auto-connect")
def vast_auto_connect(req: VastAutoConnectRequest, request: Request) -> dict[str, Any]:
    """One-click Vast.ai setup: persist API key, check real funds, auto-sync SSH key, list rentals."""
    from fit.orchestration.vast import discover_local_ssh_keys, generate_fit_ssh_key

    _require_credential_access(request)
    queue = request.app.state.fit.queue
    if req.api_key and req.api_key.strip():
        queue.secrets.set_secret("provider:vast_ai", "api_key", req.api_key.strip())
    if req.ssh_key_path and req.ssh_key_path.strip():
        queue.secrets.set_secret("provider:vast_ai", "ssh_key_path", req.ssh_key_path.strip())
    cli = _vast_client(request)
    user = cli.current_user()
    ssh_synced = False
    ssh_note = ""
    if req.sync_ssh and not user.get("has_ssh_key"):
        local_keys = discover_local_ssh_keys()
        pick = next((k for k in local_keys if k["public_key"]), None)
        if pick:
            pub = pick["public_key"]
            if pick["private_key_path"] and not queue.secrets.get_secret("provider:vast_ai", "ssh_key_path"):
                queue.secrets.set_secret("provider:vast_ai", "ssh_key_path", pick["private_key_path"])
        else:
            gen = generate_fit_ssh_key()
            pub = gen["public_key"]
            queue.secrets.set_secret("provider:vast_ai", "ssh_key_path", gen["private_key_path"])
        try:
            cli.add_ssh_key(pub)
            ssh_synced = True
            ssh_note = "Synced local SSH public key to Vast.ai."
        except Exception as exc:  # noqa: BLE001
            ssh_note = f"SSH sync skipped: {exc}"
    instances = cli.list_instances() if req.import_instances else []
    row = next(item for item in queue.store.list_providers() if item["id"] == "vast_ai")
    return {
        "connected": True,
        "user": user,
        "ssh_synced": ssh_synced,
        "ssh_note": ssh_note,
        "instances": instances,
        "provider": _serialize_provider(queue, row),
    }


@router.post("/jobs/prune")
def prune_queue_jobs(req: PruneQueueJobsRequest, request: Request) -> dict[str, Any]:
    app_state = request.app.state.fit
    proj = None if req.all_projects else app_state.active_project
    removed = app_state.queue.store.prune_jobs(tuple(req.states), project=proj)
    return {"removed": removed, "states": [s.upper() for s in req.states]}


@router.delete("/jobs/{job_id}")
def delete_queue_job(job_id: str, request: Request) -> dict[str, Any]:
    deleted = request.app.state.fit.queue.store.delete_job(job_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")
    return {"deleted": job_id}


@router.get("/fleet-summary")
def get_fleet_summary(request: Request) -> dict[str, Any]:
    """Unified dashboard payload for all connected nodes, funds, burn rate, and API key status."""
    app_state = request.app.state.fit
    queue = app_state.queue
    providers = [_serialize_provider(queue, item) for item in queue.store.list_providers()]
    storage_targets = [
        {
            **item,
            "registered": item["id"] in queue.storage,
            "has_credentials": queue.secrets.has_scope(f"storage:{item['id']}"),
            "credential_summary": queue.secrets.masked_summary(f"storage:{item['id']}"),
        }
        for item in queue.store.list_storage_targets()
    ]
    all_jobs = queue.store.list_jobs()
    usd_burn = 0.0
    cu_burn = 0.0
    active_jobs = 0
    queued_jobs = 0
    failed_or_cancelled = 0
    for j in all_jobs:
        st = j["state"]
        if st == "QUEUED":
            queued_jobs += 1
        elif st in ("FAILED", "CANCELLED"):
            failed_or_cancelled += 1
        elif st not in ("COMPLETED", "PREEMPTED"):
            active_jobs += 1
            handle = json.loads(j["handle"] or "{}")
            rate = float(handle.get("hourly_rate") or 0.0)
            if rate > 0:
                if handle.get("unit") == "CU":
                    cu_burn += rate
                else:
                    usd_burn += rate

    vast_info = next((p for p in providers if p["id"] == "vast_ai"), None)
    vast_quota = (vast_info or {}).get("quota") or {}
    colab_info = next((p for p in providers if p["id"] == "google_colab"), None)
    colab_quota = (colab_info or {}).get("quota") or {}
    orphans = queue.detect_orphans()
    ssh_nodes = [
        n.to_public_dict()
        for n in (app_state.nodes.list_nodes() if app_state.nodes is not None else [])
    ]
    return {
        "providers": providers,
        "storage_targets": storage_targets,
        "ssh_nodes": ssh_nodes,
        "orphans": orphans,
        "funds": {
            "vast_available_usd": vast_quota.get("balance"),
            "vast_credit_usd": vast_quota.get("credit"),
            "vast_cash_usd": vast_quota.get("cash_balance"),
            "vast_total_spend_usd": vast_quota.get("total_spend"),
            "vast_has_ssh_key": bool(vast_quota.get("has_ssh_key")),
            "colab_cu_balance": colab_quota.get("balance"),
            "active_usd_per_hour": round(usd_burn, 4),
            "active_cu_per_hour": round(cu_burn, 3),
        },
        "jobs": {
            "total": len(all_jobs),
            "active": active_jobs,
            "queued": queued_jobs,
            "failed_or_cancelled": failed_or_cancelled,
        },
    }


# ---- Storage Targets CRUD & Connection Test ----

@router.get("/storage")
def list_storage_targets(request: Request) -> dict[str, Any]:
    queue = request.app.state.fit.queue
    targets = [
        {
            **item,
            "registered": item["id"] in queue.storage,
            "has_credentials": queue.secrets.has_scope(f"storage:{item['id']}"),
            "credential_summary": queue.secrets.masked_summary(f"storage:{item['id']}"),
        }
        for item in queue.store.list_storage_targets()
    ]
    return {"storage_targets": targets}


@router.post("/storage")
def upsert_storage_target(req: CreateStorageTargetRequest, request: Request) -> dict[str, Any]:
    if req.credentials:
        _require_credential_access(request)
    if req.id == "local":
        raise HTTPException(status_code=400, detail="Cannot overwrite the built-in local target")
    reject_secrets(req.config)
    queue = request.app.state.fit.queue
    # Validate URI shape before persisting.
    build_storage_provider(
        {"id": req.id, "kind": req.kind, "uri": req.uri, "config": req.config},
        queue.secrets,
    )
    row = queue.store.upsert_storage_target(req.id, kind=req.kind, uri=req.uri, config=req.config)
    if req.credentials:
        queue.secrets.set_scope(f"storage:{req.id}", req.credentials)
    queue.reload_storage_targets()
    return {
        "storage_target": {
            **row,
            "registered": row["id"] in queue.storage,
            "has_credentials": queue.secrets.has_scope(f"storage:{row['id']}"),
            "credential_summary": queue.secrets.masked_summary(f"storage:{row['id']}"),
        }
    }


@router.delete("/storage/{storage_id}")
def delete_storage_target(storage_id: str, request: Request) -> dict[str, Any]:
    queue = request.app.state.fit.queue
    deleted = queue.store.delete_storage_target(storage_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Storage target {storage_id!r} not found")
    queue.secrets.delete_scope(f"storage:{storage_id}")
    queue.reload_storage_targets()
    return {"deleted": storage_id}


@router.post("/storage/{storage_id}/test")
def test_storage_target(storage_id: str, request: Request) -> dict[str, Any]:
    return request.app.state.fit.queue.test_storage(storage_id)


# ---- Orphan Instance Detection & Sweep ----

@router.get("/orphans")
def list_orphans(request: Request) -> dict[str, Any]:
    orphans = request.app.state.fit.queue.detect_orphans()
    return {"orphans": orphans, "count": len(orphans)}


@router.post("/orphans/sweep")
def sweep_orphans(request: Request, req: SweepOrphansRequest | None = None) -> dict[str, Any]:
    provider_id = req.provider_id if req is not None else None
    return request.app.state.fit.queue.sweep_orphans(provider_id=provider_id)
