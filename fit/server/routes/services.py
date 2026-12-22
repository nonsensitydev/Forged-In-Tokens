"""Explicit account checks and public Hub search. No credentials in API responses."""

import json
import math
import re
import threading
from typing import Literal

import httpx
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from fit.hybrid.activity import track
from fit.hybrid.cloud import upload
from fit.hybrid.storage import Store, address, verify
from fit.server.routes.hybrid import root
from fit.server.security import is_loopback_host

router = APIRouter(prefix="/api/server/local", tags=["services"])


@router.get("/datasets")
def search(
    q: str = "",
    language: Literal["th", "en", "all"] = "th",
    kind: Literal["sft", "corpus", "tools", "all"] = "all",
):
    terms = {"sft": "instruct", "corpus": "", "tools": "function calling", "all": ""}
    params = {"sort": "downloads", "limit": 100, "full": "true"}
    if language != "all":
        params["filter"] = "language:" + language
    query = q.strip()[:100] or terms[kind]
    if query:
        params["search"] = query
    try:
        r = httpx.get("https://huggingface.co/api/datasets", params=params, timeout=16)
        r.raise_for_status()
        rows = []
        for item in r.json():
            name = item["id"]
            if not re.fullmatch(r"[\w.-]+/[\w.-]+", name) or item.get("private"):
                continue
            tags = item.get("tags") or []
            if any(tag in tags for tag in ("modality:image", "modality:audio", "modality:video")):
                continue
            # Evaluation examples in the training set invalidate later benchmark scores.
            if kind != "all" and re.search(
                r"benchmark|ifeval|evaluation|leaderboard|(?:^|[/_.-])(?:eval|test|mmlu|hellaswag|gsm8k|humaneval|arc.challenge)(?:$|[/_.-])",
                name,
                re.IGNORECASE,
            ):
                continue
            card = item.get("cardData") or {}
            text = " ".join([name, *tags]).lower()
            match = {
                "sft": r"sft|instruct|conversation|chat|assistant|question.answering|dialog",
                "corpus": r"wiki|web|corpus|pretrain|news|book|crawl|/c4\b|/mc4\b|text-generation|text-corpus",
                "tools": r"function|tool",
                "all": ".",
            }
            if not re.search(match[kind], text):
                continue
            rows.append(
                {
                    "id": name,
                    "downloads": item.get("downloads", 0),
                    "license": str(card.get("license") or "Check card")[:80],
                    "gated": bool(item.get("gated")),
                    "formats": [tag[7:] for tag in tags if tag.startswith("format:")][:4],
                }
            )
        return {"results": rows[:30]}
    except (ValueError, httpx.HTTPError, KeyError, TypeError) as exc:
        raise HTTPException(502, "Dataset search is unavailable. Please retry.") from exc


class Account(BaseModel):
    provider: Literal["vast", "gs", "hf", "sb"]
    list_instances: bool = False
    location: str = Field(default="", max_length=160)
    hours: float = Field(default=0, ge=0, le=100000)
    hourly: float = Field(default=0, ge=0, le=100000)


def _access(request, req):
    policy = request.app.state.fit.security
    if policy.mode != "local" or not is_loopback_host(policy.bind_host):
        raise HTTPException(403, "Use the local FIT client to manage cloud credentials.")
    token = request.headers.get("x-fit-provider-key", "").strip()
    if not token and req.provider != "gs":
        raise HTTPException(400, "Enter an access key first.")
    if req.provider != "vast":
        address(req.provider + "://" + req.location)
    return token or None


def _instances(token):
    """Read the first page and expose only fields needed for a connection."""
    response = httpx.get(
        "https://console.vast.ai/api/v1/instances/",
        headers={"Authorization": "Bearer " + token},
        timeout=10,
        trust_env=False,
    )
    response.raise_for_status()
    rows = []
    for item in response.json()["instances"]:
        if item.get("actual_status") != "running":
            continue
        direct = (item.get("ports") or {}).get("22/tcp") or []
        host = item.get("public_ipaddr") if direct else item.get("ssh_host")
        port = direct[0].get("HostPort") if direct else item.get("ssh_port")
        if (
            not host
            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", host)
            or not str(port).isdigit()
            or not 0 < int(port) < 65536
        ):
            continue
        hourly = float(item.get("dph_total") or 0)
        rows.append(
            {
                "id": int(item["id"]),
                "gpu": str(item.get("gpu_name") or "GPU")[:60],
                "host": host,
                "port": int(port),
                "hourly": hourly if math.isfinite(hourly) and hourly > 0 else None,
            }
        )
    return rows


@router.post("/account")
def account(req: Account, request: Request):
    token = _access(request, req)
    try:
        if req.provider == "vast":
            from fit.orchestration.vast import parse_vast_user_funds

            r = httpx.get(
                "https://console.vast.ai/api/v0/users/current/",
                headers={"Authorization": "Bearer " + token},
                timeout=12,
                trust_env=False,
            )
            r.raise_for_status()
            data = r.json()
            funds = parse_vast_user_funds(data)
            balance = funds["balance"]
            if not math.isfinite(balance):
                raise ValueError
            cost = req.hours * req.hourly
            result = {
                "balance": balance,
                "credit": funds["credit"],
                "cash_balance": funds["cash_balance"],
                "total_spend": funds["total_spend"],
                "has_ssh_key": funds["has_ssh_key"],
                "estimate": cost,
                "enough": balance >= cost if cost else None,
            }
            if req.list_instances:
                try:
                    result["instances"] = _instances(token)
                except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
                    result["instances"] = None
            return result
        store = Store(req.provider + "://" + req.location, token=token)
        if req.provider == "gs":
            needed = ["storage.objects.get", "storage.objects.create", "storage.objects.delete"]
            if set(store.bucket.test_iam_permissions(needed)) != set(needed):
                raise HTTPException(
                    403,
                    "Grant object read, create and overwrite permissions on this private bucket.",
                )
        return {"connected": True}
    except HTTPException:
        raise
    except ImportError:
        raise HTTPException(503, "Install requirements-cloud.txt on the FIT client.") from None
    except Exception:  # noqa: BLE001 - SDK errors can contain secrets or signed URLs
        raise HTTPException(
            400, "Connection failed. Check the key, destination, privacy settings and permissions."
        ) from None


@router.post("/transfer")
def transfer(req: Account, request: Request):
    token = _access(request, req)
    if req.provider == "vast":
        raise HTTPException(400, "Select a storage provider.")
    folder = root()
    try:
        verify(folder)
    except (OSError, KeyError, ValueError):
        raise HTTPException(409, "Finish local packing and smoke checks first.") from None
    try:
        plan = json.loads((folder / "cloud.json").read_bytes())
    except (OSError, ValueError):
        raise HTTPException(409, "Save cloud settings first.") from None
    if plan.get("provider") != req.provider or plan.get("location") != req.location:
        raise HTTPException(409, "Save this destination before uploading.")
    state = request.app.state.fit
    if not state.transfer_lock.acquire(False):
        raise HTTPException(409, "An upload is already running.")

    def send():
        try:
            with track(folder / "bulk", "upload"):
                upload(folder, token, req.provider + "://" + req.location)
        except Exception:  # noqa: BLE001 - SDK errors can contain secrets or signed URLs
            # Errors from provider SDKs may contain signed URLs.
            return
        finally:
            state.transfer_lock.release()

    threading.Thread(target=send, daemon=True).start()
    return {"started": True}


def _fetch_vast_public_prices() -> list[dict] | None:
    """Fetch public unauthenticated Vast.ai on-demand GPU market offers (best effort)."""
    try:
        resp = httpx.post(
            "https://console.vast.ai/api/v0/bundles/",
            json={
                "limit": 100,
                "type": "on-demand",
                "rentable": {"eq": True},
                "verified": {"eq": True},
                "order": [["dph_total", "asc"]],
            },
            timeout=6,
            trust_env=False,
        )
        resp.raise_for_status()
        offers = resp.json().get("offers") or []
        buckets: dict[str, list[float]] = {}
        wanted = ("RTX 4090", "RTX 5090", "RTX 3090", "A100", "H100", "L40S")
        for offer in offers:
            gpu = str(offer.get("gpu_name") or "")
            dph = offer.get("dph_total")
            if not isinstance(dph, (int, float)) or not math.isfinite(dph) or dph <= 0:
                continue
            for label in wanted:
                if label.lower() in gpu.lower():
                    buckets.setdefault(label, []).append(float(dph))
                    break
        if not buckets:
            return None
        rows = []
        for label in wanted:
            vals = sorted(buckets.get(label) or [])
            if not vals:
                continue
            rows.append(
                {
                    "gpu": label,
                    "min_hourly_usd": round(vals[0], 3),
                    "median_hourly_usd": round(vals[len(vals) // 2], 3),
                    "offers": len(vals),
                }
            )
        return rows or None
    except Exception:  # noqa: BLE001 - network may be offline or rate-limited
        return None


def _fetch_colab_public_pricing() -> list[str] | None:
    """Best-effort scrape of headline pricing tiers from Colab's public signup page."""
    try:
        resp = httpx.get(
            "https://colab.research.google.com/signup/pricing",
            timeout=6,
            follow_redirects=True,
            trust_env=False,
        )
        if resp.status_code != 200:
            return None
        text = re.sub(r"<[^>]+>", " ", resp.text)
        text = re.sub(r"\s+", " ", text)
        matches = re.findall(
            r"(?:Pay As You Go|Colab Pro\+|Colab Pro)\s*[^$]{0,40}\$\d+(?:\.\d{2})?(?:\s*/\s*month)?",
            text,
            re.IGNORECASE,
        )
        clean = list(dict.fromkeys(m.strip()[:80] for m in matches))[:4]
        return clean or None
    except Exception:  # noqa: BLE001 - public page may require JS or be unreachable
        return None


@router.get("/provider-info")
def provider_info():
    """Return official cloud provider links, guides, and best-effort live public GPU pricing."""
    vast_prices = _fetch_vast_public_prices()
    colab_tiers = _fetch_colab_public_pricing()
    return {
        "colab": {
            "name": "Google Colab (TPU / GPU)",
            "pricing_url": "https://colab.research.google.com/signup/pricing",
            "console_url": "https://colab.research.google.com/",
            "live_pricing_tiers": colab_tiers,
            "check_credits_note": (
                "Open any Colab notebook, click Runtime -> View resources to see your exact "
                "remaining Compute Units and live burn rate for the active TPU or GPU."
            ),
            "supports_api_balance": False,
        },
        "vast": {
            "name": "Vast.ai (Rented GPU)",
            "pricing_url": "https://cloud.vast.ai/",
            "keys_url": "https://cloud.vast.ai/manage-keys/",
            "billing_url": "https://cloud.vast.ai/billing/",
            "live_gpu_prices": vast_prices,
            "supports_api_balance": True,
        },
        "ssh_gpu": {
            "name": "RunPod / Custom Linux SSH GPU",
            "pricing_url": "https://www.runpod.io/pricing",
            "console_url": "https://www.runpod.io/console/pods",
            "supports_api_balance": False,
        },
    }
