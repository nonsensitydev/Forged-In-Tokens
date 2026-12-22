"""Plugin registry introspection endpoint exposing all 12 FIT registries & JSON schemas."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from fit.core import registry

router = APIRouter(prefix="/api", tags=["plugins"])


@router.get("/plugins")
def list_plugins() -> dict[str, Any]:
    return {"registries": registry.catalog()}
