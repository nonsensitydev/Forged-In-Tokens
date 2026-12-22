"""FastAPI API route registration."""

from __future__ import annotations

from fastapi import FastAPI

from fit.server.routes import (
    config,
    conversations,
    data,
    evals,
    export,
    forensics,
    fs,
    hybrid,
    mcp,
    plugins,
    posttrain,
    probe,
    projects,
    queue,
    runs,
    services,
    storage,
    surgery,
    telemetry,
    tokenizer,
)


def register_routes(app: FastAPI) -> None:
    for mod in (
        projects,
        fs,
        hybrid,
        services,
        storage,
        plugins,
        posttrain,
        mcp,
        evals,
        config,
        conversations,
        data,
        tokenizer,
        probe,
        queue,
        runs,
        telemetry,
        forensics,
        surgery,
        export,
    ):
        app.include_router(mod.router)


__all__ = ["register_routes"]
