"""OS-agnostic default paths for FIT Hybrid Training and Thai corpora."""

from __future__ import annotations

import os
from pathlib import Path


def default_projects_base(projects_root: Path | None = None) -> Path:
    if projects_root is not None:
        return Path(projects_root).resolve()
    env = os.environ.get("FIT_PROJECTS_ROOT")
    if env and env.strip():
        return Path(env.strip()).expanduser().resolve()
    return (Path.home() / "FIT_Projects").resolve()


def default_hybrid_root(projects_root: Path | None = None) -> Path:
    env = os.environ.get("FIT_HYBRID_ROOT")
    if env and env.strip():
        return Path(env.strip()).expanduser().resolve()
    return default_projects_base(projects_root) / "thai470"


def default_corpus_root(projects_root: Path | None = None) -> Path:
    env = os.environ.get("FIT_THAI_CORPUS")
    if env and env.strip():
        return Path(env.strip()).expanduser().resolve()
    return default_projects_base(projects_root) / "datasets" / "thai_corpus"


def poll_hybrid_cancel(control_path: Path | None, folder: Path | None = None) -> str | None:
    """Return 'cancel' or 'pause' if control.json or legacy STOP marker requests a stop."""
    import json

    if control_path is not None and control_path.is_file():
        try:
            payload = json.loads(control_path.read_text(encoding="utf-8"))
            action = str(payload.get("action") or "").lower()
            if action in ("cancel", "pause", "stop"):
                return action
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    if folder is not None and (folder / "STOP").exists():
        return "pause"
    return None
