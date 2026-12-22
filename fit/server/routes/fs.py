"""Local filesystem and drive browser API for zero-copy external dataset and project selection."""

from __future__ import annotations

import ctypes
import os
import shutil
import string
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request

router = APIRouter(prefix="/api/fs", tags=["fs"])


def _strip_quotes(raw: str | None) -> str:
    text = (raw or "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        text = text[1:-1].strip()
    if os.name == "nt" and len(text) == 2 and text[1] == ":" and text[0].isalpha():
        text = f"{text}\\"
    return text


def _disk_info(path: Path) -> dict[str, int] | None:
    try:
        usage = shutil.disk_usage(path)
        return {
            "total_bytes": int(usage.total),
            "used_bytes": int(usage.used),
            "free_bytes": int(usage.free),
        }
    except OSError:
        return None


def _windows_drives() -> list[str]:
    if hasattr(os, "listdrives"):
        return list(os.listdrives())
    mask = int(ctypes.windll.kernel32.GetLogicalDrives())  # type: ignore[attr-defined]
    drives: list[str] = []
    for idx, letter in enumerate(string.ascii_uppercase):
        if mask & (1 << idx):
            drives.append(f"{letter}:\\")
    return drives


def _list_roots() -> list[dict[str, Any]]:
    candidates: list[Path] = []
    if os.name == "nt":
        for drv in _windows_drives():
            candidates.append(Path(drv))
    else:
        candidates.append(Path("/"))
        for mount_base in (Path("/mnt"), Path("/media"), Path("/Volumes")):
            if mount_base.is_dir():
                try:
                    for child in sorted(mount_base.iterdir()):
                        if child.is_dir():
                            candidates.append(child)
                except OSError:
                    pass
        candidates.append(Path.home())

    roots: list[dict[str, Any]] = []
    seen: set[str] = set()
    for cand in candidates:
        try:
            if not cand.exists():
                continue
            resolved = cand.resolve()
        except OSError:
            continue
        key = str(resolved)
        if key in seen:
            continue
        disk = _disk_info(resolved)
        if disk is None:
            continue
        seen.add(key)
        label = (
            key.rstrip("\\") if os.name == "nt" and key.endswith(":\\") else (resolved.name or key)
        )
        roots.append(
            {
                "path": key,
                "label": label,
                **disk,
            }
        )
    return roots


@router.get("/roots")
def list_fs_roots(request: Request) -> dict[str, Any]:
    state = request.app.state.fit
    return {
        "roots": _list_roots(),
        "home": str(Path.home().resolve()),
        "cwd": str(Path.cwd().resolve()),
        "projects_root": str(state.projects_root.resolve()),
        "active_project": str(state.active_project.resolve()) if state.active_project else None,
        "project_drive": _disk_info(state.active_project or state.projects_root),
    }


@router.get("/browse")
def browse_fs(
    path: str | None = None,
    extensions: str = "",
    include_files: bool = True,
    limit: int = 500,
) -> dict[str, Any]:
    clean_path = _strip_quotes(path)
    if not clean_path:
        return {
            "current_path": None,
            "parent_path": None,
            "roots": _list_roots(),
            "entries": [],
            "disk": None,
            "parquet_count": 0,
            "has_fit_project": False,
            "truncated": False,
        }

    target = Path(clean_path).expanduser()
    try:
        exists = target.exists()
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid path {clean_path!r}: {exc}") from exc
    if not exists:
        raise HTTPException(status_code=404, detail=f"Path not found: {clean_path}")

    if target.is_file():
        target = target.parent

    resolved = target.resolve()
    parent_path = str(resolved.parent) if resolved.parent != resolved else None

    allowed_exts: set[str] = set()
    for raw_ext in extensions.split(","):
        ext = raw_ext.strip().lower()
        if not ext:
            continue
        if not ext.startswith("."):
            ext = f".{ext}"
        allowed_exts.add(ext)

    clamped_limit = max(1, min(2000, int(limit)))
    dirs: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    parquet_count = 0

    try:
        with os.scandir(resolved) as scan:
            for entry in scan:
                try:
                    is_dir = entry.is_dir()
                    if is_dir:
                        try:
                            is_fit_project = (Path(entry.path) / "fit.yaml").is_file()
                        except OSError:
                            is_fit_project = False
                        dirs.append(
                            {
                                "name": entry.name,
                                "path": str(Path(entry.path).resolve()),
                                "is_dir": True,
                                "is_fit_project": is_fit_project,
                            }
                        )
                        continue

                    if not entry.is_file():
                        continue
                    if entry.name.lower().endswith(".parquet"):
                        parquet_count += 1
                    if not include_files:
                        continue
                    if allowed_exts and Path(entry.name).suffix.lower() not in allowed_exts:
                        continue
                    size_bytes = int(entry.stat().st_size)
                    files.append(
                        {
                            "name": entry.name,
                            "path": str(Path(entry.path).resolve()),
                            "is_dir": False,
                            "size_bytes": size_bytes,
                        }
                    )
                except OSError:
                    continue
    except PermissionError as exc:
        raise HTTPException(
            status_code=403,
            detail=f"Permission denied accessing {resolved}: {exc}",
        ) from exc
    except OSError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Unable to read directory {resolved}: {exc}",
        ) from exc

    dirs.sort(key=lambda item: item["name"].lower())
    files.sort(key=lambda item: item["name"].lower())
    all_entries = [*dirs, *files]
    truncated = len(all_entries) > clamped_limit

    try:
        has_fit_project = (resolved / "fit.yaml").is_file()
    except OSError:
        has_fit_project = False

    return {
        "current_path": str(resolved),
        "parent_path": parent_path,
        "roots": _list_roots(),
        "disk": _disk_info(resolved),
        "parquet_count": parquet_count,
        "has_fit_project": has_fit_project,
        "truncated": truncated,
        "entries": all_entries[:clamped_limit],
    }
