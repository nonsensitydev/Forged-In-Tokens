"""Small status markers let FIT follow CLI jobs without starting or owning them."""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

LABELS = {
    "smoke": "Smoke training",
    "bulk": "Pretraining",
    "cooldown": "Cooldown training",
    "sft": "Thai SFT",
    "pilot": "Packing pilot data",
    "pack": "Packing Thai data",
    "tokenizer": "Training tokenizer",
    "upload": "Uploading shards",
    "download": "Downloading checkpoint",
    "export": "Exporting weights",
    "import": "Importing weights",
    "eval": "Evaluating Thai chat",
}


def register(folder: Path, kind: str, *, pid: int, started: float, device: str = ""):
    """Record only the output directory name, never arguments or storage credentials."""
    folder = folder.resolve()
    directory = folder.parent / ".activity"
    directory.mkdir(exist_ok=True)
    path = directory / f"{kind}.json"
    row = {
        "kind": kind,
        "pid": pid,
        "started": started,
        "device": device,
        "folder": folder.name,
        "state": "running",
    }
    _write(path, row)
    return path, row


def _write(path, row):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(row), encoding="utf8")
    tmp.replace(path)


@contextmanager
def track(folder: Path, kind: str, device: str = ""):
    # Observability must never prevent a checkpoint, upload or training run.
    try:
        path, row = register(folder, kind, pid=os.getpid(), started=time.time(), device=device)
    except OSError:
        yield
        return
    try:
        yield
    except BaseException:
        row["state"] = "failed"
        raise
    else:
        row["state"] = "completed"
        if (
            kind in {"smoke", "bulk", "cooldown"}
            and not (folder / "export/trainer_state.json").exists()
        ):
            row["state"] = "paused"
    finally:
        row["finished"] = time.time()
        try:
            if json.loads(path.read_bytes()).get("started") == row["started"]:
                _write(path, row)
        except (OSError, ValueError):
            pass
