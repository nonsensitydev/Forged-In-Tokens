"""Read only registered, local FIT activity on the selected machine."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fit.hybrid.activity import LABELS
from fit.hybrid.prepare import BULK, COOLDOWN, GRAIN
from fit.server.supervisor import is_pid_alive


def _read(path):
    try:
        value = json.loads(path.read_bytes())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _latest(path):
    # Ignore a possible partial write and bound IO even on a long pretrain.
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 8192))
        for line in reversed(stream.read().split(b"\n")):
            try:
                row = json.loads(line)
                if isinstance(row, dict) and "tokens" in row:
                    return row
            except ValueError:
                continue
    return {}


def _activity(root, marker, now):
    kind = marker["kind"]
    name = marker["folder"]
    if not name or name in {".", ".."} or Path(name).name != name:
        return None
    folder = root / name
    if folder.resolve().parent != root:
        return None
    state = marker["state"]
    started = marker["started"]
    finished = marker.get("finished")
    alive = state == "running" and is_pid_alive(marker["pid"])
    if state == "running" and not alive:
        state = "interrupted"
    row = {"kind": kind, "label": LABELS[kind], "device": marker["device"], "started": started}
    updated = started
    stale_after = None
    if kind in {"smoke", "bulk", "cooldown"}:
        stale_after = 180
        metrics = folder / "metrics.jsonl"
        plan = _read(folder / "plan.json")
        total = plan.get("steps", 0) * plan.get("batch", 0) * GRAIN
        if metrics.is_file():
            updated = max(updated, metrics.stat().st_mtime)
            sample = _latest(metrics)
            row.update(
                current=sample.get("tokens", 0),
                total=total,
                loss=sample.get("loss"),
                rate=sample.get("tokens_s"),
                step=sample.get("step"),
            )
            mean = sample.get("mean_tps")
            if total and mean and mean > 0:
                row["eta"] = max(0, round((total - row["current"]) / mean))
        if state == "interrupted":
            gate = folder / "gate.json"
            if kind == "smoke" and gate.exists() and gate.stat().st_mtime >= started:
                state = "completed" if _read(gate).get("passed") else "failed"
                finished = gate.stat().st_mtime
            elif (folder / "STOP").exists():
                state = "paused"
    elif kind in {"pack", "pilot"}:
        # A single 67M-token shard can take several minutes to commit.
        stale_after = 1200
        progress = folder / "progress.json"
        limits = (50_331_648, 131072, 262144) if kind == "pilot" else (BULK, 4194304, COOLDOWN)
        if progress.is_file():
            updated = max(updated, progress.stat().st_mtime)
            data = _read(progress)
            tokens = data.get("tokens", {})
            row.update(
                current=sum(tokens.values()),
                total=sum(n // GRAIN * GRAIN for n in limits),
                docs=data.get("stats", {}).get("accepted"),
                splits=tokens,
            )
        manifest = folder / "manifest.json"
        if state == "interrupted" and manifest.exists() and manifest.stat().st_mtime >= started:
            state = "completed" if _read(manifest).get("complete") else "failed"
            finished = manifest.stat().st_mtime
    age = max(0, round(now - updated))
    if alive and stale_after and age > stale_after:
        state = "stale"
    if not alive and now - (finished or updated) > (60 if state == "completed" else 86400):
        return None
    if state != "running":
        row.pop("eta", None)
    row.update(state=state, age=age)
    return row


def activity_rows(root: Path):
    rows = []
    now = time.time()
    for kind in LABELS:
        marker = _read(root / ".activity" / f"{kind}.json")
        if marker.get("kind") != kind:
            continue
        try:
            row = _activity(root, marker, now)
            if row:
                rows.append(row)
        except (OSError, ValueError, TypeError, KeyError, OverflowError, AttributeError):
            # A marker or file in transition must not hide the other jobs.
            continue
    return rows
