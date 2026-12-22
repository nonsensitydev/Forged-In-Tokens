"""Shared progress tracking, ETA estimation, and chunked SHA-256 progress helpers."""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

ProgressCallback = Callable[[dict[str, Any]], None]


def _finite_float(value: Any, *, digits: int | None = None) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    if not math.isfinite(val):
        return None
    return round(val, digits) if digits is not None else val


def _sanitize_value(value: Any) -> Any:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _sanitize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(v) for v in value]
    return str(value)


def sha256_file_with_progress(
    path: Path,
    on_chunk: Callable[[int], None] | None = None,
    chunk_size: int = 4 * 1024 * 1024,
) -> str:
    """Compute SHA-256 hex digest in chunks while reporting byte progress."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
            if on_chunk is not None:
                on_chunk(len(chunk))
    return hasher.hexdigest()


class ProgressTracker:
    """Tracks multi-phase or single-phase progress with smoothed EMA throughput and ETA."""

    def __init__(
        self,
        *,
        step_total: int = 1,
        stage_weights: dict[str, tuple[float, float]] | None = None,
        eta_scope: Literal["phase", "job"] = "phase",
    ) -> None:
        now = time.monotonic()
        self.job_started_mono: float = now
        self.phase: str = "starting"
        self.phase_label: str = "Starting"
        self.phase_started_mono: float = now
        self.step_index: int = 1
        self.step_total: int = max(1, int(step_total))
        self.stage_weights: dict[str, tuple[float, float]] = dict(stage_weights or {})
        self.eta_scope: Literal["phase", "job"] = eta_scope
        self.phase_unit: str = "items"
        self.phase_total: float | None = None
        self.ema_rate: float | None = None
        self.last_sample_mono: float = now
        self.last_sample_current: float = 0.0
        self.last_payload: dict[str, Any] | None = None

    def _compute_overall_pct(self, phase: str, phase_pct: float | None) -> float:
        if phase in self.stage_weights:
            w0, w1 = self.stage_weights[phase]
            if phase_pct is not None:
                val = w0 + (w1 - w0) * (phase_pct / 100.0)
            else:
                val = w0
            return min(100.0, max(0.0, float(val)))
        step_base = (self.step_index - 1) / max(1, self.step_total)
        step_span = 1.0 / max(1, self.step_total)
        if phase_pct is not None:
            val = (step_base + step_span * (phase_pct / 100.0)) * 100.0
        else:
            val = step_base * 100.0
        return min(100.0, max(0.0, float(val)))

    def start_phase(
        self,
        phase: str,
        label: str,
        *,
        step_index: int | None = None,
        total: float | None = None,
        unit: str = "items",
        message: str = "",
        indeterminate: bool = False,
        eta_scope: Literal["phase", "job"] | None = None,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = time.monotonic()
        self.phase = str(phase)
        self.phase_label = str(label)
        self.phase_started_mono = now
        if step_index is not None:
            self.step_index = max(1, min(self.step_total, int(step_index)))
        self.phase_unit = str(unit or "items")
        self.phase_total = _finite_float(total)
        self.ema_rate = None
        self.last_sample_mono = now
        self.last_sample_current = 0.0

        eff_scope = eta_scope or self.eta_scope
        eff_total = self.phase_total
        phase_pct = (
            0.0 if (not indeterminate and eff_total is not None and eff_total > 0.0) else None
        )
        overall_pct = self._compute_overall_pct(self.phase, phase_pct)
        elapsed_s = max(0.0, now - self.job_started_mono)

        payload: dict[str, Any] = {
            "phase": self.phase,
            "phase_label": self.phase_label,
            "step_index": int(self.step_index),
            "step_total": int(self.step_total),
            "message": str(message or self.phase_label),
            "current": 0 if eff_total is not None else None,
            "total": eff_total,
            "unit": self.phase_unit,
            "phase_pct": _finite_float(phase_pct, digits=2),
            "overall_pct": _finite_float(overall_pct, digits=2),
            "rate": None,
            "elapsed_s": _finite_float(elapsed_s, digits=2),
            "phase_elapsed_s": 0.0,
            "eta_s": None,
            "eta_scope": eff_scope,
            "indeterminate": bool(indeterminate),
            "details": _sanitize_value(details or {}),
            "updated_at": time.time(),
            "_force": True,
        }
        self.last_payload = payload
        return payload

    def update(
        self,
        current: float,
        total: float | None = None,
        *,
        message: str = "",
        unit: str | None = None,
        indeterminate: bool = False,
        eta_scope: Literal["phase", "job"] | None = None,
        details: dict[str, Any] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        now = time.monotonic()
        elapsed_s = max(0.0, now - self.job_started_mono)
        phase_elapsed_s = max(0.0, now - self.phase_started_mono)

        if unit is not None:
            self.phase_unit = str(unit)
        if total is not None:
            self.phase_total = _finite_float(total)
        eff_total = self.phase_total
        eff_scope = eta_scope or self.eta_scope

        cur_val = _finite_float(current)
        if cur_val is None:
            cur_val = 0.0

        dt = now - self.last_sample_mono
        dc = cur_val - self.last_sample_current
        if dt >= 0.25 and dc > 0.0:
            inst = dc / dt
            if math.isfinite(inst) and inst > 0.0:
                self.ema_rate = (
                    inst if self.ema_rate is None else (0.35 * inst + 0.65 * self.ema_rate)
                )
            self.last_sample_mono = now
            self.last_sample_current = cur_val
        elif self.ema_rate is None and phase_elapsed_s >= 0.25 and cur_val > 0.0:
            avg_rate = cur_val / phase_elapsed_s
            if math.isfinite(avg_rate) and avg_rate > 0.0:
                self.ema_rate = avg_rate

        eff_rate = self.ema_rate
        if eff_rate is None and phase_elapsed_s >= 0.25 and cur_val > 0.0:
            est = cur_val / phase_elapsed_s
            if math.isfinite(est) and est > 0.0:
                eff_rate = est

        phase_pct: float | None = None
        if not indeterminate and eff_total is not None and eff_total > 0.0:
            phase_pct = min(100.0, max(0.0, (100.0 * cur_val) / eff_total))

        overall_pct = self._compute_overall_pct(self.phase, phase_pct)

        eta_s: float | None = None
        if not indeterminate and eff_total is not None and eff_total > 0.0:
            if cur_val >= eff_total:
                eta_s = 0.0
            elif (
                eff_rate is not None
                and eff_rate > 1e-9
                and (phase_elapsed_s >= 0.35 or (cur_val / eff_total) >= 0.02)
            ):
                rem = (eff_total - cur_val) / eff_rate
                if math.isfinite(rem) and rem >= 0.0:
                    eta_s = rem

        payload: dict[str, Any] = {
            "phase": self.phase,
            "phase_label": self.phase_label,
            "step_index": int(self.step_index),
            "step_total": int(self.step_total),
            "message": str(message or self.phase_label),
            "current": _finite_float(cur_val, digits=3),
            "total": eff_total,
            "unit": self.phase_unit,
            "phase_pct": _finite_float(phase_pct, digits=2),
            "overall_pct": _finite_float(overall_pct, digits=2),
            "rate": _finite_float(eff_rate, digits=3),
            "elapsed_s": _finite_float(elapsed_s, digits=2),
            "phase_elapsed_s": _finite_float(phase_elapsed_s, digits=2),
            "eta_s": _finite_float(eta_s, digits=2),
            "eta_scope": eff_scope,
            "indeterminate": bool(indeterminate),
            "details": _sanitize_value(details or {}),
            "updated_at": time.time(),
        }
        if force:
            payload["_force"] = True
        self.last_payload = payload
        return payload

    def complete(
        self,
        message: str = "Completed",
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = time.monotonic()
        elapsed_s = max(0.0, now - self.job_started_mono)
        phase_elapsed_s = max(0.0, now - self.phase_started_mono)
        prev = self.last_payload or {}
        total = self.phase_total if self.phase_total is not None else prev.get("total")
        current = total if total is not None else prev.get("current")
        payload: dict[str, Any] = {
            "phase": "completed",
            "phase_label": "Completed",
            "step_index": int(self.step_total),
            "step_total": int(self.step_total),
            "message": str(message),
            "current": _finite_float(current, digits=3) if current is not None else None,
            "total": _finite_float(total, digits=3) if total is not None else None,
            "unit": self.phase_unit,
            "phase_pct": 100.0,
            "overall_pct": 100.0,
            "rate": _finite_float(self.ema_rate, digits=3),
            "elapsed_s": _finite_float(elapsed_s, digits=2),
            "phase_elapsed_s": _finite_float(phase_elapsed_s, digits=2),
            "eta_s": 0.0,
            "eta_scope": self.eta_scope,
            "indeterminate": False,
            "details": _sanitize_value(details or {}),
            "updated_at": time.time(),
            "_force": True,
        }
        self.last_payload = payload
        return payload


__all__ = ["ProgressCallback", "ProgressTracker", "sha256_file_with_progress"]
