"""SQLite WAL telemetry persistence, metrics.jsonl writer, and streaming LTTB downsampler."""

from __future__ import annotations

import heapq
import json
import math
import sqlite3
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np

XAxisField = Literal["step", "tokens_seen", "wall_time_s"]

_VALID_X_AXES: frozenset[str] = frozenset({"step", "tokens_seen", "wall_time_s"})
_DEFAULT_FETCH_CHUNK = 4096

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    root_path TEXT NOT NULL,
    created_at TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    parent_ids_json TEXT NOT NULL DEFAULT '[]',
    stats_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id)
);

CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    name TEXT NOT NULL,
    mode TEXT NOT NULL,
    model_preset TEXT NOT NULL,
    language_preset TEXT NOT NULL,
    status TEXT NOT NULL,
    parent_checkpoint_id TEXT,
    device TEXT NOT NULL,
    pid INTEGER,
    config_yaml TEXT NOT NULL,
    env_json TEXT NOT NULL DEFAULT '{}',
    git_diff TEXT NOT NULL DEFAULT '',
    started_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    finished_at TEXT,
    FOREIGN KEY (project_id) REFERENCES projects(id)
);

CREATE TABLE IF NOT EXISTS metrics_scalar (
    run_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    tokens_seen INTEGER NOT NULL,
    wall_time_s REAL NOT NULL,
    key TEXT NOT NULL,
    value REAL NOT NULL,
    PRIMARY KEY (run_id, key, step),
    FOREIGN KEY (run_id) REFERENCES runs(id)
);

CREATE TABLE IF NOT EXISTS metrics_layer (
    run_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    layer_idx INTEGER NOT NULL,
    key TEXT NOT NULL,
    value REAL NOT NULL,
    PRIMARY KEY (run_id, key, step, layer_idx),
    FOREIGN KEY (run_id) REFERENCES runs(id)
);

CREATE TABLE IF NOT EXISTS metrics_matrix (
    run_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    key TEXT NOT NULL,
    rows INTEGER NOT NULL,
    cols INTEGER NOT NULL,
    blob_f32 BLOB NOT NULL,
    PRIMARY KEY (run_id, key, step),
    FOREIGN KEY (run_id) REFERENCES runs(id)
);

CREATE TABLE IF NOT EXISTS eval_samples (
    run_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    prompt_id TEXT NOT NULL,
    lang TEXT NOT NULL,
    prompt_text TEXT NOT NULL,
    greedy_output TEXT NOT NULL,
    sampled_output TEXT NOT NULL,
    token_logprobs_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    PRIMARY KEY (run_id, step, prompt_id),
    FOREIGN KEY (run_id) REFERENCES runs(id)
);

CREATE TABLE IF NOT EXISTS eval_benchmarks (
    run_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    benchmark_name TEXT NOT NULL,
    lang TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    value REAL NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (run_id, step, benchmark_name, lang, metric_name),
    FOREIGN KEY (run_id) REFERENCES runs(id)
);

CREATE TABLE IF NOT EXISTS incidents (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    tokens_seen INTEGER NOT NULL,
    kind TEXT NOT NULL,
    severity TEXT NOT NULL,
    loss_value REAL,
    ema_loss REAL,
    z_score REAL,
    batch_manifest_json TEXT NOT NULL DEFAULT '{}',
    decoded_docs_json TEXT NOT NULL DEFAULT '[]',
    layer_anomalies_json TEXT NOT NULL DEFAULT '{}',
    profiler_trace_path TEXT,
    action_taken TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id)
);

CREATE TABLE IF NOT EXISTS checkpoints (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    parent_id TEXT,
    step INTEGER NOT NULL,
    tokens_seen INTEGER NOT NULL,
    phase TEXT NOT NULL,
    path TEXT NOT NULL,
    val_bpb_json TEXT NOT NULL DEFAULT '{}',
    disk_bytes INTEGER NOT NULL DEFAULT 0,
    is_milestone INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id)
);

CREATE INDEX IF NOT EXISTS idx_artifacts_project_kind
    ON artifacts(project_id, kind, created_at);

CREATE INDEX IF NOT EXISTS idx_runs_project_started
    ON runs(project_id, started_at);

CREATE INDEX IF NOT EXISTS idx_metrics_scalar_run_key_step
    ON metrics_scalar(run_id, key, step, tokens_seen, wall_time_s, value);

CREATE INDEX IF NOT EXISTS idx_metrics_layer_run_key_step_layer
    ON metrics_layer(run_id, key, step, layer_idx, value);

CREATE INDEX IF NOT EXISTS idx_metrics_matrix_run_key_step
    ON metrics_matrix(run_id, key, step);

CREATE INDEX IF NOT EXISTS idx_eval_samples_run_step
    ON eval_samples(run_id, step, prompt_id);

CREATE INDEX IF NOT EXISTS idx_eval_benchmarks_run_step
    ON eval_benchmarks(run_id, benchmark_name, step);

CREATE INDEX IF NOT EXISTS idx_incidents_run_step
    ON incidents(run_id, step);

CREATE INDEX IF NOT EXISTS idx_checkpoints_run_step
    ON checkpoints(run_id, step);
"""


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _sanitize_json_value(value: Any) -> Any:
    """Recursively replace non-finite floats with None so emitted JSON is strictly RFC 8259 valid."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    return value


def _dumps_json(payload: Any) -> str:
    return json.dumps(
        _sanitize_json_value(payload),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


def _finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


@dataclass(frozen=True, slots=True)
class ScalarPoint:
    """Single observed scalar telemetry point."""

    step: int
    tokens_seen: int
    wall_time_s: float
    value: float
    is_incident: bool = False

    def x_value(self, x_axis: XAxisField = "step") -> float:
        if x_axis == "step":
            return float(self.step)
        if x_axis == "tokens_seen":
            return float(self.tokens_seen)
        return float(self.wall_time_s)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "wall_time_s": self.wall_time_s,
            "value": self.value,
            "is_incident": self.is_incident,
        }


def init_schema(conn: sqlite3.Connection) -> None:
    """Idempotently create all FIT SQLite tables and covering indexes."""
    conn.executescript(SCHEMA_SQL)
    conn.commit()


def connect(path: Path | str) -> sqlite3.Connection:
    """Open `fit.db`, configure required WAL PRAGMAs, initialize schema, and return the connection."""
    db_path = Path(path) if not isinstance(path, Path) else path
    if str(db_path) != ":memory:":
        db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA busy_timeout=10000;")
    init_schema(conn)
    return conn


class MetricsJsonlWriter:
    """Streaming append-only UTF-8 JSONL writer for run telemetry (`metrics.jsonl`)."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8", buffering=1)

    def append(self, record: dict[str, Any]) -> None:
        line = _dumps_json(record)
        self._fh.write(line + "\n")
        self._fh.flush()

    def append_many(self, records: Iterable[dict[str, Any]]) -> None:
        self._fh.writelines(_dumps_json(rec) + "\n" for rec in records)
        self._fh.flush()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def iter_metrics_jsonl(
    path: Path | str,
    *,
    ignore_partial_last_line: bool = True,
) -> Iterator[dict[str, Any]]:
    """Stream JSON objects line-by-line from `metrics.jsonl` in O(1) memory."""
    file_path = Path(path)
    if not file_path.exists():
        return
    with file_path.open("r", encoding="utf-8") as handle:
        pending_line: str | None = None
        for raw_line in handle:
            stripped = raw_line.strip()
            if not stripped:
                continue
            if pending_line is not None:
                yield json.loads(pending_line)
            pending_line = stripped
        if pending_line is not None:
            try:
                yield json.loads(pending_line)
            except json.JSONDecodeError:
                if not ignore_partial_last_line:
                    raise


def _scalar_where_clause(
    run_id: str,
    key: str,
    step_min: int | None,
    step_max: int | None,
) -> tuple[str, list[Any]]:
    clauses = ["run_id = ?", "key = ?"]
    params: list[Any] = [run_id, key]
    if step_min is not None:
        clauses.append("step >= ?")
        params.append(step_min)
    if step_max is not None:
        clauses.append("step <= ?")
        params.append(step_max)
    return " AND ".join(clauses), params


def _fetch_incident_scores(
    conn: sqlite3.Connection,
    run_id: str,
    key: str,
    step_min: int | None,
    step_max: int | None,
    limit: int,
) -> dict[int, float]:
    clauses = ["run_id = ?"]
    params: list[Any] = [run_id]
    if step_min is not None:
        clauses.append("step >= ?")
        params.append(step_min)
    if step_max is not None:
        clauses.append("step <= ?")
        params.append(step_max)
    sql = (
        "SELECT step, MAX(ABS(COALESCE(z_score, 0.0))) AS score "
        f"FROM incidents WHERE {' AND '.join(clauses)} "
        "AND EXISTS (SELECT 1 FROM metrics_scalar AS m WHERE m.run_id=incidents.run_id "
        "AND m.key=? AND m.step=incidents.step) "
        "GROUP BY step ORDER BY score DESC, step LIMIT ?"
    )
    return {int(row[0]): float(row[1]) for row in conn.execute(sql, [*params, key, limit])}


def _stream_scalar_rows(
    conn: sqlite3.Connection,
    where_sql: str,
    params: Sequence[Any],
    chunk_size: int,
) -> Iterator[tuple[int, int, float, float]]:
    """Yield `(step, tokens_seen, wall_time_s, value)` via covering index scan in bounded chunks."""
    sql = (
        "SELECT step, tokens_seen, wall_time_s, value "
        f"FROM metrics_scalar WHERE {where_sql} ORDER BY step ASC"
    )
    cursor = conn.execute(sql, params)
    try:
        while True:
            batch = cursor.fetchmany(chunk_size)
            if not batch:
                break
            for row in batch:
                yield int(row[0]), int(row[1]), float(row[2]), float(row[3])
    finally:
        cursor.close()


def _x_from_tuple(step: int, tokens_seen: int, wall_time_s: float, x_axis: XAxisField) -> float:
    if x_axis == "step":
        return float(step)
    if x_axis == "tokens_seen":
        return float(tokens_seen)
    return float(wall_time_s)


def _select_incident_cap(
    incident_points: dict[int, ScalarPoint],
    incident_scores: dict[int, float],
    cap: int,
) -> list[ScalarPoint]:
    if cap <= 0 or not incident_points:
        return []
    if len(incident_points) <= cap:
        return list(incident_points.values())
    ranked = sorted(
        incident_points.values(),
        key=lambda pt: (incident_scores.get(pt.step, 0.0), abs(pt.value)),
        reverse=True,
    )
    return ranked[:cap]


def _read_snapshot(query):
    """Pin the count and both bucket passes to one WAL snapshot during live writes."""

    @wraps(query)
    def read(conn: sqlite3.Connection, *args, **kwargs):
        conn.execute("SAVEPOINT fit_metrics_read")
        try:
            return query(conn, *args, **kwargs)
        finally:
            conn.execute("RELEASE fit_metrics_read")

    return read


@_read_snapshot
def query_scalar_metrics(
    conn: sqlite3.Connection,
    run_id: str,
    key: str,
    *,
    max_points: int = 1500,
    step_min: int | None = None,
    step_max: int | None = None,
    x_axis: XAxisField = "step",
    include_incidents: bool = True,
    detect_spikes: bool = True,
    spike_z_threshold: float = 6.0,
    chunk_size: int = _DEFAULT_FETCH_CHUNK,
) -> list[ScalarPoint]:
    """Query scalar metrics with 2-pass indexed streaming LTTB in O(max_points) memory.

    Preserves:
    - First and last points
    - Exact global minimum and global maximum
    - All matching incident steps from `incidents` (prioritized by |z_score| if exceeding budget)
    - Sharp statistical anomaly spikes (optional streaming EMA/variance detector)
    - Exact textbook LTTB triangle-area representative points for remaining budget
    """
    if max_points < 1:
        raise ValueError(f"max_points must be >= 1, got {max_points}")
    if x_axis not in _VALID_X_AXES:
        raise ValueError(f"x_axis must be one of {sorted(_VALID_X_AXES)}, got {x_axis!r}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    where_sql, params = _scalar_where_clause(run_id, key, step_min, step_max)

    count_row = conn.execute(
        f"SELECT COUNT(*) FROM metrics_scalar WHERE {where_sql}",
        params,
    ).fetchone()
    total_count = int(count_row[0]) if count_row is not None else 0
    if total_count == 0:
        return []

    incident_scores = (
        _fetch_incident_scores(conn, run_id, key, step_min, step_max, max_points)
        if include_incidents
        else {}
    )

    # Passthrough when full series already fits inside max_points.
    if total_count <= max_points:
        return [
            ScalarPoint(
                step=step,
                tokens_seen=tokens_seen,
                wall_time_s=wall_time_s,
                value=value,
                is_incident=(step in incident_scores),
            )
            for step, tokens_seen, wall_time_s, value in _stream_scalar_rows(
                conn, where_sql, params, chunk_size
            )
        ]

    # Tiny budget edge cases (max_points == 1 or 2): single streaming pass, no buckets needed.
    if max_points <= 2:
        first_pt: ScalarPoint | None = None
        last_pt: ScalarPoint | None = None
        for step, tokens_seen, wall_time_s, value in _stream_scalar_rows(
            conn, where_sql, params, chunk_size
        ):
            pt = ScalarPoint(
                step=step,
                tokens_seen=tokens_seen,
                wall_time_s=wall_time_s,
                value=value,
                is_incident=(step in incident_scores),
            )
            if first_pt is None:
                first_pt = pt
            last_pt = pt
        assert first_pt is not None and last_pt is not None
        return [last_pt] if max_points == 1 else [first_pt, last_pt]

    # ------------------------------------------------------------------
    # Pass 1: Streaming covering-index scan in O(max_points) memory.
    # Computes exact interior bucket centroids, global min/max, incident
    # points, and optional top-K streaming statistical anomaly spikes.
    # ------------------------------------------------------------------
    num_buckets = max_points - 2
    interior_count = total_count - 2  # Guaranteed > num_buckets since total_count > max_points

    bucket_sum_x = [0.0] * num_buckets
    bucket_sum_y = [0.0] * num_buckets
    bucket_cnt = [0] * num_buckets

    first_point: ScalarPoint | None = None
    last_point: ScalarPoint | None = None
    min_point: ScalarPoint | None = None
    max_point: ScalarPoint | None = None

    incident_points: dict[int, ScalarPoint] = {}

    # Bounded min-heap for unrecorded statistical spikes: (z_score, step, ScalarPoint)
    max_stat_spikes = min(32, max(0, (max_points - 4) // 8)) if detect_spikes else 0
    spike_heap: list[tuple[float, int, ScalarPoint]] = []
    ema_alpha = 0.05
    ema_mean = 0.0
    ema_var = 0.0
    prev_val = 0.0
    ema_initialized = False
    ema_warmup = 20

    for idx, (step, tokens_seen, wall_time_s, value) in enumerate(
        _stream_scalar_rows(conn, where_sql, params, chunk_size)
    ):
        is_inc = step in incident_scores
        x = _x_from_tuple(step, tokens_seen, wall_time_s, x_axis)

        if idx == 0:
            first_point = ScalarPoint(step, tokens_seen, wall_time_s, value, is_incident=is_inc)
        if idx == total_count - 1:
            last_point = ScalarPoint(step, tokens_seen, wall_time_s, value, is_incident=is_inc)

        if math.isfinite(value):
            if min_point is None or value < min_point.value:
                min_point = ScalarPoint(step, tokens_seen, wall_time_s, value, is_incident=is_inc)
            if max_point is None or value > max_point.value:
                max_point = ScalarPoint(step, tokens_seen, wall_time_s, value, is_incident=is_inc)

        if is_inc:
            incident_points[step] = ScalarPoint(
                step, tokens_seen, wall_time_s, value, is_incident=True
            )

        # Streaming spike detector (O(1) per row, O(max_stat_spikes) memory).
        if max_stat_spikes > 0 and math.isfinite(value):
            if not ema_initialized:
                ema_mean = value
                ema_var = 0.0
                prev_val = value
                ema_initialized = True
            else:
                diff = value - ema_mean
                std = math.sqrt(max(ema_var, 1e-18))
                is_spike = False
                z_est = 0.0
                if idx >= ema_warmup:
                    z_est = abs(diff) / std
                    jump = abs(value - prev_val) / std
                    if z_est >= spike_z_threshold and jump >= 0.5 * spike_z_threshold:
                        is_spike = True
                        spike_pt = ScalarPoint(
                            step, tokens_seen, wall_time_s, value, is_incident=is_inc
                        )
                        spike_item = (z_est, step, spike_pt)
                        if len(spike_heap) < max_stat_spikes:
                            heapq.heappush(spike_heap, spike_item)
                        elif z_est > spike_heap[0][0]:
                            heapq.heapreplace(spike_heap, spike_item)
                # Do not pollute EMA statistics with extreme spike values.
                if not is_spike:
                    ema_mean = ema_mean + ema_alpha * diff
                    ema_var = (1.0 - ema_alpha) * (ema_var + ema_alpha * diff * diff)
                prev_val = value

        # Accumulate interior bucket centroids (exact integer partitioning).
        if 0 < idx < total_count - 1:
            b = ((idx - 1) * num_buckets) // interior_count
            bucket_sum_x[b] += x
            bucket_sum_y[b] += value if math.isfinite(value) else 0.0
            bucket_cnt[b] += 1

    assert first_point is not None and last_point is not None

    avg_x = [bucket_sum_x[b] / bucket_cnt[b] for b in range(num_buckets)]
    avg_y = [bucket_sum_y[b] / bucket_cnt[b] for b in range(num_buckets)]

    # ------------------------------------------------------------------
    # Pass 2: Streaming LTTB triangle-area selection in O(max_points) memory.
    # ------------------------------------------------------------------
    lttb_selected: list[tuple[ScalarPoint, float]] = []
    prev_x = first_point.x_value(x_axis)
    prev_y = first_point.value if math.isfinite(first_point.value) else 0.0

    cur_bucket = 0
    if num_buckets > 1:
        next_x, next_y = avg_x[1], avg_y[1]
    else:
        next_x = last_point.x_value(x_axis)
        next_y = last_point.value if math.isfinite(last_point.value) else 0.0

    best_point: ScalarPoint | None = None
    best_area = -1.0

    for idx, (step, tokens_seen, wall_time_s, value) in enumerate(
        _stream_scalar_rows(conn, where_sql, params, chunk_size)
    ):
        if idx == 0 or idx == total_count - 1:
            continue

        b = ((idx - 1) * num_buckets) // interior_count
        while b > cur_bucket:
            assert best_point is not None
            lttb_selected.append((best_point, best_area))
            prev_x = best_point.x_value(x_axis)
            prev_y = best_point.value if math.isfinite(best_point.value) else 0.0
            cur_bucket += 1
            if cur_bucket + 1 < num_buckets:
                next_x, next_y = avg_x[cur_bucket + 1], avg_y[cur_bucket + 1]
            else:
                next_x = last_point.x_value(x_axis)
                next_y = last_point.value if math.isfinite(last_point.value) else 0.0
            best_point = None
            best_area = -1.0

        x = _x_from_tuple(step, tokens_seen, wall_time_s, x_axis)
        y = value if math.isfinite(value) else 0.0
        area = abs((prev_x - next_x) * (y - prev_y) - (prev_x - x) * (next_y - prev_y))
        if best_point is None or area > best_area:
            best_area = area
            best_point = ScalarPoint(
                step=step,
                tokens_seen=tokens_seen,
                wall_time_s=wall_time_s,
                value=value,
                is_incident=(step in incident_scores),
            )

    if best_point is not None:
        lttb_selected.append((best_point, best_area))

    # ------------------------------------------------------------------
    # Assemble final result respecting max_points with strict priority:
    # 1. first_point, last_point
    # 2. global_max, global_min
    # 3. incident_points
    # 4. detected statistical spikes
    # 5. LTTB points ranked by triangle area (largest visual importance)
    # ------------------------------------------------------------------
    pinned: dict[int, ScalarPoint] = {
        first_point.step: first_point,
        last_point.step: last_point,
    }

    def _try_pin(pt: ScalarPoint | None) -> None:
        if pt is None:
            return
        if pt.step not in pinned and len(pinned) < max_points:
            pinned[pt.step] = pt

    _try_pin(max_point)
    _try_pin(min_point)

    remaining_for_incidents = max_points - len(pinned)
    for step in pinned:
        incident_points.pop(step, None)
    for inc_pt in _select_incident_cap(incident_points, incident_scores, remaining_for_incidents):
        _try_pin(inc_pt)

    for _, _, spike_pt in sorted(spike_heap, key=lambda item: item[0], reverse=True):
        _try_pin(spike_pt)

    remaining_slots = max_points - len(pinned)
    non_pinned_lttb = [(pt, area) for pt, area in lttb_selected if pt.step not in pinned]
    if remaining_slots > 0 and non_pinned_lttb:
        if len(non_pinned_lttb) > remaining_slots:
            non_pinned_lttb.sort(key=lambda item: item[1], reverse=True)
            chosen_lttb = [pt for pt, _ in non_pinned_lttb[:remaining_slots]]
        else:
            chosen_lttb = [pt for pt, _ in non_pinned_lttb]
        for pt in chosen_lttb:
            pinned[pt.step] = pt

    return [pinned[step] for step in sorted(pinned)]


class TelemetryStorage:
    """High-level SQLite WAL + metrics.jsonl telemetry repository."""

    def __init__(
        self,
        db_path: Path | str,
        metrics_jsonl_path: Path | str | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.conn = connect(self.db_path)
        self._jsonl: MetricsJsonlWriter | None = (
            MetricsJsonlWriter(metrics_jsonl_path) if metrics_jsonl_path is not None else None
        )

    def close(self) -> None:
        if self._jsonl is not None:
            self._jsonl.close()
        self.conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Projects, Artifacts, Runs
    # ------------------------------------------------------------------
    def upsert_project(
        self,
        *,
        project_id: str,
        name: str,
        root_path: str,
        metadata: dict[str, Any] | None = None,
        created_at: str | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO projects (id, name, root_path, created_at, metadata_json)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                root_path = excluded.root_path,
                metadata_json = excluded.metadata_json
            """,
            (
                project_id,
                name,
                root_path,
                created_at or _utc_now_iso(),
                _dumps_json(metadata or {}),
            ),
        )
        self.conn.commit()

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return dict(row) if row is not None else None

    def record_artifact(
        self,
        *,
        artifact_id: str,
        project_id: str,
        kind: str,
        name: str,
        path: str,
        sha256: str,
        parent_ids: Sequence[str] | None = None,
        stats: dict[str, Any] | None = None,
        created_at: str | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO artifacts
                (id, project_id, kind, name, path, sha256, parent_ids_json, stats_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                artifact_id,
                project_id,
                kind,
                name,
                path,
                sha256,
                _dumps_json(list(parent_ids or [])),
                _dumps_json(stats or {}),
                created_at or _utc_now_iso(),
            ),
        )
        self.conn.commit()

    def list_artifacts(self, project_id: str, kind: str | None = None) -> list[dict[str, Any]]:
        if kind is None:
            rows = self.conn.execute(
                "SELECT * FROM artifacts WHERE project_id = ? ORDER BY created_at ASC",
                (project_id,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM artifacts WHERE project_id = ? AND kind = ? ORDER BY created_at ASC",
                (project_id, kind),
            ).fetchall()
        return [dict(row) for row in rows]

    def create_run(
        self,
        *,
        run_id: str,
        project_id: str,
        name: str,
        mode: str,
        model_preset: str,
        language_preset: str,
        status: str,
        device: str,
        config_yaml: str,
        parent_checkpoint_id: str | None = None,
        pid: int | None = None,
        env: dict[str, Any] | None = None,
        git_diff: str = "",
        started_at: str | None = None,
        updated_at: str | None = None,
        finished_at: str | None = None,
    ) -> None:
        now = _utc_now_iso()
        self.conn.execute(
            """
            INSERT OR REPLACE INTO runs (
                id, project_id, name, mode, model_preset, language_preset, status,
                parent_checkpoint_id, device, pid, config_yaml, env_json, git_diff,
                started_at, updated_at, finished_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                project_id,
                name,
                mode,
                model_preset,
                language_preset,
                status,
                parent_checkpoint_id,
                device,
                pid,
                config_yaml,
                _dumps_json(env or {}),
                git_diff,
                started_at or now,
                updated_at or now,
                finished_at,
            ),
        )
        self.conn.commit()

    def update_run_status(
        self,
        run_id: str,
        status: str,
        *,
        pid: int | None = None,
        finished_at: str | None = None,
    ) -> None:
        self.conn.execute(
            """
            UPDATE runs
            SET status = ?, pid = COALESCE(?, pid), updated_at = ?, finished_at = COALESCE(?, finished_at)
            WHERE id = ?
            """,
            (status, pid, _utc_now_iso(), finished_at, run_id),
        )
        self.conn.commit()

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return dict(row) if row is not None else None

    # ------------------------------------------------------------------
    # Tier 0-2 Metrics (Scalar, Layer, Matrix)
    # ------------------------------------------------------------------
    def log_scalar(
        self,
        *,
        run_id: str,
        step: int,
        tokens_seen: int,
        wall_time_s: float,
        key: str,
        value: float,
    ) -> None:
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(
                f"metrics_scalar[{key!r}] at step {step} must be finite, got {value!r}"
            )
        self.conn.execute(
            """
            INSERT OR REPLACE INTO metrics_scalar
                (run_id, step, tokens_seen, wall_time_s, key, value)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (run_id, step, tokens_seen, float(wall_time_s), key, fval),
        )
        self.conn.commit()
        if self._jsonl is not None:
            self._jsonl.append(
                {
                    "kind": "scalar",
                    "run_id": run_id,
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "wall_time_s": float(wall_time_s),
                    "metrics": {key: fval},
                }
            )

    def log_scalars_batch(
        self,
        *,
        run_id: str,
        step: int,
        tokens_seen: int,
        wall_time_s: float,
        metrics: dict[str, float],
    ) -> None:
        if not metrics:
            return
        rows: list[tuple[str, int, int, float, str, float]] = []
        clean_metrics: dict[str, float] = {}
        wall = float(wall_time_s)
        for key, value in metrics.items():
            fval = float(value)
            if not math.isfinite(fval):
                raise ValueError(
                    f"metrics_scalar[{key!r}] at step {step} must be finite, got {value!r}"
                )
            rows.append((run_id, step, tokens_seen, wall, key, fval))
            clean_metrics[key] = fval
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO metrics_scalar
                (run_id, step, tokens_seen, wall_time_s, key, value)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.conn.commit()
        if self._jsonl is not None:
            self._jsonl.append(
                {
                    "kind": "scalar",
                    "run_id": run_id,
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "wall_time_s": wall,
                    "metrics": clean_metrics,
                }
            )

    def log_scalar_series(
        self,
        rows: Iterable[tuple[str, int, int, float, str, float]],
        *,
        write_jsonl: bool = True,
    ) -> int:
        """Bulk-insert scalar rows `(run_id, step, tokens_seen, wall_time_s, key, value)`."""
        batch: list[tuple[str, int, int, float, str, float]] = []
        jsonl_records: list[dict[str, Any]] = []
        total = 0
        for run_id, step, tokens_seen, wall_time_s, key, value in rows:
            fval = float(value)
            if not math.isfinite(fval):
                raise ValueError(
                    f"metrics_scalar[{key!r}] at step {step} must be finite, got {value!r}"
                )
            wall = float(wall_time_s)
            batch.append((run_id, int(step), int(tokens_seen), wall, key, fval))
            if write_jsonl and self._jsonl is not None:
                jsonl_records.append(
                    {
                        "kind": "scalar",
                        "run_id": run_id,
                        "step": int(step),
                        "tokens_seen": int(tokens_seen),
                        "wall_time_s": wall,
                        "metrics": {key: fval},
                    }
                )
            if len(batch) >= _DEFAULT_FETCH_CHUNK:
                self.conn.executemany(
                    """
                    INSERT OR REPLACE INTO metrics_scalar
                        (run_id, step, tokens_seen, wall_time_s, key, value)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    batch,
                )
                if jsonl_records and self._jsonl is not None:
                    self._jsonl.append_many(jsonl_records)
                total += len(batch)
                batch.clear()
                jsonl_records.clear()
        if batch:
            self.conn.executemany(
                """
                INSERT OR REPLACE INTO metrics_scalar
                    (run_id, step, tokens_seen, wall_time_s, key, value)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                batch,
            )
            if jsonl_records and self._jsonl is not None:
                self._jsonl.append_many(jsonl_records)
            total += len(batch)
        self.conn.commit()
        return total

    def query_scalar_metrics(
        self,
        run_id: str,
        key: str,
        *,
        max_points: int = 1500,
        step_min: int | None = None,
        step_max: int | None = None,
        x_axis: XAxisField = "step",
        include_incidents: bool = True,
        detect_spikes: bool = True,
        spike_z_threshold: float = 6.0,
        chunk_size: int = _DEFAULT_FETCH_CHUNK,
    ) -> list[ScalarPoint]:
        return query_scalar_metrics(
            self.conn,
            run_id,
            key,
            max_points=max_points,
            step_min=step_min,
            step_max=step_max,
            x_axis=x_axis,
            include_incidents=include_incidents,
            detect_spikes=detect_spikes,
            spike_z_threshold=spike_z_threshold,
            chunk_size=chunk_size,
        )

    def list_scalar_keys(self, run_id: str) -> list[str]:
        rows = self.conn.execute(
            "SELECT DISTINCT key FROM metrics_scalar WHERE run_id = ? ORDER BY key ASC",
            (run_id,),
        ).fetchall()
        return [str(row[0]) for row in rows]

    def log_layer_metrics(
        self,
        *,
        run_id: str,
        step: int,
        key: str,
        layer_values: Sequence[float] | dict[int, float],
    ) -> None:
        items = layer_values.items() if isinstance(layer_values, dict) else enumerate(layer_values)
        rows: list[tuple[str, int, int, str, float]] = []
        serialized: dict[str, float] = {}
        for layer_idx, value in items:
            fval = float(value)
            if not math.isfinite(fval):
                raise ValueError(
                    f"metrics_layer[{key!r}] layer {layer_idx} at step {step} must be finite"
                )
            rows.append((run_id, step, int(layer_idx), key, fval))
            serialized[str(layer_idx)] = fval
        if not rows:
            return
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO metrics_layer (run_id, step, layer_idx, key, value)
            VALUES (?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.conn.commit()
        if self._jsonl is not None:
            self._jsonl.append(
                {
                    "kind": "layer",
                    "run_id": run_id,
                    "step": step,
                    "key": key,
                    "layers": serialized,
                }
            )

    def query_layer_metrics(
        self,
        run_id: str,
        key: str,
        *,
        step_min: int | None = None,
        step_max: int | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["run_id = ?", "key = ?"]
        params: list[Any] = [run_id, key]
        if step_min is not None:
            clauses.append("step >= ?")
            params.append(step_min)
        if step_max is not None:
            clauses.append("step <= ?")
            params.append(step_max)
        rows = self.conn.execute(
            f"SELECT step, layer_idx, value FROM metrics_layer "
            f"WHERE {' AND '.join(clauses)} ORDER BY step ASC, layer_idx ASC",
            params,
        ).fetchall()
        return [{"step": int(r[0]), "layer_idx": int(r[1]), "value": float(r[2])} for r in rows]

    def log_matrix_metric(
        self,
        *,
        run_id: str,
        step: int,
        key: str,
        matrix: np.ndarray,
    ) -> None:
        arr = np.ascontiguousarray(matrix, dtype=np.float32)
        if arr.ndim == 1:
            rows, cols = 1, int(arr.shape[0])
        elif arr.ndim == 2:
            rows, cols = int(arr.shape[0]), int(arr.shape[1])
        else:
            raise ValueError(f"metrics_matrix expects 1D or 2D array, got shape {arr.shape}")
        self.conn.execute(
            """
            INSERT OR REPLACE INTO metrics_matrix (run_id, step, key, rows, cols, blob_f32)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (run_id, step, key, rows, cols, sqlite3.Binary(arr.tobytes())),
        )
        self.conn.commit()

    def get_matrix_metric(self, run_id: str, key: str, step: int) -> np.ndarray | None:
        row = self.conn.execute(
            """
            SELECT rows, cols, blob_f32
            FROM metrics_matrix
            WHERE run_id = ? AND key = ? AND step = ?
            """,
            (run_id, key, step),
        ).fetchone()
        if row is None:
            return None
        arr = np.frombuffer(row["blob_f32"], dtype=np.float32).copy()
        return arr.reshape(int(row["rows"]), int(row["cols"]))

    # ------------------------------------------------------------------
    # Evaluations, Incidents, Checkpoints
    # ------------------------------------------------------------------
    def log_eval_sample(
        self,
        *,
        run_id: str,
        step: int,
        prompt_id: str,
        lang: str,
        prompt_text: str,
        greedy_output: str,
        sampled_output: str,
        token_logprobs: dict[str, Any] | list[Any] | None = None,
        created_at: str | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO eval_samples (
                run_id, step, prompt_id, lang, prompt_text,
                greedy_output, sampled_output, token_logprobs_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                step,
                prompt_id,
                lang,
                prompt_text,
                greedy_output,
                sampled_output,
                _dumps_json(token_logprobs if token_logprobs is not None else {}),
                created_at or _utc_now_iso(),
            ),
        )
        self.conn.commit()

    def log_eval_benchmark(
        self,
        *,
        run_id: str,
        step: int,
        benchmark_name: str,
        lang: str,
        metric_name: str,
        value: float,
        details: dict[str, Any] | None = None,
    ) -> None:
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"eval_benchmarks value must be finite, got {value!r}")
        self.conn.execute(
            """
            INSERT OR REPLACE INTO eval_benchmarks
                (run_id, step, benchmark_name, lang, metric_name, value, details_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                step,
                benchmark_name,
                lang,
                metric_name,
                fval,
                _dumps_json(details or {}),
            ),
        )
        self.conn.commit()

    def record_incident(
        self,
        *,
        incident_id: str,
        run_id: str,
        step: int,
        tokens_seen: int,
        kind: str,
        severity: str,
        loss_value: float | None = None,
        ema_loss: float | None = None,
        z_score: float | None = None,
        batch_manifest: dict[str, Any] | None = None,
        decoded_docs: list[dict[str, Any]] | None = None,
        layer_anomalies: dict[str, Any] | None = None,
        profiler_trace_path: str | None = None,
        action_taken: str = "",
        created_at: str | None = None,
    ) -> None:
        ts = created_at or _utc_now_iso()
        clean_loss = _finite_or_none(loss_value)
        clean_ema = _finite_or_none(ema_loss)
        clean_z = _finite_or_none(z_score)
        self.conn.execute(
            """
            INSERT OR REPLACE INTO incidents (
                id, run_id, step, tokens_seen, kind, severity, loss_value, ema_loss, z_score,
                batch_manifest_json, decoded_docs_json, layer_anomalies_json,
                profiler_trace_path, action_taken, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                incident_id,
                run_id,
                step,
                tokens_seen,
                kind,
                severity,
                clean_loss,
                clean_ema,
                clean_z,
                _dumps_json(batch_manifest or {}),
                _dumps_json(decoded_docs or []),
                _dumps_json(layer_anomalies or {}),
                profiler_trace_path,
                action_taken,
                ts,
            ),
        )
        self.conn.commit()
        if self._jsonl is not None:
            self._jsonl.append(
                {
                    "kind": "incident",
                    "id": incident_id,
                    "run_id": run_id,
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "incident_kind": kind,
                    "severity": severity,
                    "loss_value": clean_loss,
                    "ema_loss": clean_ema,
                    "z_score": clean_z,
                    "action_taken": action_taken,
                    "created_at": ts,
                }
            )

    def list_incidents(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM incidents WHERE run_id = ? ORDER BY step ASC",
            (run_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def record_checkpoint(
        self,
        *,
        checkpoint_id: str,
        run_id: str,
        step: int,
        tokens_seen: int,
        phase: str,
        path: str,
        parent_id: str | None = None,
        val_bpb: dict[str, float] | None = None,
        disk_bytes: int = 0,
        is_milestone: bool = False,
        created_at: str | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO checkpoints (
                id, run_id, parent_id, step, tokens_seen, phase, path,
                val_bpb_json, disk_bytes, is_milestone, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                checkpoint_id,
                run_id,
                parent_id,
                step,
                tokens_seen,
                phase,
                path,
                _dumps_json(val_bpb or {}),
                int(disk_bytes),
                1 if is_milestone else 0,
                created_at or _utc_now_iso(),
            ),
        )
        self.conn.commit()

    def list_checkpoints(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM checkpoints WHERE run_id = ? ORDER BY step ASC",
            (run_id,),
        ).fetchall()
        return [dict(row) for row in rows]
