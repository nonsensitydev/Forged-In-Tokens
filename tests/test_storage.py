"""Comprehensive tests for SQLite WAL telemetry storage, metrics.jsonl, and streaming LTTB."""

from __future__ import annotations

import json
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from fit.telemetry import storage
from fit.telemetry.storage import (
    MetricsJsonlWriter,
    ScalarPoint,
    TelemetryStorage,
    connect,
    iter_metrics_jsonl,
    query_scalar_metrics,
)

EXPECTED_SCHEMA_COLUMNS: dict[str, list[str]] = {
    "projects": ["id", "name", "root_path", "created_at", "metadata_json"],
    "artifacts": [
        "id",
        "project_id",
        "kind",
        "name",
        "path",
        "sha256",
        "parent_ids_json",
        "stats_json",
        "created_at",
    ],
    "runs": [
        "id",
        "project_id",
        "name",
        "mode",
        "model_preset",
        "language_preset",
        "status",
        "parent_checkpoint_id",
        "device",
        "pid",
        "config_yaml",
        "env_json",
        "git_diff",
        "started_at",
        "updated_at",
        "finished_at",
    ],
    "metrics_scalar": ["run_id", "step", "tokens_seen", "wall_time_s", "key", "value"],
    "metrics_layer": ["run_id", "step", "layer_idx", "key", "value"],
    "metrics_matrix": ["run_id", "step", "key", "rows", "cols", "blob_f32"],
    "eval_samples": [
        "run_id",
        "step",
        "prompt_id",
        "lang",
        "prompt_text",
        "greedy_output",
        "sampled_output",
        "token_logprobs_json",
        "created_at",
    ],
    "eval_benchmarks": [
        "run_id",
        "step",
        "benchmark_name",
        "lang",
        "metric_name",
        "value",
        "details_json",
    ],
    "incidents": [
        "id",
        "run_id",
        "step",
        "tokens_seen",
        "kind",
        "severity",
        "loss_value",
        "ema_loss",
        "z_score",
        "batch_manifest_json",
        "decoded_docs_json",
        "layer_anomalies_json",
        "profiler_trace_path",
        "action_taken",
        "created_at",
    ],
    "checkpoints": [
        "id",
        "run_id",
        "parent_id",
        "step",
        "tokens_seen",
        "phase",
        "path",
        "val_bpb_json",
        "disk_bytes",
        "is_milestone",
        "created_at",
    ],
}


def test_connect_pragmas_exact_tables_and_indexes(tmp_path: Path) -> None:
    db_path = tmp_path / "proj" / "fit.db"
    conn = connect(db_path)
    try:
        assert db_path.exists()
        assert storage.connect is connect

        # Verify required PRAGMAs
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        synchronous = conn.execute("PRAGMA synchronous;").fetchone()[0]
        busy_timeout = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        assert str(journal_mode).lower() == "wal"
        assert int(synchronous) == 1  # NORMAL
        assert int(busy_timeout) == 10000

        # Verify exact 10 tables and exact columns
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        assert tables == set(EXPECTED_SCHEMA_COLUMNS.keys())

        for table_name, expected_cols in EXPECTED_SCHEMA_COLUMNS.items():
            actual_cols = [
                row["name"] for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()
            ]
            assert actual_cols == expected_cols, f"Column mismatch in {table_name}"

        # Verify key covering indexes exist
        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            ).fetchall()
        }
        assert "idx_metrics_scalar_run_key_step" in indexes
        assert "idx_metrics_layer_run_key_step_layer" in indexes
        assert "idx_incidents_run_step" in indexes

        # Verify EXPLAIN QUERY PLAN uses covering index with no full SCAN or TEMP B-TREE
        plan_rows = conn.execute(
            """
            EXPLAIN QUERY PLAN
            SELECT step, tokens_seen, wall_time_s, value
            FROM metrics_scalar
            WHERE run_id = ? AND key = ? AND step >= ? AND step <= ?
            ORDER BY step ASC
            """,
            ("r1", "train_loss", 0, 10000),
        ).fetchall()
        plan_text = " | ".join(str(r["detail"]) for r in plan_rows).upper()
        assert "COVERING INDEX IDX_METRICS_SCALAR_RUN_KEY_STEP" in plan_text
        assert "TEMP B-TREE" not in plan_text
        assert "SCAN METRICS_SCALAR" not in plan_text
    finally:
        conn.close()


def test_all_tables_roundtrip_and_metrics_jsonl(tmp_path: Path) -> None:
    db_path = tmp_path / "fit.db"
    jsonl_path = tmp_path / "runs" / "r1" / "metrics.jsonl"

    with TelemetryStorage(db_path, metrics_jsonl_path=jsonl_path) as store:
        store.upsert_project(
            project_id="p1",
            name="fit_th_en_340m",
            root_path=str(tmp_path),
            metadata={"owner": "researcher"},
        )
        assert store.get_project("p1")["name"] == "fit_th_en_340m"

        store.record_artifact(
            artifact_id="art_tok",
            project_id="p1",
            kind="tokenizer",
            name="bilingual_49k",
            path="artifacts/tokenizer.json",
            sha256="a" * 64,
            parent_ids=["art_clean"],
            stats={"vocab_size": 49152},
        )
        assert len(store.list_artifacts("p1", kind="tokenizer")) == 1

        store.create_run(
            run_id="r1",
            project_id="p1",
            name="run_01",
            mode="scratch",
            model_preset="340m_deep_thin",
            language_preset="th_en",
            status="running",
            device="cuda:0",
            pid=12345,
            config_yaml="presets:\n  model: 340m_deep_thin\n",
            env={"torch": "2.7.0"},
        )
        store.update_run_status("r1", "completed", finished_at="2026-12-14T10:00:00+00:00")
        run = store.get_run("r1")
        assert run is not None and run["status"] == "completed" and run["pid"] == 12345

        store.log_scalar(
            run_id="r1",
            step=1,
            tokens_seen=262144,
            wall_time_s=1.25,
            key="train_loss",
            value=10.4,
        )
        store.log_scalars_batch(
            run_id="r1",
            step=2,
            tokens_seen=524288,
            wall_time_s=2.5,
            metrics={"train_loss": 9.8, "val_bpb/th": 1.72, "val_bpb/en": 1.65},
        )
        assert store.list_scalar_keys("r1") == ["train_loss", "val_bpb/en", "val_bpb/th"]

        with pytest.raises(ValueError, match="must be finite"):
            store.log_scalar(
                run_id="r1",
                step=3,
                tokens_seen=786432,
                wall_time_s=3.5,
                key="train_loss",
                value=float("nan"),
            )

        store.log_layer_metrics(
            run_id="r1",
            step=25,
            key="update_weight_ratio",
            layer_values=[1.1e-3, 9.5e-4, 1.3e-3],
        )
        layer_rows = store.query_layer_metrics("r1", "update_weight_ratio")
        assert len(layer_rows) == 3
        assert layer_rows[1]["layer_idx"] == 1

        # 2D matrix and 1D curve round-trip
        attn_mat = np.arange(30 * 15, dtype=np.float32).reshape(30, 15) * 0.25
        store.log_matrix_metric(run_id="r1", step=250, key="attn_max_logit_lxH", matrix=attn_mat)
        loaded_mat = store.get_matrix_metric("r1", "attn_max_logit_lxH", 250)
        assert loaded_mat is not None
        assert loaded_mat.dtype == np.float32
        np.testing.assert_array_equal(loaded_mat, attn_mat)

        pos_curve = np.linspace(4.0, 2.0, 2048, dtype=np.float32)
        store.log_matrix_metric(run_id="r1", step=250, key="pos_loss_curve", matrix=pos_curve)
        loaded_curve = store.get_matrix_metric("r1", "pos_loss_curve", 250)
        assert loaded_curve is not None and loaded_curve.shape == (1, 2048)

        store.log_eval_sample(
            run_id="r1",
            step=500,
            prompt_id="th_wiki",
            lang="th",
            prompt_text="ประเทศไทยตั้งอยู่ใน",
            greedy_output="ภูมิภาคเอเชียตะวันออกเฉียงใต้",
            sampled_output="เอเชียตะวันออกเฉียงใต้",
            token_logprobs={"mean_lp": -1.2},
        )
        store.log_eval_benchmark(
            run_id="r1",
            step=500,
            benchmark_name="thaiexam_mini",
            lang="th",
            metric_name="accuracy",
            value=0.42,
            details={"n_items": 50},
        )
        store.record_incident(
            incident_id="inc_1",
            run_id="r1",
            step=2,
            tokens_seen=524288,
            kind="nan",
            severity="critical",
            loss_value=float("nan"),
            ema_loss=9.5,
            z_score=float("inf"),
            decoded_docs=[{"doc_id": "d42", "text": "ตัวอย่างเอกสาร"}],
            action_taken="rollback_checkpoint",
        )
        incidents = store.list_incidents("r1")
        assert len(incidents) == 1
        assert incidents[0]["loss_value"] is None
        assert incidents[0]["z_score"] is None

        store.record_checkpoint(
            checkpoint_id="ckpt_1",
            run_id="r1",
            step=500,
            tokens_seen=131_072_000,
            phase="stable",
            path="checkpoints/step_500",
            val_bpb={"th": 1.60, "en": 1.52},
            disk_bytes=1_400_000_000,
            is_milestone=True,
        )
        ckpts = store.list_checkpoints("r1")
        assert len(ckpts) == 1 and ckpts[0]["is_milestone"] == 1

    # Verify metrics.jsonl is strictly valid JSON and preserves UTF-8
    records = list(iter_metrics_jsonl(jsonl_path))
    assert len(records) == 4  # 2 scalar batches + 1 layer + 1 incident
    assert records[0]["kind"] == "scalar"
    assert records[2]["kind"] == "layer"
    assert records[3]["kind"] == "incident"
    assert records[3]["loss_value"] is None

    # Simulate partial crash line at EOF -> iter_metrics_jsonl ignores cleanly by default
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write('{"kind":"scalar","truncated":')
    assert len(list(iter_metrics_jsonl(jsonl_path, ignore_partial_last_line=True))) == 4
    with pytest.raises(json.JSONDecodeError):
        list(iter_metrics_jsonl(jsonl_path, ignore_partial_last_line=False))


def test_jsonl_writer_sanitizes_non_finite(tmp_path: Path) -> None:
    path = tmp_path / "metrics.jsonl"
    with MetricsJsonlWriter(path) as writer:
        writer.append({"step": 1, "val": float("nan"), "nested": [float("inf"), 1.5]})
    rows = list(iter_metrics_jsonl(path))
    assert rows == [{"step": 1, "val": None, "nested": [None, 1.5]}]


def _populate_synthetic_series(
    store: TelemetryStorage,
    run_id: str,
    key: str,
    values: np.ndarray,
) -> None:
    rows = (
        (run_id, int(i), int(i * 262144), float(i * 0.5), key, float(v))
        for i, v in enumerate(values)
    )
    store.log_scalar_series(rows, write_jsonl=False)


def test_lttb_passthrough_and_edge_cases(tmp_path: Path) -> None:
    with TelemetryStorage(tmp_path / "fit.db") as store:
        # Empty series
        assert store.query_scalar_metrics("r1", "train_loss") == []

        vals = np.linspace(5.0, 2.0, 20)
        _populate_synthetic_series(store, "r1", "train_loss", vals)
        store.record_incident(
            incident_id="inc_5",
            run_id="r1",
            step=5,
            tokens_seen=5 * 262144,
            kind="spike",
            severity="warn",
            loss_value=float(vals[5]),
            z_score=4.5,
        )

        # Passthrough when N <= max_points
        exact = store.query_scalar_metrics("r1", "train_loss", max_points=20)
        assert len(exact) == 20
        assert [p.step for p in exact] == list(range(20))
        assert exact[5].is_incident is True
        assert exact[4].is_incident is False

        # Tiny max_points edge cases
        p1 = store.query_scalar_metrics("r1", "train_loss", max_points=1)
        assert len(p1) == 1 and p1[0].step == 19

        p2 = store.query_scalar_metrics("r1", "train_loss", max_points=2)
        assert [p.step for p in p2] == [0, 19]

        p3 = store.query_scalar_metrics("r1", "train_loss", max_points=3)
        assert len(p3) == 3 and p3[0].step == 0 and p3[-1].step == 19

        p4 = store.query_scalar_metrics("r1", "train_loss", max_points=4)
        assert len(p4) == 4 and p4[0].step == 0 and p4[-1].step == 19

        with pytest.raises(ValueError, match="max_points"):
            store.query_scalar_metrics("r1", "train_loss", max_points=0)
        with pytest.raises(ValueError, match="x_axis"):
            store.query_scalar_metrics("r1", "train_loss", x_axis="bogus")  # type: ignore[arg-type]


def test_lttb_preserves_same_bucket_min_max_and_all_incident_spikes(tmp_path: Path) -> None:
    """Adversarial test: plant global min, global max, AND multiple incidents in the SAME bucket."""
    n = 25_000
    max_points = 300
    t = np.arange(n, dtype=np.float64)
    # Smooth power-law decay curve with gentle oscillation
    values = 3.5 * np.power(t + 10.0, -0.12) + 0.04 * np.sin(t / 150.0)

    # Plant global max AND global min right next to each other inside the same bucket (~step 10000)
    global_max_step = 10_010
    global_min_step = 10_015
    values[global_max_step] = 42.5
    values[global_min_step] = -3.75

    # Plant 8 recorded incidents across both same bucket (steps 15000..15014) and scattered steps,
    # including moderate-amplitude incidents that pure LTTB alone might skip.
    incident_steps = [1200, 15_000, 15_002, 15_004, 15_006, 15_008, 15_010, 22_345]
    for s in incident_steps:
        values[s] += 0.35

    # Plant 3 unrecorded sharp statistical spikes (NOT in `incidents` table)
    unrecorded_spikes = [4_111, 18_222, 23_333]
    for idx_s, s in enumerate(unrecorded_spikes):
        values[s] += 8.0 + idx_s * 1.5

    with TelemetryStorage(tmp_path / "fit.db") as store:
        _populate_synthetic_series(store, "r_adv", "train_loss", values)
        for idx_inc, s in enumerate(incident_steps):
            store.record_incident(
                incident_id=f"inc_{idx_inc}",
                run_id="r_adv",
                step=s,
                tokens_seen=s * 262144,
                kind="spike",
                severity="warning",
                loss_value=float(values[s]),
                ema_loss=float(values[s] - 0.35),
                z_score=4.2 + idx_inc * 0.1,
            )

        out = store.query_scalar_metrics("r_adv", "train_loss", max_points=max_points)

        assert len(out) == max_points
        steps = [p.step for p in out]
        # Strictly increasing, unique steps
        assert steps == sorted(set(steps))
        # Exact endpoints
        assert steps[0] == 0
        assert steps[-1] == n - 1

        by_step = {p.step: p for p in out}

        # Exact global min & max preserved despite sharing one bucket
        assert global_max_step in by_step
        assert by_step[global_max_step].value == pytest.approx(42.5)
        assert global_min_step in by_step
        assert by_step[global_min_step].value == pytest.approx(-3.75)

        # ALL 8 incident steps preserved and flagged
        for s in incident_steps:
            assert s in by_step, f"Incident step {s} was dropped by downsampler!"
            assert by_step[s].is_incident is True

        # ALL 3 unrecorded sharp spikes preserved
        for s in unrecorded_spikes:
            assert s in by_step, f"Unrecorded spike step {s} was dropped!"

        # Every returned point must be an exact observed DB value (no fabricated interpolation)
        for pt in out:
            assert pt.value == pytest.approx(float(values[pt.step]))
            assert pt.tokens_seen == pt.step * 262144


def test_lttb_visual_fidelity_beats_uniform_striding_and_supports_axes(tmp_path: Path) -> None:
    """Verify LTTB preserves curve shape materially better than naive uniform striding."""
    n = 12_000
    max_points = 400
    x = np.arange(n, dtype=np.float64)
    # Multi-scale signal: decay + localized narrow Gaussian peaks/dips that striding misses
    y = 2.5 * np.exp(-x / 4000.0) + 0.1 * np.sin(x / 80.0)
    peak_centers = [750, 2300, 4800, 7100, 9600, 11200]
    for idx_p, center in enumerate(peak_centers):
        sign = 1.0 if idx_p % 2 == 0 else -1.0
        y += sign * 0.9 * np.exp(-0.5 * ((x - center) / 4.0) ** 2)

    with TelemetryStorage(tmp_path / "fit.db") as store:
        _populate_synthetic_series(store, "r_fid", "train_loss", y)

        lttb_pts = store.query_scalar_metrics(
            "r_fid", "train_loss", max_points=max_points, detect_spikes=False
        )
        assert len(lttb_pts) == max_points

        lttb_x = np.array([p.step for p in lttb_pts], dtype=np.float64)
        lttb_y = np.array([p.value for p in lttb_pts], dtype=np.float64)
        lttb_recon = np.interp(x, lttb_x, lttb_y)
        lttb_rmse = float(np.sqrt(np.mean((lttb_recon - y) ** 2)))
        lttb_max_err = float(np.max(np.abs(lttb_recon - y)))

        uniform_idx = np.linspace(0, n - 1, max_points, dtype=int)
        unif_recon = np.interp(x, x[uniform_idx], y[uniform_idx])
        unif_rmse = float(np.sqrt(np.mean((unif_recon - y) ** 2)))
        unif_max_err = float(np.max(np.abs(unif_recon - y)))

        assert lttb_rmse < unif_rmse * 0.75
        assert lttb_max_err < unif_max_err * 0.65

        # Verify LTTB captures every narrow peak/dip apex (unlike uniform striding)
        for center in peak_centers:
            nearby = [p for p in lttb_pts if abs(p.step - center) <= 3]
            assert nearby, f"LTTB missed narrow feature around step {center}"
            best_err = min(abs(p.value - float(y[center])) for p in nearby)
            assert best_err < 0.05

        # Windowed query + alternate x-axes (tokens_seen & wall_time_s)
        win_tok = store.query_scalar_metrics(
            "r_fid",
            "train_loss",
            max_points=100,
            step_min=2000,
            step_max=5000,
            x_axis="tokens_seen",
        )
        assert len(win_tok) == 100
        assert win_tok[0].step == 2000
        assert win_tok[-1].step == 5000

        win_wall = query_scalar_metrics(
            store.conn,
            "r_fid",
            "train_loss",
            max_points=100,
            step_min=2000,
            step_max=5000,
            x_axis="wall_time_s",
        )
        assert len(win_wall) == 100
        assert win_wall[0].step == 2000
        assert win_wall[-1].step == 5000


def test_streaming_lttb_memory_is_bounded_o_max_points_not_o_history(tmp_path: Path) -> None:
    """Prove query memory does NOT grow O(N) when history scales 6x (10k -> 60k rows)."""
    db_small = tmp_path / "small.db"
    db_large = tmp_path / "large.db"

    n_small = 10_000
    n_large = 60_000

    with TelemetryStorage(db_small) as s_small:
        t = np.arange(n_small, dtype=np.float64)
        _populate_synthetic_series(s_small, "r1", "loss", 3.0 * np.exp(-t / 3000.0))

    with TelemetryStorage(db_large) as s_large:
        t = np.arange(n_large, dtype=np.float64)
        _populate_synthetic_series(s_large, "r1", "loss", 3.0 * np.exp(-t / 18000.0))

    def _measure_peak_bytes(db_path: Path) -> tuple[int, list[ScalarPoint]]:
        conn = connect(db_path)
        try:
            tracemalloc.start()
            tracemalloc.reset_peak()
            pts = query_scalar_metrics(
                conn,
                "r1",
                "loss",
                max_points=500,
                chunk_size=1024,
            )
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return peak, pts
        finally:
            conn.close()

    peak_small, pts_small = _measure_peak_bytes(db_small)
    peak_large, pts_large = _measure_peak_bytes(db_large)

    assert len(pts_small) == 500
    assert len(pts_large) == 500
    # Peak memory must stay well under 2 MB and must NOT scale 6x with history size.
    assert peak_large < 2 * 1024 * 1024
    assert peak_large < peak_small * 1.8
