"""Phase 1 verification: Overview LIVE vs Idle gating, split progress, preset drift, storage sources & Vast funds."""

from __future__ import annotations

from pathlib import Path

import polars as pl
from fastapi.testclient import TestClient

from fit.config.composer import compose, detect_preset_drift, dump_yaml
from fit.orchestration.vast import discover_local_ssh_keys, parse_vast_user_funds
from fit.server.app import create_app
from fit.server.routes.config import simple_llm_overrides
from fit.telemetry.storage import TelemetryStorage


def test_vast_user_funds_credit_only_and_balance_only():
    # Exact live shape from Vast.ai credit-only account
    credit_only = {
        "balance": 0,
        "credit": 6.343024852439999,
        "total_spend": -3.656975147560001,
        "billing_creditonly": 1,
        "ssh_key": "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIExampleTestKey user@host",
    }
    parsed = parse_vast_user_funds(credit_only)
    assert abs(parsed["balance"] - 6.343) < 1e-3
    assert abs(parsed["credit"] - 6.343) < 1e-3
    assert parsed["cash_balance"] == 0.0
    assert abs(parsed["total_spend"] - 3.657) < 1e-3
    assert parsed["has_ssh_key"] is True

    # Legacy balance-only response
    legacy = {"balance": 12.25}
    parsed_legacy = parse_vast_user_funds(legacy)
    assert parsed_legacy["balance"] == 12.25
    assert parsed_legacy["has_ssh_key"] is False

    # SSH discovery runs safely without raising even if ~/.ssh is empty
    assert isinstance(discover_local_ssh_keys(), list)


def test_preset_drift_detection_clean_and_modified():
    clean = compose("340m_deep_thin", "en")
    drift_clean = detect_preset_drift(clean)
    assert drift_clean["modified"] is False
    assert drift_clean["display_label"] == "340m_deep_thin"
    assert drift_clean["diffs"] == []

    modified = clean.model_copy(deep=True)
    modified.model.n_layers = 24
    modified.data.tokenizer.vocab_size = 16384
    drift_mod = detect_preset_drift(modified)
    assert drift_mod["modified"] is True
    assert drift_mod["display_label"] == "340m_deep_thin (modified)"
    fields = {d["field"] for d in drift_mod["diffs"]}
    assert {"n_layers", "vocab_size", "total_params"} <= fields


def test_overview_live_gating_split_progress_and_storage_sources(tmp_path: Path):
    projects_root = tmp_path / "projects"
    app = create_app(projects_root=projects_root)
    with TestClient(app) as client:
        overrides = simple_llm_overrides("en", "cpu")
        proj_res = client.post(
            "/api/projects",
            json={
                "name": "drift_check",
                "model_preset": "340m_deep_thin",
                "language_preset": "en",
                "overrides": overrides,
            },
        )
        assert proj_res.status_code == 200
        proj_dir = Path(proj_res.json()["project_dir"])

        # Add a linked dataset source file
        data_file = tmp_path / "corpus.parquet"
        pl.DataFrame({"text": ["hello world", "fit test"]}).write_parquet(data_file)
        cfg_data = client.get("/api/config").json()
        assert cfg_data["preset_drift"]["modified"] is True
        assert cfg_data["preset_drift"]["display_label"] == "340m_deep_thin (modified)"
        cfg_obj = cfg_data["config"]
        cfg_obj["data"]["sources"] = [
            {"name": "sample_ds", "parquet_glob": str(data_file), "text_column": "text"}
        ]
        assert client.put("/api/config", json={"config": cfg_obj}).status_code == 200

        # Insert a historical FAILED run with tok_per_s metric — Overview MUST NOT show LIVE!
        with TelemetryStorage(proj_dir / "fit.db") as store:
            pid = store.conn.execute("SELECT id FROM projects LIMIT 1").fetchone()[0]
            store.create_run(
                run_id="run_hist_fail",
                project_id=pid,
                name="failed_prev",
                mode="pretrain",
                model_preset="340m_deep_thin",
                language_preset="en",
                status="failed",
                device="cpu",
                config_yaml=dump_yaml(compose("340m_deep_thin", "en", overrides)),
            )
            store.log_scalars_batch(
                run_id="run_hist_fail",
                step=10,
                tokens_seen=4096,
                wall_time_s=12.0,
                metrics={"train_loss": 4.2, "tok_per_s": 350.0},
            )

        ov = client.get("/api/projects/overview").json()
        assert ov["preset_drift"]["modified"] is True
        assert ov["preset_drift"]["display_label"] == "340m_deep_thin (modified)"
        tr = ov["training_run_progress"]
        assert tr["is_live"] is False
        assert tr["state"] == "failed"
        assert tr["live_tok_per_s"] is None
        assert tr["live_eta_seconds"] is None
        assert tr["last_run_tok_per_s"] == 350.0
        assert tr["throughput_source"] == "last_run"
        assert tr["tokens_seen"] == 4096
        pp = ov["pipeline_progress"]
        assert pp["total_steps"] == 9
        assert pp["completed_steps"] == 2  # Config + Data Sources

        # Storage overview exposes dataset_sources with real file count & bytes
        st = client.get("/api/storage/overview").json()
        assert len(st["dataset_sources"]) == 1
        assert st["dataset_sources"][0]["name"] == "sample_ds"
        assert st["dataset_sources"][0]["file_count"] == 1
        assert st["dataset_sources"][0]["total_bytes"] > 0
