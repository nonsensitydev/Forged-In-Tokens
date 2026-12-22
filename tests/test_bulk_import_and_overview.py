"""Tests for bulk nested dataset folder import and active project overview API."""

from __future__ import annotations

from pathlib import Path

import polars as pl
from fastapi.testclient import TestClient

from fit.server.app import create_app
from fit.server.routes.config import simple_llm_overrides


def test_bulk_nested_dataset_scan_import_and_project_overview(tmp_path: Path):
    corpora_root = tmp_path / "corpora"
    (corpora_root / "thai_wiki").mkdir(parents=True)
    (corpora_root / "en_books" / "train").mkdir(parents=True)
    (corpora_root / "code_docs").mkdir(parents=True)

    pl.DataFrame({"text": ["สวัสดีโลก 1", "สวัสดีโลก 2"]}).write_parquet(
        corpora_root / "thai_wiki" / "part-0.parquet"
    )
    pl.DataFrame({"content": ["Once upon a time", "Another story"]}).write_parquet(
        corpora_root / "en_books" / "train" / "part-0.parquet"
    )
    pl.DataFrame({"body": ["def foo(): return 1"]}).write_parquet(
        corpora_root / "code_docs" / "part-0.parquet"
    )

    projects_root = tmp_path / "projects"
    app = create_app(projects_root=projects_root)
    with TestClient(app) as client:
        overrides = simple_llm_overrides("th_en", "cpu")
        create_res = client.post(
            "/api/projects",
            json={
                "name": "bulk_overview_proj",
                "model_preset": "custom",
                "language_preset": "th_en",
                "overrides": overrides,
            },
        )
        assert create_res.status_code == 200

        # Scan nested parent folder
        scan_res = client.post(
            "/api/data/scan-dataset-folder",
            json={"root_path": str(corpora_root)},
        )
        assert scan_res.status_code == 200
        body = scan_res.json()
        assert body["total_files"] == 3
        assert len(body["datasets"]) == 3
        by_name = {d["suggested_name"]: d for d in body["datasets"]}
        assert by_name["thai_wiki"]["recommended_text_column"] == "text"
        assert by_name["en_books"]["recommended_text_column"] == "content"
        assert by_name["code_docs"]["recommended_text_column"] == "body"

        # Bulk direct (zero-copy) import with duplicate name deduplication
        imp_res = client.post(
            "/api/data/import-dataset-folder",
            json={
                "mode": "direct",
                "replace_sources": True,
                "datasets": [
                    {
                        "source_path": by_name["thai_wiki"]["abs_path"],
                        "source_name": "shared_name",
                        "text_column": "text",
                    },
                    {
                        "source_path": by_name["en_books"]["abs_path"],
                        "source_name": "shared_name",
                        "text_column": "content",
                    },
                    {
                        "source_path": by_name["code_docs"]["abs_path"],
                        "source_name": "code_docs",
                        "text_column": "body",
                    },
                ],
            },
        )
        assert imp_res.status_code == 200
        imp = imp_res.json()
        assert imp["imported_count"] == 3
        assert imp["total_files"] == 3
        assert imp["total_rows"] == 5

        cfg = client.get("/api/config").json()["config"]
        source_names = [s["name"] for s in cfg["data"]["sources"]]
        assert source_names == ["shared_name", "shared_name_2", "code_docs"]

        # Active Project Overview returns architecture, calculator, 7 stages, completion % and ETA
        ov_res = client.get("/api/projects/overview")
        assert ov_res.status_code == 200
        ov = ov_res.json()
        assert ov["project"]["name"] == "bulk_overview_proj"
        assert ov["calculator"]["parameters"]["total"] > 0
        assert len(ov["stages"]) == 9
        assert ov["stages"][1]["id"] == "sources"
        assert ov["stages"][1]["status"] == "completed"
        assert ov["pipeline_progress"]["completed_steps"] == 2
        assert ov["training_run_progress"]["is_live"] is False
        assert ov["total_remaining_eta_seconds"] > 0
