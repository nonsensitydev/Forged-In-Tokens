"""Tests for bounded-memory Parquet streaming and source inspection."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from fit.data.parquet_stream import inspect_sources, iter_documents
from fit.data.records import Document


def _write_parquet(path: Path, data: dict[str, list[object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(data).write_parquet(path)
    return path


def test_iter_documents_streams_nested_files_with_stable_unique_ids(tmp_path: Path) -> None:
    _write_parquet(
        tmp_path / "en" / "sub_a" / "part.parquet",
        {"text": ["doc a0", None, "doc a2"]},
    )
    _write_parquet(
        tmp_path / "en" / "sub_b" / "part.parquet",
        {"text": ["doc b0", "doc b1"]},
    )
    _write_parquet(
        tmp_path / "th" / "wiki.parquet",
        {"body": ["สวัสดีประเทศไทย", "ภาษาไทย"]},
    )

    sources = [
        {
            "name": "en_web",
            "parquet_glob": str(tmp_path / "en" / "**" / "*.parquet"),
            "text_column": "text",
        },
        {
            "name": "th_wiki",
            "parquet_glob": str(tmp_path / "th" / "*.parquet"),
            "text_column": "body",
        },
    ]

    run1 = list(iter_documents(sources, batch_size=2))
    run2 = list(iter_documents(sources, batch_size=1))

    assert len(run1) == 6
    assert all(isinstance(doc, Document) for doc in run1)
    assert [d.text for d in run1] == [
        "doc a0",
        "doc a2",
        "doc b0",
        "doc b1",
        "สวัสดีประเทศไทย",
        "ภาษาไทย",
    ]
    assert [d.source for d in run1] == [
        "en_web",
        "en_web",
        "en_web",
        "en_web",
        "th_wiki",
        "th_wiki",
    ]
    # Stable across runs and batch sizes, and collision-free across sub_a/part.parquet vs sub_b/part.parquet.
    ids1 = [d.id for d in run1]
    ids2 = [d.id for d in run2]
    assert ids1 == ids2
    assert len(set(ids1)) == len(ids1)


def test_iter_documents_optional_id_column_and_base_dir(tmp_path: Path) -> None:
    _write_parquet(
        tmp_path / "raw" / "shard.parquet",
        {"doc_id": ["x1", "x2"], "content": ["hello world", "second doc"]},
    )
    sources = [
        {
            "name": "custom",
            "parquet_glob": "raw/*.parquet",
            "text_column": "content",
            "id_column": "doc_id",
        }
    ]
    docs = list(iter_documents(sources, base_dir=tmp_path))
    assert len(docs) == 2
    assert docs[0].id.endswith(":x1")
    assert docs[1].id.endswith(":x2")
    assert docs[0].id != docs[1].id


def test_iter_documents_errors_on_bad_glob_schema_or_duplicates(tmp_path: Path) -> None:
    p = _write_parquet(tmp_path / "nums.parquet", {"value": [1, 2, 3], "text": ["a", "b", "c"]})

    with pytest.raises(FileNotFoundError, match="matched 0 parquet files"):
        list(
            iter_documents(
                [
                    {
                        "name": "missing",
                        "parquet_glob": str(tmp_path / "nope*.parquet"),
                        "text_column": "text",
                    }
                ]
            )
        )

    with pytest.raises(KeyError, match="missing text_column"):
        list(
            iter_documents(
                [{"name": "bad_col", "parquet_glob": str(p), "text_column": "missing_col"}]
            )
        )

    with pytest.raises(TypeError, match="expected a string"):
        list(iter_documents([{"name": "bad_type", "parquet_glob": str(p), "text_column": "value"}]))

    with pytest.raises(ValueError, match="Duplicate source name"):
        list(
            iter_documents(
                [
                    {"name": "dup", "parquet_glob": str(p), "text_column": "text"},
                    {"name": "dup", "parquet_glob": str(p), "text_column": "text"},
                ]
            )
        )


def test_inspect_sources_returns_accurate_json_serializable_stats(tmp_path: Path) -> None:
    _write_parquet(
        tmp_path / "s1.parquet",
        {"text": ["hello", None, "ไทย"], "extra": [1, 2, 3]},
    )
    _write_parquet(
        tmp_path / "s2.parquet",
        {"text": ["world!"]},
    )

    stats = inspect_sources(
        [
            {"name": "src_a", "parquet_glob": str(tmp_path / "s1.parquet"), "text_column": "text"},
            {"name": "src_b", "parquet_glob": str(tmp_path / "s2.parquet"), "text_column": "text"},
        ]
    )
    # Must be strictly JSON-serializable.
    roundtrip = json.loads(json.dumps(stats))
    assert roundtrip["source_count"] == 2
    assert roundtrip["total_files"] == 2
    assert roundtrip["total_rows"] == 4
    assert roundtrip["total_non_null_rows"] == 3
    assert roundtrip["total_null_rows"] == 1
    assert roundtrip["total_chars"] == len("hello") + len("ไทย") + len("world!")
    assert roundtrip["total_text_bytes"] == (len(b"hello") + len("ไทย".encode()) + len(b"world!"))
    assert roundtrip["total_file_bytes"] > 0
    assert roundtrip["sources"][0]["schema"]["text"] == "String"
    assert roundtrip["sources"][0]["schema"]["extra"] == "Int64"
