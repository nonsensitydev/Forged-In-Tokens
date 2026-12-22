"""Conversation library, local preview, and user-approved teacher drafts."""

from __future__ import annotations

import json
from contextlib import closing
from itertools import islice
from pathlib import Path

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from fit.data.conversations import ImportSpec, Row, describe, iter_rows, normalize, publish
from fit.data.teacher import TeacherRequest, draft
from fit.hybrid.paths import default_corpus_root
from fit.telemetry import storage

router = APIRouter(prefix="/api/conversations", tags=["conversations"])


class Review(BaseModel):
    examples: list[Row] = Field(min_length=1, max_length=200)
    teacher_model: str = Field(default="", max_length=200)


class Preview(ImportSpec):
    offset: int = Field(default=0, ge=0, le=999999)
    text_column: str = ""


@router.get("/library")
def library(request: Request) -> Row:
    project = request.app.state.fit.require_project()
    items = []
    if (project / "fit.db").exists():
        with closing(storage.connect(project / "fit.db")) as db:
            for entry in db.execute(
                "SELECT name,path,stats_json FROM artifacts "
                "WHERE kind='conversations' ORDER BY rowid DESC"
            ):
                folder = project / entry["path"]
                if (folder / "train.jsonl").is_file():
                    items.append(
                        dict(
                            name=entry["name"], **describe(folder, json.loads(entry["stats_json"]))
                        )
                    )
    # This is a path on the selected node. It never causes a network download.
    corpus = default_corpus_root(request.app.state.fit.projects_root)
    folder = corpus / "fit_chat_th_v1" / "ready"
    if (
        (folder / "stats.json").is_file()
        and (folder / "train.jsonl").is_file()
        and (folder / "validation.jsonl").is_file()
    ):
        stats = json.loads((folder / "stats.json").read_text("utf-8"))
        items.append(dict(name="Thai conversation starter", **describe(folder, stats)))
    examples = {}
    for key, sub in (("summary", "thaisum"), ("text", "fineweb2_thai")):
        base = corpus / sub
        if base.is_dir():
            path = next(
                (p for parent in [base / "data", base] for p in parent.glob("train*.parquet")), None
            )
            if not path and key == "text":
                path = next((base / "data" / "tha_Thai" / "train").glob("*.parquet"), None)
            if path:
                examples[key] = str(path)
    return {"datasets": items, "examples": examples}


@router.post("/preview")
def preview(body: Preview) -> Row:
    row = next(islice(iter_rows(Path(body.path), body.offset + 1), body.offset, None), None)
    if row is None:
        raise ValueError("No example at this position.")
    columns = list(row)
    if body.text_column:
        value = row.get(body.text_column)
        if not isinstance(value, str):
            return {"columns": columns, "problem": "Choose a column containing text."}
        return {"columns": columns, "text": value[:16000], "truncated": len(value) > 16000}
    try:
        example = normalize(row, body)
    except ValueError as exc:
        return {
            "columns": columns,
            "problem": f"Cannot read this example ({exc}). Adjust the format or column names.",
        }
    return {"columns": columns, "example": example}


@router.post("/import")
def import_file(request: Request, body: ImportSpec) -> Row:
    return publish(request.app.state.fit.require_project(), body)


@router.post("/teacher")
def teacher(body: TeacherRequest) -> Row:
    return draft(body)


@router.post("/save")
def save(request: Request, body: Review) -> Row:
    return publish(
        request.app.state.fit.require_project(),
        reviews=body.examples,
        teacher_model=body.teacher_model,
    )
