"""Tokenizer audit, interactive Thai/EN token colorizer, and packed shard inspector."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path
from typing import Any

import regex
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from tokenizers import Tokenizer

from fit.config.composer import load_config
from fit.core import lineage
from fit.data.packer import open_shard_memmap, read_shard_index
from fit.telemetry import storage

router = APIRouter(prefix="/api/tokenizer", tags=["tokenizer"])

_THAI_RE = regex.compile(r"[\u0E01-\u0E4E]")
_LATIN_RE = regex.compile(r"\p{Latin}")
_DIGIT_RE = regex.compile(r"\p{N}")
_BYTE_TOKEN_RE = regex.compile(r"^<0x[0-9A-Fa-f]{2}>$")


class TokenizeTextRequest(BaseModel):
    text: str


def _latest_artifact(proj: Path, kind: str) -> dict[str, Any] | None:
    db_path = proj / "fit.db"
    if not db_path.is_file():
        return None
    cfg = load_config(proj / "fit.yaml")
    with closing(storage.connect(db_path)) as db:
        pid = lineage.register_project(db, proj, cfg.model_dump(mode="python"))
        row = db.execute(
            "SELECT * FROM artifacts WHERE project_id = ? AND kind = ? ORDER BY rowid DESC LIMIT 1",
            (pid, kind),
        ).fetchone()
    if row is None:
        return None
    item = dict(row)
    item["stats"] = json.loads(item.get("stats_json", "{}"))
    return item


def _classify_piece(piece: str, is_special: bool) -> str:
    if is_special:
        return "special"
    has_th = bool(_THAI_RE.search(piece))
    has_lat = bool(_LATIN_RE.search(piece))
    if has_th and has_lat:
        return "mixed"
    if has_th:
        return "thai"
    if has_lat:
        return "latin"
    if _DIGIT_RE.search(piece):
        return "digit"
    return "punct_ws"


@router.get("/audit")
def get_tokenizer_audit(request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    art = _latest_artifact(proj, "tokenizer")
    if art is None:
        return {"available": False}
    tok_dir = Path(art["path"])
    if not tok_dir.is_absolute():
        tok_dir = proj / tok_dir
    tax_path = tok_dir / "tax.json"
    tax = json.loads(tax_path.read_text(encoding="utf-8")) if tax_path.is_file() else {}
    return {
        "available": True,
        "artifact_id": art["id"],
        "stats": art["stats"],
        "tax": tax,
    }


@router.post("/tokenize")
def tokenize_text(req: TokenizeTextRequest, request: Request) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    art = _latest_artifact(proj, "tokenizer")
    if art is None:
        raise HTTPException(
            status_code=404,
            detail="No trained tokenizer artifact found in project. Run Data & Parquet Prepare first.",
        )
    tok_dir = Path(art["path"])
    if not tok_dir.is_absolute():
        tok_dir = proj / tok_dir
    tok_file = tok_dir / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_file))
    tok.encode_special_tokens = True

    tok_json = json.loads(tok.to_str())
    merges = tok_json.get("model", {}).get("merges") or []
    merge_rank_by_str: dict[str, int] = {}
    for rank, m in enumerate(merges):
        if isinstance(m, str):
            merge_rank_by_str[m.replace(" ", "")] = rank
        elif isinstance(m, list) and len(m) == 2:
            merge_rank_by_str["".join(m)] = rank

    added_specials = {
        int(k) for k, v in tok.get_added_tokens_decoder().items() if getattr(v, "special", False)
    }

    enc = tok.encode(req.text, add_special_tokens=False)
    tokens_out: list[dict[str, Any]] = []
    byte_fallback_count = 0

    for tid, tok_str, offset in zip(enc.ids, enc.tokens, enc.offsets, strict=True):
        decoded = tok.decode([tid], skip_special_tokens=False)
        raw_bytes = decoded.encode("utf-8", errors="replace")
        is_special = tid in added_specials
        is_bf = bool(_BYTE_TOKEN_RE.match(tok_str)) or (
            len(raw_bytes) == 1 and len(tok_str) == 1 and ord(tok_str) > 127
        )
        if is_bf:
            byte_fallback_count += 1
        tokens_out.append(
            {
                "id": int(tid),
                "token": tok_str,
                "display": decoded if decoded else tok_str,
                "utf8_hex": " ".join(f"{b:02X}" for b in raw_bytes),
                "byte_len": len(raw_bytes),
                "merge_rank": merge_rank_by_str.get(tok_str),
                "is_byte_fallback": is_bf,
                "is_special": is_special,
                "script": _classify_piece(decoded, is_special),
                "offset": list(offset),
            }
        )

    return {
        "text": req.text,
        "char_count": len(req.text),
        "byte_count": len(req.text.encode("utf-8")),
        "token_count": len(tokens_out),
        "byte_fallback_count": byte_fallback_count,
        "tokens": tokens_out,
    }


@router.get("/pack-preview")
def get_pack_preview(request: Request, max_sequences: int = 8) -> dict[str, Any]:
    proj = request.app.state.fit.require_project()
    art = _latest_artifact(proj, "pack")
    if art is None:
        return {"available": False}
    pack_dir = Path(art["path"])
    if not pack_dir.is_absolute():
        pack_dir = proj / pack_dir

    shards = sorted(pack_dir.glob("shard_*.bin"))
    sequences: list[dict[str, Any]] = []
    utilization_hist: list[float] = []
    seq_len = 0
    if shards:
        idx_path = shards[0].with_suffix(".idx")
        header, seq_recs, _footer = read_shard_index(idx_path)
        seq_len = int(header["seq_len"])
        dtype_name = str(header["dtype"])
        mmap = open_shard_memmap(shards[0], seq_len=seq_len, dtype=dtype_name)
        for rec in seq_recs[: max(1, min(32, max_sequences))]:
            used = int(rec["used_tokens"])
            utilization_hist.append(round(used / max(seq_len, 1), 4))
            sequences.append(
                {
                    "seq_idx": int(rec["seq_idx"]),
                    "used_tokens": used,
                    "pad_tokens": int(rec["pad_tokens"]),
                    "utilization": round(used / max(seq_len, 1), 4),
                    "docs": rec.get("docs", []),
                    "preview_ids": mmap[int(rec["seq_idx"]), :16].astype(int).tolist(),
                }
            )
        if len(seq_recs) > len(utilization_hist):
            for rec in seq_recs[len(utilization_hist) : 256]:
                utilization_hist.append(round(int(rec["used_tokens"]) / max(seq_len, 1), 4))

    val_files = []
    for vf in sorted(pack_dir.glob("val_*.bin")):
        val_files.append(
            {
                "name": vf.stem,
                "path": str(vf),
                "bytes": vf.stat().st_size,
            }
        )

    return {
        "available": True,
        "artifact_id": art["id"],
        "pack_dir": str(pack_dir),
        "seq_len": seq_len,
        "stats": art["stats"],
        "sequences": sequences,
        "utilization_samples": utilization_hist,
        "validation_shards": val_files,
    }
