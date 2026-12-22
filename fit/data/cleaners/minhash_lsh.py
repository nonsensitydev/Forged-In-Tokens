"""Disk-backed, memory-bounded, script-aware MinHash LSH deduplicator with cluster rehydration telemetry."""

from __future__ import annotations

import hashlib
import math
import shutil
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Literal

import numpy as np
import regex
from datasketch import MinHash
from datasketch import lsh as datasketch_lsh
from pydantic import Field

from fit.core.registry import StrictParams
from fit.data.cleaners.base import CleanerPlugin
from fit.data.records import Document

_WORD_RE = regex.compile(r"\p{L}+|\p{N}+")
_WS_RE = regex.compile(r"\s+")
_THAI_CHAR_RE = regex.compile(r"[\u0E01-\u0E4E]")


def _compute_band_params(threshold: float, num_perm: int) -> tuple[int, int]:
    """Compute optimal LSH (bands, rows_per_band) matching datasketch's analytical objective."""
    opt_fn = getattr(datasketch_lsh, "_optimal_param", None)
    if callable(opt_fn):
        b, r = opt_fn(threshold, num_perm, 0.5, 0.5)
        return int(b), int(r)
    best_b, best_r = 1, num_perm
    best_err = float("inf")
    for b in range(1, num_perm + 1):
        max_r = num_perm // b
        for r in range(1, max_r + 1):
            # Approximate integration error on [0, 1] around threshold.
            fp = sum(
                (1.0 - (1.0 - (x**r)) ** b) * (threshold / 20.0)
                for x in ((i + 0.5) * threshold / 20.0 for i in range(20))
            )
            fn = sum(
                ((1.0 - (x**r)) ** b) * ((1.0 - threshold) / 20.0)
                for x in (threshold + (i + 0.5) * (1.0 - threshold) / 20.0 for i in range(20))
            )
            err = 0.5 * (fp + fn)
            if err < best_err:
                best_err = err
                best_b, best_r = b, r
    return best_b, best_r


class MinHashLshParams(StrictParams):
    shingle_mode: Literal["word", "char", "auto"] = Field(
        default="auto",
        description="Shingling strategy: 'word' (EN), 'char' (TH), or 'auto' (selected by doc.lang).",
    )
    shingle_size: int | None = Field(
        default=None,
        ge=2,
        le=32,
        description="Explicit shingle size override. When omitted, uses word_shingle_size/char_shingle_size.",
    )
    word_shingle_size: int = Field(
        default=5,
        ge=2,
        le=32,
        description="Word n-gram size used in 'word' mode or 'auto' mode for English docs.",
    )
    char_shingle_size: int = Field(
        default=9,
        ge=2,
        le=32,
        description="Whitespace-stripped char n-gram size used in 'char' mode or 'auto' mode for Thai/mixed docs.",
    )
    threshold: float = Field(
        default=0.85,
        gt=0.0,
        lt=1.0,
        description="Jaccard similarity threshold for near-duplicate detection.",
    )
    num_perm: int = Field(
        default=128,
        ge=16,
        le=512,
        description="Number of MinHash permutations.",
    )
    seed: int = Field(default=1, description="Deterministic MinHash permutation seed.")
    verify_jaccard: bool = Field(
        default=True,
        description="Verify LSH candidate matches against exact MinHash signature Jaccard >= threshold.",
    )
    storage_path: str | None = Field(
        default=None,
        description="Optional SQLite index path on disk. Uses an auto-cleaned temporary SQLite file when omitted.",
    )
    sqlite_cache_mb: int = Field(
        default=16,
        ge=1,
        le=512,
        description="Hard SQLite page cache budget in MiB to keep RAM usage strictly bounded.",
    )
    max_docs_in_index: int | None = Field(
        default=None,
        ge=1,
        description="Optional sliding window cap on indexed documents to bound disk usage as well as RAM.",
    )
    rehydrate_clusters: bool = Field(
        default=False,
        description="Enable Dedup-Informed Cluster Rehydration (retain up to log-scaled copies of high-frequency clusters).",
    )
    max_cluster_copies: int = Field(
        default=1,
        ge=1,
        le=16,
        description="Maximum retained documents per dedup cluster when rehydrate_clusters=True.",
    )


class MinHashLshCleaner(CleanerPlugin):
    """Disk-backed SQLite MinHash LSH deduplicator with script-aware shingling and cluster tracking."""

    name = "minhash_lsh"

    def __init__(
        self,
        *,
        shingle_mode: Literal["word", "char", "auto"] = "auto",
        shingle_size: int | None = None,
        word_shingle_size: int = 5,
        char_shingle_size: int = 9,
        threshold: float = 0.85,
        num_perm: int = 128,
        seed: int = 1,
        verify_jaccard: bool = True,
        storage_path: str | None = None,
        sqlite_cache_mb: int = 16,
        max_docs_in_index: int | None = None,
        rehydrate_clusters: bool = False,
        max_cluster_copies: int = 1,
    ) -> None:
        self.shingle_mode = shingle_mode
        self.shingle_size = shingle_size
        self.word_shingle_size = word_shingle_size
        self.char_shingle_size = char_shingle_size
        self.threshold = threshold
        self.num_perm = num_perm
        self.seed = seed
        self.verify_jaccard = verify_jaccard
        self.sqlite_cache_mb = sqlite_cache_mb
        self.max_docs_in_index = max_docs_in_index
        self.rehydrate_clusters = rehydrate_clusters
        self.max_cluster_copies = max_cluster_copies

        self.bands, self.rows = _compute_band_params(threshold, num_perm)
        self._closed = False
        self._owns_temp_dir = False
        self._temp_dir: Path | None = None

        if storage_path is not None:
            self._db_path = Path(storage_path)
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            self._temp_dir = Path(tempfile.mkdtemp(prefix="fit_minhash_lsh_"))
            self._owns_temp_dir = True
            self._db_path = self._temp_dir / "lsh_index.sqlite3"

        self._conn = sqlite3.connect(str(self._db_path))
        self._configure_db()
        self._pending_writes = 0
        self._indexed_docs = self._conn.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
        self._exact_dups = 0
        self._near_dups = 0
        self._rehydrated_docs = 0
        self._evicted_docs = 0
        self._mode_counts: dict[str, int] = {"word": 0, "char": 0}

    def _configure_db(self) -> None:
        cache_kib = -int(self.sqlite_cache_mb * 1024)
        cur = self._conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute("PRAGMA synchronous=NORMAL;")
        cur.execute(f"PRAGMA cache_size={cache_kib};")
        cur.execute("PRAGMA temp_store=FILE;")
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS clusters (
                cluster_id INTEGER PRIMARY KEY AUTOINCREMENT,
                rep_doc_id TEXT NOT NULL,
                lang TEXT NOT NULL,
                size INTEGER NOT NULL DEFAULT 1,
                kept_copies INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE IF NOT EXISTS docs (
                doc_key INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL,
                lang TEXT NOT NULL,
                mode TEXT NOT NULL,
                cluster_id INTEGER NOT NULL,
                sig BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS buckets (
                band INTEGER NOT NULL,
                band_hash BLOB NOT NULL,
                doc_key INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_buckets_lookup ON buckets(band, band_hash);
            CREATE INDEX IF NOT EXISTS idx_buckets_doc_key ON buckets(doc_key);
            CREATE TABLE IF NOT EXISTS exact_hashes (
                text_hash BLOB PRIMARY KEY,
                cluster_id INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_exact_cluster ON exact_hashes(cluster_id);
            """
        )
        self._conn.commit()

    def _resolve_doc_mode(self, doc: Document) -> tuple[Literal["word", "char"], int]:
        if self.shingle_mode == "word":
            return "word", (self.shingle_size or self.word_shingle_size)
        if self.shingle_mode == "char":
            return "char", (self.shingle_size or self.char_shingle_size)
        # Auto mode: Thai and mixed use whitespace-stripped char shingles; English uses word shingles.
        if doc.lang == "en":
            return "word", (self.shingle_size or self.word_shingle_size)
        if doc.lang in ("th", "mixed"):
            return "char", (self.shingle_size or self.char_shingle_size)
        if _THAI_CHAR_RE.search(doc.text):
            return "char", (self.shingle_size or self.char_shingle_size)
        return "word", (self.shingle_size or self.word_shingle_size)

    def _build_shingles(
        self,
        text: str,
        mode: Literal["word", "char"],
        k: int,
    ) -> tuple[bytes, list[bytes]]:
        lowered = text.lower()
        if mode == "word":
            tokens = _WORD_RE.findall(lowered)
            norm_bytes = ("w:" + " ".join(tokens)).encode("utf-8")
            exact_hash = hashlib.sha256(norm_bytes).digest()
            if not tokens:
                return exact_hash, []
            if len(tokens) < k:
                return exact_hash, [norm_bytes]
            seen = {"w:" + " ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}
            return exact_hash, [s.encode("utf-8") for s in seen]

        compact = _WS_RE.sub("", lowered)
        norm_bytes = ("c:" + compact).encode("utf-8")
        exact_hash = hashlib.sha256(norm_bytes).digest()
        if not compact:
            return exact_hash, []
        if len(compact) < k:
            return exact_hash, [norm_bytes]
        seen = {"c:" + compact[i : i + k] for i in range(len(compact) - k + 1)}
        return exact_hash, [s.encode("utf-8") for s in seen]

    def _compute_signature(self, shingles: list[bytes]) -> np.ndarray:
        mh = MinHash(num_perm=self.num_perm, seed=self.seed)
        # datasketch builds a shingles × permutations array per update.
        for start in range(0, len(shingles), 1024):
            mh.update_batch(shingles[start : start + 1024])
        return np.asarray(mh.hashvalues, dtype=np.uint64)

    def _band_hashes(self, sig: np.ndarray, mode: str) -> list[tuple[int, bytes]]:
        prefix = b"w" if mode == "word" else b"c"
        out: list[tuple[int, bytes]] = []
        r = self.rows
        for band_idx in range(self.bands):
            band_slice = sig[band_idx * r : (band_idx + 1) * r]
            digest = hashlib.blake2b(prefix + band_slice.tobytes(), digest_size=12).digest()
            out.append((band_idx, digest))
        return out

    def _maybe_rehydrate(self, cur: sqlite3.Cursor, cluster_id: int) -> bool:
        """Update cluster size and decide whether to rehydrate a copy."""
        cur.execute(
            "UPDATE clusters SET size = size + 1 WHERE cluster_id = ?",
            (cluster_id,),
        )
        if not self.rehydrate_clusters or self.max_cluster_copies <= 1:
            return False
        row = cur.execute(
            "SELECT size, kept_copies FROM clusters WHERE cluster_id = ?",
            (cluster_id,),
        ).fetchone()
        if row is None:
            return False
        size, kept_copies = int(row[0]), int(row[1])
        # Logarithmic cluster rehydration target: 1 + floor(log2(size)), capped by max_cluster_copies.
        target_copies = min(self.max_cluster_copies, 1 + math.floor(math.log2(max(1, size))))
        if kept_copies < target_copies:
            cur.execute(
                "UPDATE clusters SET kept_copies = kept_copies + 1 WHERE cluster_id = ?",
                (cluster_id,),
            )
            self._rehydrated_docs += 1
            return True
        return False

    def _evict_if_needed(self, cur: sqlite3.Cursor) -> None:
        if self.max_docs_in_index is None or self._indexed_docs <= self.max_docs_in_index:
            return
        overflow = self._indexed_docs - self.max_docs_in_index
        cur.execute("SELECT doc_key FROM docs ORDER BY doc_key LIMIT 1 OFFSET ?", (overflow - 1,))
        cutoff = cur.fetchone()[0]
        for table in ("exact_hashes", "clusters"):
            cur.execute(
                f"DELETE FROM {table} WHERE cluster_id IN (SELECT cluster_id FROM docs WHERE doc_key <= ?)",
                (cutoff,),
            )
        cur.execute("DELETE FROM buckets WHERE doc_key <= ?", (cutoff,))
        cur.execute("DELETE FROM docs WHERE doc_key <= ?", (cutoff,))
        self._indexed_docs -= overflow
        self._evicted_docs += overflow

    def _maybe_commit(self, *, force: bool = False) -> None:
        self._pending_writes += 1
        if force or self._pending_writes >= 256:
            self._conn.commit()
            self._pending_writes = 0

    def process(self, doc: Document) -> Document | None:
        return self.process_with_reason(doc)[0]

    def process_with_reason(self, doc: Document) -> tuple[Document | None, str | None]:
        if self._closed:
            raise RuntimeError("Cannot process documents with a closed MinHashLshCleaner")

        mode, k = self._resolve_doc_mode(doc)
        self._mode_counts[mode] = self._mode_counts.get(mode, 0) + 1
        exact_hash, shingles = self._build_shingles(doc.text, mode, k)
        if not shingles:
            return doc, None

        cur = self._conn.cursor()

        # Fast O(1) exact duplicate lookup.
        exact_row = cur.execute(
            "SELECT cluster_id FROM exact_hashes WHERE text_hash = ?",
            (exact_hash,),
        ).fetchone()
        if exact_row is not None:
            cluster_id = int(exact_row[0])
            self._exact_dups += 1
            keep_copy = self._maybe_rehydrate(cur, cluster_id)
            self._maybe_commit()
            return (doc, None) if keep_copy else (None, "exact_duplicate")

        sig = self._compute_signature(shingles)
        band_pairs = self._band_hashes(sig, mode)

        # A frequent band can have millions of members. Stream the join and stop on a hit.
        matched_cluster: int | None = None
        for band_idx, bhash in band_pairs:
            for cand_cluster_id, cand_sig_blob in cur.execute(
                "SELECT d.cluster_id, d.sig FROM buckets AS b JOIN docs AS d USING(doc_key) "
                "WHERE b.band = ? AND b.band_hash = ?",
                (band_idx, bhash),
            ):
                if not self.verify_jaccard:
                    matched_cluster = int(cand_cluster_id)
                    break
                cand_sig = np.frombuffer(cand_sig_blob, dtype=np.uint64)
                est_jaccard = float(np.mean(sig == cand_sig))
                if est_jaccard >= self.threshold:
                    matched_cluster = int(cand_cluster_id)
                    break
            if matched_cluster is not None:
                break

        if matched_cluster is not None:
            self._near_dups += 1
            cur.execute(
                "INSERT OR IGNORE INTO exact_hashes(text_hash, cluster_id) VALUES (?, ?)",
                (exact_hash, matched_cluster),
            )
            keep_copy = self._maybe_rehydrate(cur, matched_cluster)
            self._maybe_commit()
            return (doc, None) if keep_copy else (None, "minhash_duplicate")

        # Unique document: create a new cluster and insert into SQLite index.
        cur.execute(
            "INSERT INTO clusters(rep_doc_id, lang, size, kept_copies) VALUES (?, ?, 1, 1)",
            (doc.id, doc.lang),
        )
        cluster_id = int(cur.lastrowid)
        cur.execute(
            "INSERT INTO docs(doc_id, lang, mode, cluster_id, sig) VALUES (?, ?, ?, ?, ?)",
            (doc.id, doc.lang, mode, cluster_id, sig.tobytes()),
        )
        doc_key = int(cur.lastrowid)
        cur.executemany(
            "INSERT INTO buckets(band, band_hash, doc_key) VALUES (?, ?, ?)",
            [(band_idx, bhash, doc_key) for band_idx, bhash in band_pairs],
        )
        cur.execute(
            "INSERT OR IGNORE INTO exact_hashes(text_hash, cluster_id) VALUES (?, ?)",
            (exact_hash, cluster_id),
        )
        self._indexed_docs += 1
        self._evict_if_needed(cur)
        self._maybe_commit()
        return doc, None

    def stats(self) -> dict[str, Any]:
        cluster_summary = {
            "total_clusters": 0,
            "multi_doc_clusters": 0,
            "max_cluster_size": 0,
            "size_histogram": {"1": 0, "2-3": 0, "4-9": 0, "10+": 0},
        }
        db_bytes = 0
        if not self._closed:
            self._maybe_commit(force=True)
            cur = self._conn.cursor()
            row = cur.execute(
                """
                SELECT
                    COUNT(*),
                    SUM(CASE WHEN size > 1 THEN 1 ELSE 0 END),
                    MAX(size),
                    SUM(CASE WHEN size = 1 THEN 1 ELSE 0 END),
                    SUM(CASE WHEN size BETWEEN 2 AND 3 THEN 1 ELSE 0 END),
                    SUM(CASE WHEN size BETWEEN 4 AND 9 THEN 1 ELSE 0 END),
                    SUM(CASE WHEN size >= 10 THEN 1 ELSE 0 END)
                FROM clusters
                """
            ).fetchone()
            if row and row[0]:
                cluster_summary = {
                    "total_clusters": int(row[0] or 0),
                    "multi_doc_clusters": int(row[1] or 0),
                    "max_cluster_size": int(row[2] or 0),
                    "size_histogram": {
                        "1": int(row[3] or 0),
                        "2-3": int(row[4] or 0),
                        "4-9": int(row[5] or 0),
                        "10+": int(row[6] or 0),
                    },
                }
            if self._db_path.exists():
                db_bytes = int(self._db_path.stat().st_size)

        return {
            "backend": "sqlite_lsh",
            "bands": self.bands,
            "rows_per_band": self.rows,
            "threshold": self.threshold,
            "num_perm": self.num_perm,
            "sqlite_cache_mb": self.sqlite_cache_mb,
            "indexed_docs": self._indexed_docs,
            "evicted_docs": self._evicted_docs,
            "exact_duplicates": self._exact_dups,
            "near_duplicates": self._near_dups,
            "rehydrated_docs": self._rehydrated_docs,
            "mode_counts": dict(self._mode_counts),
            "db_size_bytes": db_bytes,
            "clusters": cluster_summary,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._conn.commit()
        finally:
            self._conn.close()
        if self._owns_temp_dir and self._temp_dir is not None:
            shutil.rmtree(self._temp_dir, ignore_errors=True)
