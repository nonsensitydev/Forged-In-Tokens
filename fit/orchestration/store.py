"""One durable queue per Studio projects root, independent of project telemetry DBs."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from fit.orchestration.spec import TERMINAL, TRANSITIONS, State

SCHEMA = """
CREATE TABLE IF NOT EXISTS providers (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    max_concurrent INTEGER NOT NULL CHECK (max_concurrent >= 1)
);
CREATE TABLE IF NOT EXISTS storage_targets (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    uri TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    project TEXT NOT NULL,
    kind TEXT NOT NULL,
    spec TEXT NOT NULL,
    limits_json TEXT NOT NULL,
    provider_id TEXT NOT NULL REFERENCES providers(id),
    storage_id TEXT NOT NULL REFERENCES storage_targets(id),
    depends_on TEXT REFERENCES jobs(id),
    resumed_from TEXT REFERENCES jobs(id),
    state TEXT NOT NULL CHECK (state IN ('QUEUED','PROVISIONING','SYNCING_IN','RUNNING',
        'SYNCING_OUT','TEARDOWN','COMPLETED','FAILED','CANCELLED','PREEMPTED')),
    outcome TEXT CHECK (outcome IN ('COMPLETED','FAILED','CANCELLED','PREEMPTED')),
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL,
    last_progress_at REAL,
    cancel_requested_at REAL,
    handle TEXT NOT NULL DEFAULT '{}',
    telemetry TEXT,
    cursor INTEGER NOT NULL DEFAULT 0,
    checkpoint_uri TEXT,
    error TEXT,
    lease TEXT,
    lease_until REAL
);
CREATE INDEX IF NOT EXISTS queue_ready ON jobs(state, provider_id, created_at);
CREATE INDEX IF NOT EXISTS queue_project ON jobs(project, created_at);
CREATE TABLE IF NOT EXISTS job_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL REFERENCES jobs(id),
    ts REAL NOT NULL,
    type TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_by_job ON job_events(job_id, seq);
CREATE TABLE IF NOT EXISTS remote_instances (
    provider_id TEXT NOT NULL REFERENCES providers(id),
    instance_id TEXT NOT NULL,
    job_id TEXT NOT NULL REFERENCES jobs(id),
    status TEXT NOT NULL,
    last_seen_at REAL NOT NULL,
    teardown_verified_at REAL,
    PRIMARY KEY (provider_id, instance_id)
);
CREATE TABLE IF NOT EXISTS provider_configs (
    provider_id TEXT PRIMARY KEY REFERENCES providers(id) ON DELETE CASCADE,
    enabled INTEGER NOT NULL DEFAULT 1,
    config_json TEXT NOT NULL DEFAULT '{}',
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS storage_configs (
    storage_id TEXT PRIMARY KEY REFERENCES storage_targets(id) ON DELETE CASCADE,
    config_json TEXT NOT NULL DEFAULT '{}',
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS job_options (
    job_id TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
    target_options_json TEXT NOT NULL DEFAULT '{}'
);
INSERT OR IGNORE INTO providers VALUES ('local_gpu', 'local_gpu', 1);
INSERT OR IGNORE INTO providers VALUES ('vast_ai', 'vast_ai', 2);
INSERT OR IGNORE INTO providers VALUES ('google_colab', 'google_colab', 1);
INSERT OR IGNORE INTO providers VALUES ('generic_ssh', 'generic_ssh', 2);
INSERT OR IGNORE INTO providers VALUES ('auto', 'auto', 4);
INSERT OR IGNORE INTO storage_targets VALUES ('local', 'local', 'file:.');
PRAGMA user_version = 2;
"""

ACTIVE_SQL = "state IN ('PROVISIONING','SYNCING_IN','RUNNING','SYNCING_OUT','TEARDOWN')"


class QueueStore:
    def __init__(self, path: Path):
        self.path = path.resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            if db.execute("PRAGMA user_version").fetchone()[0] > 2:
                raise RuntimeError("Queue database is newer than this version of FIT")
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    @contextmanager
    def write(self):
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    @staticmethod
    def event(db, job_id, event_type, payload):
        db.execute(
            "INSERT INTO job_events(job_id,ts,type,payload) VALUES(?,?,?,?)",
            (job_id, time.time(), event_type, json.dumps(payload, allow_nan=False)),
        )

    @staticmethod
    def _attach_options(db, row_dict: dict[str, Any]) -> dict[str, Any]:
        opt_row = db.execute(
            "SELECT target_options_json FROM job_options WHERE job_id=?",
            (row_dict["id"],),
        ).fetchone()
        if opt_row and opt_row["target_options_json"]:
            try:
                parsed = json.loads(opt_row["target_options_json"])
                row_dict["target_options"] = parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                row_dict["target_options"] = {}
        else:
            row_dict["target_options"] = {}
        return row_dict

    @staticmethod
    def row(db, job_id):
        row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise FileNotFoundError(f"Unknown queue job {job_id}")
        return QueueStore._attach_options(db, dict(row))

    def get(self, job_id):
        with closing(self._connect()) as db:
            return self.row(db, job_id)

    def list_jobs(self, project: Path | None = None):
        with closing(self._connect()) as db:
            where = " WHERE j.project=?" if project else ""
            params = (str(project.resolve()),) if project else ()
            rows = db.execute(
                "SELECT j.*, o.target_options_json FROM jobs j "
                "LEFT JOIN job_options o ON o.job_id = j.id"
                + where
                + " ORDER BY j.created_at DESC, j.rowid DESC",
                params,
            )
            out = []
            for r in rows:
                d = dict(r)
                raw_opt = d.pop("target_options_json", None)
                try:
                    parsed = json.loads(raw_opt) if raw_opt else {}
                    d["target_options"] = parsed if isinstance(parsed, dict) else {}
                except json.JSONDecodeError:
                    d["target_options"] = {}
                out.append(d)
            return out

    def list_providers(self) -> list[dict]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT p.*, c.enabled, c.config_json, c.updated_at AS config_updated_at "
                "FROM providers p LEFT JOIN provider_configs c ON c.provider_id = p.id "
                "ORDER BY p.id"
            )
            out = []
            for r in rows:
                d = dict(r)
                raw_cfg = d.pop("config_json", None)
                d["enabled"] = bool(d["enabled"]) if d["enabled"] is not None else True
                try:
                    cfg = json.loads(raw_cfg) if raw_cfg else {}
                    d["config"] = cfg if isinstance(cfg, dict) else {}
                except json.JSONDecodeError:
                    d["config"] = {}
                out.append(d)
            return out

    def get_provider_config(self, provider_id: str) -> dict[str, Any]:
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT enabled, config_json FROM provider_configs WHERE provider_id=?",
                (provider_id,),
            ).fetchone()
            if row is None:
                return {"enabled": True, "config": {}}
            try:
                parsed = json.loads(row["config_json"]) if row["config_json"] else {}
            except json.JSONDecodeError:
                parsed = {}
            return {
                "enabled": bool(row["enabled"]),
                "config": parsed if isinstance(parsed, dict) else {},
            }

    def upsert_provider_config(
        self,
        provider_id: str,
        *,
        enabled: bool | None = None,
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self.write() as db:
            exists = db.execute(
                "SELECT 1 FROM providers WHERE id=?", (provider_id,)
            ).fetchone()
            if not exists:
                raise ValueError(f"Unknown provider {provider_id!r}")
            cur = db.execute(
                "SELECT enabled, config_json FROM provider_configs WHERE provider_id=?",
                (provider_id,),
            ).fetchone()
            cur_enabled = bool(cur["enabled"]) if cur else True
            try:
                cur_cfg = json.loads(cur["config_json"]) if cur and cur["config_json"] else {}
            except json.JSONDecodeError:
                cur_cfg = {}
            next_enabled = cur_enabled if enabled is None else bool(enabled)
            next_cfg = {**cur_cfg, **config} if config is not None else cur_cfg
            db.execute(
                "INSERT INTO provider_configs(provider_id, enabled, config_json, updated_at) "
                "VALUES(?,?,?,?) "
                "ON CONFLICT(provider_id) DO UPDATE SET "
                "enabled=excluded.enabled, config_json=excluded.config_json, updated_at=excluded.updated_at",
                (provider_id, int(next_enabled), json.dumps(next_cfg, allow_nan=False), time.time()),
            )
            return {"enabled": next_enabled, "config": next_cfg}

    def list_storage_targets(self) -> list[dict]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT s.*, c.config_json, c.updated_at AS config_updated_at "
                "FROM storage_targets s LEFT JOIN storage_configs c ON c.storage_id = s.id "
                "ORDER BY s.id"
            )
            out = []
            for r in rows:
                d = dict(r)
                raw_cfg = d.pop("config_json", None)
                try:
                    cfg = json.loads(raw_cfg) if raw_cfg else {}
                    d["config"] = cfg if isinstance(cfg, dict) else {}
                except json.JSONDecodeError:
                    d["config"] = {}
                out.append(d)
            return out

    def upsert_storage_target(
        self,
        storage_id: str,
        *,
        kind: str,
        uri: str,
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self.write() as db:
            db.execute(
                "INSERT INTO storage_targets(id, kind, uri) VALUES(?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET kind=excluded.kind, uri=excluded.uri",
                (storage_id, kind, uri),
            )
            db.execute(
                "INSERT INTO storage_configs(storage_id, config_json, updated_at) VALUES(?,?,?) "
                "ON CONFLICT(storage_id) DO UPDATE SET "
                "config_json=excluded.config_json, updated_at=excluded.updated_at",
                (storage_id, json.dumps(config or {}, allow_nan=False), time.time()),
            )
        return next(item for item in self.list_storage_targets() if item["id"] == storage_id)

    def delete_storage_target(self, storage_id: str) -> bool:
        if storage_id == "local":
            raise ValueError("Cannot delete the built-in local storage target")
        with self.write() as db:
            active_refs = db.execute(
                f"SELECT COUNT(*) FROM jobs WHERE storage_id=? AND {ACTIVE_SQL}",
                (storage_id,),
            ).fetchone()[0]
            if active_refs:
                raise ValueError("Cannot delete a storage target with active jobs")
            db.execute("DELETE FROM storage_configs WHERE storage_id=?", (storage_id,))
            cur = db.execute("DELETE FROM storage_targets WHERE id=?", (storage_id,))
            return cur.rowcount > 0

    def set_job_options(self, db, job_id: str, options: dict[str, Any]) -> None:
        db.execute(
            "INSERT INTO job_options(job_id, target_options_json) VALUES(?,?) "
            "ON CONFLICT(job_id) DO UPDATE SET target_options_json=excluded.target_options_json",
            (job_id, json.dumps(options or {}, allow_nan=False)),
        )

    def get_job_options(self, job_id: str) -> dict[str, Any]:
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT target_options_json FROM job_options WHERE job_id=?", (job_id,)
            ).fetchone()
            if not row or not row["target_options_json"]:
                return {}
            try:
                parsed = json.loads(row["target_options_json"])
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                return {}

    def reassign_job(
        self,
        job_id: str,
        *,
        provider_id: str | None = None,
        storage_id: str | None = None,
        limits_json: str | None = None,
        target_options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self.write() as db:
            row = self.row(db, job_id)
            if State(row["state"]) != State.QUEUED:
                raise ValueError("Only QUEUED jobs can be reassigned to another provider or storage target")
            changes: dict[str, Any] = {"updated_at": time.time()}
            if provider_id is not None:
                changes["provider_id"] = provider_id
            if storage_id is not None:
                changes["storage_id"] = storage_id
            if limits_json is not None:
                changes["limits_json"] = limits_json
            self.update(db, job_id, **changes)
            if target_options is not None:
                self.set_job_options(db, job_id, target_options)
            self.event(
                db,
                job_id,
                "reassigned",
                {
                    "provider_id": provider_id or row["provider_id"],
                    "storage_id": storage_id or row["storage_id"],
                },
            )
            return self.row(db, job_id)

    def list_remote_instances(self) -> list[dict]:
        with closing(self._connect()) as db:
            return [
                dict(r)
                for r in db.execute("SELECT * FROM remote_instances ORDER BY last_seen_at DESC")
            ]

    def upsert_remote_instance(
        self,
        provider_id: str,
        instance_id: str,
        job_id: str,
        status: str,
        *,
        teardown_verified_at: float | None = None,
    ) -> None:
        now = time.time()
        with self.write() as db:
            db.execute(
                "INSERT INTO remote_instances("
                "provider_id, instance_id, job_id, status, last_seen_at, teardown_verified_at"
                ") VALUES(?,?,?,?,?,?) "
                "ON CONFLICT(provider_id, instance_id) DO UPDATE SET "
                "status=excluded.status, last_seen_at=excluded.last_seen_at, "
                "teardown_verified_at=COALESCE(excluded.teardown_verified_at, remote_instances.teardown_verified_at)",
                (provider_id, str(instance_id), job_id, status, now, teardown_verified_at),
            )

    def mark_remote_instance_verified(
        self, provider_id: str, instance_id: str, status: str = "destroyed"
    ) -> None:
        now = time.time()
        with self.write() as db:
            db.execute(
                "UPDATE remote_instances SET status=?, last_seen_at=?, teardown_verified_at=? "
                "WHERE provider_id=? AND instance_id=?",
                (status, now, now, provider_id, str(instance_id)),
            )

    def delete_job(self, job_id: str) -> bool:
        """Delete a single terminal job and its events/options/instance rows."""
        with self.write() as db:
            row = db.execute("SELECT state FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                return False
            if State(row["state"]) not in TERMINAL:
                raise ValueError("Only completed, failed, cancelled, or preempted jobs can be removed")
            # Clear dependency references from other rows so FK checks stay clean.
            db.execute("UPDATE jobs SET depends_on=NULL WHERE depends_on=?", (job_id,))
            db.execute("UPDATE jobs SET resumed_from=NULL WHERE resumed_from=?", (job_id,))
            db.execute("DELETE FROM job_events WHERE job_id=?", (job_id,))
            db.execute("DELETE FROM job_options WHERE job_id=?", (job_id,))
            db.execute("DELETE FROM remote_instances WHERE job_id=?", (job_id,))
            cur = db.execute("DELETE FROM jobs WHERE id=?", (job_id,))
            return cur.rowcount > 0

    def prune_jobs(
        self,
        states: tuple[str, ...] = ("CANCELLED", "FAILED"),
        project: Path | None = None,
    ) -> int:
        """Remove old terminal jobs matching the given states."""
        allowed = {s.upper() for s in states} & {st.value for st in TERMINAL}
        if not allowed:
            return 0
        placeholders = ",".join("?" for _ in allowed)
        params: list[Any] = list(allowed)
        where = f"state IN ({placeholders})"
        if project is not None:
            where += " AND project=?"
            params.append(str(project.resolve()))
        with self.write() as db:
            ids = [r[0] for r in db.execute(f"SELECT id FROM jobs WHERE {where}", params).fetchall()]
            if not ids:
                return 0
            for jid in ids:
                db.execute("UPDATE jobs SET depends_on=NULL WHERE depends_on=?", (jid,))
                db.execute("UPDATE jobs SET resumed_from=NULL WHERE resumed_from=?", (jid,))
                db.execute("DELETE FROM job_events WHERE job_id=?", (jid,))
                db.execute("DELETE FROM job_options WHERE job_id=?", (jid,))
                db.execute("DELETE FROM remote_instances WHERE job_id=?", (jid,))
                db.execute("DELETE FROM jobs WHERE id=?", (jid,))
            return len(ids)

    def max_event_seq(self) -> int:
        with closing(self._connect()) as db:
            return int(db.execute("SELECT COALESCE(MAX(seq), 0) FROM job_events").fetchone()[0])

    def events_since(self, after: int = 0, limit: int = 200) -> list[dict]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT * FROM job_events WHERE seq>? ORDER BY seq LIMIT ?",
                (after, limit),
            )
            return [{**dict(r), "payload": json.loads(r["payload"])} for r in rows]

    def events(self, job_id, after=0, limit=500):
        with closing(self._connect()) as db:
            self.row(db, job_id)
            rows = db.execute(
                "SELECT * FROM job_events WHERE job_id=? AND seq>? ORDER BY seq LIMIT ?",
                (job_id, after, limit),
            )
            return [{**dict(r), "payload": json.loads(r["payload"])} for r in rows]

    def set_limit(self, provider_id: str, maximum: int):
        if not isinstance(maximum, int) or maximum < 1:
            raise ValueError("Concurrency must be a positive integer")
        with self.write() as db:
            if not db.execute("UPDATE providers SET max_concurrent=? WHERE id=?", (maximum, provider_id)).rowcount:
                raise ValueError("Unknown provider")

    def transition(self, db, job_id, target: State, **changes):
        row = self.row(db, job_id)
        current = State(row["state"])
        if target not in TRANSITIONS.get(current, set()):
            raise ValueError(f"Illegal queue transition {current} -> {target}")
        if target in TERMINAL:
            changes.update(finished_at=time.time(), outcome=target)
        changes.update(state=target, updated_at=time.time())
        self.update(db, job_id, **changes)
        self.event(db, job_id, "state", {"state": target, "from": current, "error": changes.get("error")})

    @staticmethod
    def update(db, job_id, **changes):
        # Column names are fixed by the scheduler. All data is bound separately.
        columns = ", ".join(f"{key}=?" for key in changes)
        db.execute(f"UPDATE jobs SET {columns} WHERE id=?", (*changes.values(), job_id))

    def admit(self):
        """Reserve provider slots in FIFO order across projects, under one write lock."""
        with self.write() as db:
            queued = db.execute(
                "SELECT id,provider_id,depends_on FROM jobs WHERE state='QUEUED' ORDER BY created_at,rowid"
            ).fetchall()
            for row in queued:
                if row["depends_on"]:
                    parent = self.row(db, row["depends_on"])
                    if parent["state"] != State.COMPLETED:
                        if parent["state"] in TERMINAL:
                            self.transition(
                                db,
                                row["id"],
                                State.CANCELLED,
                                error=f"Dependency {parent['id']} ended {parent['state']}",
                            )
                        continue
                provider = row["provider_id"]
                busy = db.execute(
                    f"SELECT COUNT(*) FROM jobs WHERE provider_id=? AND {ACTIVE_SQL}", (provider,)
                ).fetchone()[0]
                maximum = db.execute(
                    "SELECT max_concurrent FROM providers WHERE id=?", (provider,)
                ).fetchone()[0]
                if busy < maximum:
                    now = time.time()
                    self.transition(db, row["id"], State.PROVISIONING, started_at=now, last_progress_at=now)

    def active_ids(self):
        with closing(self._connect()) as db:
            return [r[0] for r in db.execute(f"SELECT id FROM jobs WHERE {ACTIVE_SQL}")]

    def claim(self, job_id):
        """Keep provider calls outside transactions. A dead scheduler loses its lease."""
        with self.write() as db:
            row = self.row(db, job_id)
            if row["state"] in TERMINAL or row["state"] == State.QUEUED or (row["lease_until"] or 0) > time.time():
                return None
            row["lease"] = uuid.uuid4().hex
            self.update(db, job_id, lease=row["lease"], lease_until=time.time() + 30)
            return row

    def cancel(self, job_id, *, force: bool = False):
        with self.write() as db:
            row = self.row(db, job_id)
            if row["state"] == State.QUEUED:
                self.transition(db, job_id, State.CANCELLED)
            elif row["state"] in (State.PROVISIONING, State.SYNCING_IN, State.RUNNING):
                if not row["cancel_requested_at"]:
                    self.update(db, job_id, cancel_requested_at=time.time())
                    self.event(db, job_id, "cancel_requested", {})
                if force:
                    self.event(db, job_id, "force_cancel_requested", {})
            elif force and row["state"] in (State.SYNCING_OUT, State.TEARDOWN):
                updates: dict[str, Any] = {}
                if not row["cancel_requested_at"]:
                    updates["cancel_requested_at"] = time.time()
                if row["state"] == State.TEARDOWN and row["lease"] is None:
                    updates["lease_until"] = None
                if updates:
                    self.update(db, job_id, **updates)
                self.event(db, job_id, "force_cancel_requested", {})
            return self.row(db, job_id)
