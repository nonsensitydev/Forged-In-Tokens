"""Content-addressed stage directories and verification independent of file timestamps."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import yaml

from fit.core.hardware import environment
from fit.core.storage_paths import resolve_storage_paths


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value: Any) -> bytes:
    return (
        json.dumps(
            value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
        )
        + "\n"
    ).encode()


def _git(root: Path) -> tuple[str | None, bytes]:
    def git(*args: str) -> bytes:
        return subprocess.run(
            ["git", *args], cwd=root, check=True, capture_output=True, timeout=30
        ).stdout

    try:
        commit = git("rev-parse", "--verify", "HEAD").decode().strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None, b""
    return commit, git("diff", "--binary", "--no-ext-diff", "HEAD", "--", ".")


def _code_digest(package: Path) -> str:
    # Also covers an installed wheel, an uncommitted checkout or a source archive.
    hashes = {
        p.relative_to(package).as_posix(): sha256(p)
        for p in package.rglob("*")
        if p.is_file() and p.suffix in {".py", ".yaml"}
    }
    return hashlib.sha256(canonical(hashes)).hexdigest()


def _files(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p != root / "manifest.json"
    }


@dataclass(frozen=True)
class Artifact:
    id: str
    path: Path
    stats: dict


def verify(path: Path, expected_id: str | None = None) -> dict:
    """Check every file, including added files, and upstream data referenced by the manifest."""
    manifest = path / "manifest.json"
    if sha256(manifest) != (expected_id or path.name):
        raise ValueError(f"Manifest digest mismatch: {manifest}")
    spec = json.loads(manifest.read_bytes())
    files = _files(path)
    if files != spec["outputs"]:
        changed = sorted(
            k
            for k in files.keys() | spec["outputs"].keys()
            if files.get(k) != spec["outputs"].get(k)
        )
        raise ValueError(f"Artifact files changed in {path}: {changed}")
    for key, digest in spec["inputs"].items():
        file = Path(key)
        if not file.is_absolute():
            file = path.parents[2] / file
        if sha256(file) != digest:
            raise ValueError(f"Input changed: {file}")
    return spec


def register_project(db: sqlite3.Connection, root: Path, config: dict) -> str:
    project_id = hashlib.sha256(os.fsencode(root.resolve())).hexdigest()
    with db:
        db.execute(
            """INSERT OR IGNORE INTO projects(id, name, root_path, created_at, metadata_json)
               VALUES(?, ?, ?, CURRENT_TIMESTAMP, ?)""",
            (
                project_id,
                config["project"]["name"],
                str(root.resolve()),
                canonical(config["presets"]).decode(),
            ),
        )
    return project_id


class Lineage:
    """Freeze one config and source fingerprint across an invocation of the data pipeline."""

    def __init__(self, root: Path, config: dict, db: sqlite3.Connection):
        self.root = root.resolve()
        self.default_artifacts_root = (self.root / "artifacts").resolve()
        self.artifacts_root = Path(
            resolve_storage_paths(self.root, config)["artifacts_dir"]
        ).resolve()
        self.project = register_project(db, root, config)
        self.db = db
        package = Path(__file__).resolve().parents[1]
        commit, patch = _git(package.parent)
        self.identity = {
            "model_preset": config["presets"]["model"],
            "language_preset": config["presets"]["language"],
            "git_commit": commit,
            "source_sha256": _code_digest(package),
        }
        self.sidecars = {
            "config.resolved.yaml": yaml.safe_dump(
                config, sort_keys=False, allow_unicode=True, width=120
            ).encode(),
            "env_versions.json": canonical(environment(config["experiment"]["device"])),
            "git_diff.patch": patch,
        }

    def publish(
        self,
        kind: str,
        build: Callable[[Path], dict],
        *,
        parents: Iterable[Artifact] = (),
        inputs: dict[str, str] | None = None,
    ) -> Artifact:
        """Build in private, atomically rename, then publish the manifest to SQLite."""
        folder = self.artifacts_root / kind
        folder.mkdir(parents=True, exist_ok=True)
        sources = dict(inputs or {})
        parent_ids = []
        same_default_root = self.artifacts_root == self.default_artifacts_root
        for parent in parents:
            spec = verify(parent.path, parent.id)
            parent_ids.append(parent.id)
            if same_default_root and parent.path.is_relative_to(self.root):
                relative = parent.path.relative_to(self.root)
                sources[(relative / "manifest.json").as_posix()] = parent.id
                for name, digest in spec["outputs"].items():
                    sources[(relative / name).as_posix()] = digest
            else:
                abs_parent = parent.path.resolve()
                sources[str((abs_parent / "manifest.json").resolve())] = parent.id
                for name, digest in spec["outputs"].items():
                    sources[str((abs_parent / name).resolve())] = digest
        with TemporaryDirectory(dir=folder, prefix=".stage-") as temp:
            stage = Path(temp) / "output"
            stage.mkdir()
            stats = build(stage)
            for name, data in self.sidecars.items():
                (stage / name).write_bytes(data)
            spec = {
                "format": 1,
                "kind": kind,
                **self.identity,
                "parents": parent_ids,
                "inputs": sources,
                "outputs": _files(stage),
                "stats": stats,
            }
            manifest = stage / "manifest.json"
            manifest.write_bytes(canonical(spec))
            digest = sha256(manifest)
            target = folder / digest
            try:
                stage.rename(target)
            except OSError:
                if not target.exists():
                    raise
                verify(target, digest)
        with self.db:
            self.db.execute(
                """INSERT OR IGNORE INTO artifacts
                   (id,project_id,kind,name,path,sha256,parent_ids_json,stats_json,created_at)
                   VALUES(?,?,?,?,?,?,?,?,CURRENT_TIMESTAMP)""",
                (
                    digest,
                    self.project,
                    kind,
                    f"{kind}-{digest[:12]}",
                    target.relative_to(self.root).as_posix()
                    if target.is_relative_to(self.root)
                    else str(target.resolve()),
                    digest,
                    canonical(parent_ids).decode(),
                    canonical(stats).decode(),
                ),
            )
        return Artifact(digest, target, stats)
