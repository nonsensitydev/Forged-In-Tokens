"""Private dataset storage. Only explicit publish commands write to a provider."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from fit.core.lineage import sha256
from fit.hybrid.prepare import atomic
from fit.hybrid.stream import Stream


def address(uri):
    if not re.fullmatch(r"(gs|hf|sb)://[A-Za-z0-9][\w.-]*(?:/[A-Za-z0-9][\w.-]*)+", uri, re.ASCII):
        raise ValueError(
            "Use gs://bucket/prefix, hf://owner/dataset[/prefix] or sb://projectref/bucket[/prefix] without credentials"
        )
    scheme, parts = uri.split("://")
    components = parts.split("/")
    n = 1 if scheme == "gs" else 2
    return scheme, "/".join(components[:n]), "/".join(components[n:])


class Store:
    def __init__(self, uri, token=None):
        self.kind, repo, self.prefix = address(uri)
        self.repo = repo
        self.previous = None
        self.generation = 0
        if self.kind == "sb":
            from fit.hybrid.supabase import Supabase

            self.sb = Supabase(repo, token or os.environ["SUPABASE_KEY"])
        elif self.kind == "gs":
            from google.cloud import storage
            from google.oauth2.credentials import Credentials

            client = (
                storage.Client(project="fit", credentials=Credentials(token))
                if token
                else storage.Client()
            )
            self.bucket = client.get_bucket(repo)
            if self.bucket.iam_configuration.public_access_prevention != "enforced":
                raise ValueError("Enable bucket-level public access prevention before using FIT")
        else:
            from huggingface_hub import HfApi

            self.token = token or os.environ["HF_TOKEN"]
            self.api = HfApi(endpoint="https://huggingface.co", token=self.token)
            if not self.api.dataset_info(repo).private:
                raise ValueError("A private Hugging Face dataset is required")

    def key(self, name):
        return "/".join(filter(None, [self.prefix, name]))

    def exists(self, name):
        if self.kind == "sb":
            return self.sb.exists(self.key(name))
        if self.kind == "gs":
            return self.bucket.blob(self.key(name)).exists()
        return self.api.file_exists(self.repo, self.key(name), repo_type="dataset")

    def read(self, name, path, expected=None):
        temp = path.with_suffix(path.suffix + ".partial")
        if self.kind == "sb":
            self.sb.read(self.key(name), temp)
        elif self.kind == "gs":
            obj = self.bucket.get_blob(self.key(name))
            if obj is None:
                raise FileNotFoundError(name)
            obj.download_to_filename(str(temp), if_generation_match=obj.generation, checksum="auto")
            if name == "run/latest.json":
                self.generation = obj.generation
        else:
            import httpx

            url = f"https://huggingface.co/datasets/{self.repo}/resolve/main/{self.key(name)}"
            with httpx.stream(
                "GET",
                url,
                headers={"Authorization": f"Bearer {self.token}"},
                follow_redirects=True,
                timeout=120,
            ) as response:
                response.raise_for_status()
                with temp.open("wb") as f:
                    for chunk in response.iter_bytes(2**20):
                        f.write(chunk)
        if expected and sha256(temp) != expected:
            raise ValueError(f"Invalid checksum for {name}")
        temp.replace(path)

    def put(self, name, path, *, create=False):
        if self.kind == "sb":
            return self.sb.put(self.key(name), path, create)
        if self.kind == "gs":
            obj = self.bucket.blob(self.key(name), chunk_size=16 * 1024**2)
            generation = 0 if create else self.generation if name == "run/latest.json" else None
            obj.upload_from_filename(str(path), if_generation_match=generation, checksum="auto")
            if name == "run/latest.json":
                self.generation = obj.generation
        else:
            self.api.upload_file(
                repo_id=self.repo,
                repo_type="dataset",
                path_in_repo=self.key(name),
                path_or_fileobj=str(path),
                commit_message=f"FIT {name}",
            )

    def upload(self, data):
        inventory = data / "manifest.json"
        manifest = json.loads(inventory.read_bytes())
        tok = data / "tokenizer.json"
        if sha256(tok) != manifest["tokenizer_sha256"]:
            raise ValueError("Wrong tokenizer")
        stream = Stream(data)
        stream.close()
        if self.exists("data/manifest.json"):
            with TemporaryDirectory() as tmp:
                self.read("data/manifest.json", Path(tmp) / "manifest.json", sha256(inventory))
            return
        # Content addresses make an upload restartable even before the manifest exists.
        for item in manifest["shards"]["train"]:
            file = data / item["file"]
            if (
                file.is_symlink()
                or not re.fullmatch(r"train-\d{5}\.bin", file.name)
                or sha256(file) != item["sha256"]
            ):
                raise ValueError("Invalid shard name or checksum")
            key = f"data/{item['sha256']}.bin"
            if not self.exists(key):
                self.put(key, file, create=True)
        name = f"data/{sha256(tok)}.json"
        if not self.exists(name):
            self.put(name, tok, create=True)
        self.put("data/manifest.json", inventory, create=True)

    def fetch(self, spec, path):
        self.read(f"data/{spec['sha256']}.bin", path, spec["sha256"])

    def bootstrap(self, data, folder, resume):
        data.mkdir(parents=True, exist_ok=True)
        manifest = data / "manifest.json"
        self.read("data/manifest.json", manifest, sha256(manifest) if manifest.exists() else None)
        digest = json.loads(manifest.read_bytes())["tokenizer_sha256"]
        if not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError("Invalid tokenizer hash")
        self.read(f"data/{digest}.json", data / "tokenizer.json", digest)
        if not self.exists("run/latest.json"):
            return
        if not resume:
            raise ValueError("Run already exists. Use --resume")
        pointer = folder / "remote.json"
        self.read("run/latest.json", pointer)
        ref = json.loads(pointer.read_bytes())
        if not re.fullmatch(r"state-\d{8,12}\.pt", ref["file"]) or ref["slot"] not in (0, 1):
            raise ValueError("Unsafe remote checkpoint")
        dest = folder / ref["file"]
        if not dest.exists() or sha256(dest) != ref["sha256"]:
            self.read(f"run/slot-{ref['slot']}.pt", dest, ref["sha256"])
        atomic(folder / "latest.json", ref)
        self.previous = ref["slot"]

    def publish(self, folder, ref):
        slot = 1 if self.previous == 0 else 0
        self.put(f"run/slot-{slot}.pt", folder / ref["file"])
        atomic(folder / "remote.json", dict(ref, slot=slot))
        self.put("run/latest.json", folder / "remote.json")
        self.previous = slot

    def export(self, folder):
        sums = {}
        for name in (
            "config.resolved.yaml",
            "tokenizer.json",
            "trainer_state.json",
            "model.safetensors",
        ):
            path = folder / name
            sums[name] = sha256(path)
            self.put(f"export/{name}", path)
        atomic(folder / "checksums.json", sums)
        self.put("export/checksums.json", folder / "checksums.json")

    def pull(self, folder):
        folder.mkdir(exist_ok=True, parents=True)
        self.read("export/checksums.json", folder / "checksums.json")
        sums = json.loads((folder / "checksums.json").read_bytes())
        for name in (
            "config.resolved.yaml",
            "tokenizer.json",
            "trainer_state.json",
            "model.safetensors",
        ):
            self.read(f"export/{name}", folder / name, sums[name])


def verify(root):
    gate = json.loads((root / "smoke/gate.json").read_bytes())
    replay = json.loads((root / "smoke/replay.json").read_bytes())
    plan = json.loads((root / "smoke/plan.json").read_bytes())
    pilot = json.loads((root / "pilot/manifest.json").read_bytes())
    manifest = json.loads((root / "bulk/manifest.json").read_bytes())
    if not (
        gate["passed"]
        and gate["replay"]
        and replay["matched"]
        and replay["cursor"]["manifest"] == plan["data"]
        and gate["tokens"] >= 50_000_000
        and manifest["tokens"]["train"] >= 15_000_000_000
        and manifest["tokens"]["cooldown"] >= 1_000_000_000
        and manifest["tokens"]["val"] > 0
        and plan["data"] == sha256(root / "pilot/manifest.json")
        and pilot["complete"]
        and pilot["tokenizer_sha256"] == manifest["tokenizer_sha256"]
        and manifest["complete"]
    ):
        raise ValueError("Requires successful local packing and RTX smoke test")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["upload", "download"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--storage", required=True)
    a = p.parse_args()
    from fit.hybrid.activity import track

    with track(a.root / ("bulk" if a.action == "upload" else "base"), a.action):
        if a.action == "upload":
            verify(a.root)
            Store(a.storage).upload(a.root / "bulk")
        else:
            Store(a.storage).pull(a.root / "base")
