"""Commit a PEFT adapter to private FIT dataset storage, then verify downloaded bytes."""
import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, hf_hub_download

from fit.orchestration.queue import JobQueue
from fit.orchestration.storage_sync import HFHubStorage


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("database", type=Path)
    p.add_argument("target")
    p.add_argument("adapter", type=Path)
    args = p.parse_args()
    storage = JobQueue(args.database).storage[args.target]
    if not isinstance(storage, HFHubStorage):
        p.error("Choose a Hugging Face storage target")
    api = storage._get_api()
    repo = storage.repo_id
    info = api.dataset_info(repo)
    if not info.private:
        p.error("Choose a private dataset")
    folder = args.adapter.resolve(strict=True)
    files = [folder / name for name in ("adapter_config.json", "adapter_model.safetensors")]
    config = json.loads(files[0].read_text(encoding="utf8"))
    if Path(config["base_model_name_or_path"]).is_absolute():
        p.error("Set the adapter's public base repository before backup")
    hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    prefix = storage._remote_key("fit/adapters/" + folder.name + "/" + hashes[files[1].name][:16])
    manifest = json.dumps(hashes, indent=2).encode()
    additions = [CommitOperationAdd(path_in_repo=f"{prefix}/{f.name}", path_or_fileobj=f) for f in files]
    additions.append(CommitOperationAdd(path_in_repo=f"{prefix}/sha256.json", path_or_fileobj=manifest))
    existing = {item.rfilename for item in info.siblings}
    revision = info.sha
    if not any(op.path_in_repo in existing for op in additions):
        revision = api.create_commit(repo_id=repo, repo_type="dataset", parent_commit=info.sha,
                                     operations=additions, commit_message="Save verified FIT adapter").oid
    for name, expected in {**hashes, "sha256.json": hashlib.sha256(manifest).hexdigest()}.items():
        f = hf_hub_download(repo_id=repo, repo_type="dataset", revision=revision, filename=f"{prefix}/{name}",
                            token=storage._token(), force_download=True)
        if hashlib.sha256(Path(f).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Backup checksum mismatch: {name}")
    print(f"https://huggingface.co/datasets/{repo}/tree/{revision}/{prefix}")


if __name__ == "__main__":
    main()
