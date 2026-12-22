"""Download pinned public Thai sources, verify LFS digests, and retain their cards."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx

SOURCES = {
    "wangchan": ("airesearch/WangchanThaiInstruct", "9099b833a1b6b9d471d7e6f4abb22bf88f318bd4"),
    "multiturn": (
        "ThaiSyntheticQA/WangchanThaiInstruct_Multi-turn_Conversation_Dataset",
        "ad84ff16de8f194d2bf9957c980c8b1a390ee2a6",
    ),
    "han": ("pythainlp/han-instruction-dataset", "ea40752aab410c8884f780f5b4da205ef3f28891"),
    "oasst": ("pythainlp/oasst2_thai_top1_chat_format", "62bdebd5e3002e630aadd7ad3c0735427cc1ac2c"),
}


def download(dest: Path, name: str):
    repo, rev = SOURCES[name]
    url = f"https://huggingface.co/datasets/{repo}"
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        response = (
            client.get(f"https://huggingface.co/api/datasets/{repo}/revision/{rev}?blobs=true")
            .raise_for_status()
            .json()
        )
        record = {
            "repo": repo,
            "url": url,
            "revision": rev,
            "license": response["cardData"]["license"],
            "files": [],
        }
        for entry in response["siblings"]:
            path = entry["rfilename"]
            if path != "README.md" and not path.endswith(".jsonl") and not path.startswith("data/"):
                continue
            target = dest / "sources" / name / Path(path).name
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = entry.get("lfs", {}).get("sha256")
            if not target.exists():
                with NamedTemporaryFile(dir=target.parent, delete=False) as f:
                    tmp = Path(f.name)
                try:
                    with (
                        client.stream("GET", f"{url}/resolve/{rev}/{path}") as r,
                        tmp.open("wb") as f,
                    ):
                        r.raise_for_status()
                        for block in r.iter_bytes(chunk_size=262144):
                            f.write(block)
                    verify(tmp, entry["size"], digest)
                    tmp.rename(target)
                finally:
                    tmp.unlink(missing_ok=True)
            sha = verify(target, entry["size"], digest)
            print(name, target.name, entry["size"], sha, flush=True)
            record["files"].append({"path": path, "bytes": entry["size"], "sha256": sha})
    return record


def verify(path: Path, size: int, expected: str | None):
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if path.stat().st_size != size or (expected and sha != expected):
        raise ValueError(f"Integrity check failed for {path}")
    return sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    dest = parser.parse_args().dest
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = dict(
            zip(SOURCES, pool.map(lambda name: download(dest, name), SOURCES), strict=True)
        )
    (dest / "sources.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
