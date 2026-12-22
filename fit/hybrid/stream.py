"""Static windows and content-bound cursor, independent of worker count and prefetch."""

import json
import re
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from fit.core.lineage import sha256


@dataclass(frozen=True)
class Cursor:
    manifest: str
    split: str
    tokens: int
    shard: int
    offset: int


class Stream:
    def __init__(self, directory, split="train", fetch=None):
        self.root = Path(directory)
        file = self.root / "manifest.json"
        m = json.loads(file.read_bytes())
        self.digest = sha256(file)
        self.width = m["seq_len"]
        self.split = split
        self.parts = m["shards"][split]
        self.fetch = fetch
        self.downloads = set()
        self.starts = [0]
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.active = -1
        self.array = None
        if m["format"] != "fit.thai.v1" or m["dtype"] != "<u2" or not self.parts:
            raise ValueError("Missing or invalid split")
        for part in self.parts:
            if (
                part["tokens"] <= 0
                or part["tokens"] % self.width
                or not re.fullmatch(re.escape(split) + r"-\d{5}\.bin", part["file"])
                or not re.fullmatch("[0-9a-f]{64}", part["sha256"])
            ):
                raise ValueError("Invalid shard")
            self.starts.append(self.starts[-1] + part["tokens"])
        if self.starts[-1] != m["tokens"][split]:
            raise ValueError("Invalid inventory")
        self.size = self.starts[-1]
        self.pos = 0

    def cursor(self):
        i = bisect_right(self.starts, self.pos) - 1
        return asdict(Cursor(self.digest, self.split, self.pos, i, self.pos - self.starts[i]))

    def restore(self, state):
        pos = state["tokens"]
        if pos < 0 or pos > self.size or pos % self.width:
            raise ValueError("Unaligned data cursor")
        old = self.pos
        self.pos = pos
        if self.cursor() != state:
            self.pos = old
            raise ValueError("Split, offset or manifest changed")

    def _path(self, i):
        spec = self.parts[i]
        p = self.root / spec["file"]
        if not p.exists() and self.fetch:
            self.fetch(spec, p)
            self.downloads.add(p)
        if p.stat().st_size != 2 * (spec["tokens"] + 1) or sha256(p) != spec["sha256"]:
            raise ValueError(f"Corrupt shard {p.name}")
        return p

    def next(self, batch):
        if batch < 1 or self.pos + batch * self.width > self.size:
            raise StopIteration
        buf = np.empty((batch, self.width + 1), dtype=np.int64)
        for row in buf:
            i = bisect_right(self.starts, self.pos) - 1
            if i != self.active:
                p = (
                    self.future[1].result()
                    if self.future and self.future[0] == i
                    else self._path(i)
                )
                self.array = np.memmap(p, dtype="<u2", mode="r")
                self.active = i
                self.future = (
                    (i + 1, self.pool.submit(self._path, i + 1))
                    if i + 1 < len(self.parts)
                    else None
                )
                if self.fetch and i >= 2:
                    old = self.root / self.parts[i - 2]["file"]
                    if old in self.downloads:
                        old.unlink(missing_ok=True)
                        self.downloads.discard(old)
            a = self.pos - self.starts[i]
            row[:] = self.array[a : a + self.width + 1]
            self.pos += self.width
        return buf

    def close(self):
        self.array = None
        self.pool.shutdown(wait=True)


def lr_at(tokens, warmup, peak, *, decay_start=None, decay_length=0, end_ratio=0.1):
    """Use tokens at the end of the pending update. No decay until explicitly switched."""
    if tokens < 0 or warmup < 0 or peak <= 0 or not 0 <= end_ratio <= 1:
        raise ValueError("Invalid schedule")
    if decay_start is not None and (decay_length <= 0 or decay_start < warmup):
        raise ValueError("Decay requires a completed warmup and positive duration")
    if warmup and tokens < warmup:
        return peak * tokens / warmup
    if decay_start is None or tokens <= decay_start:
        return peak
    fraction = min(1.0, (tokens - decay_start) / decay_length)
    return peak * (1 - (1 - end_ratio) * fraction)
