"""Stream elements shared by data plugins. Stable document IDs follow the data into shards."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Document:
    id: str
    text: str
    source: str = "default"
    lang: str = "other"
    confidence: float = 0.0


@dataclass(frozen=True, slots=True)
class TokenDocument:
    id: str
    ids: list[int]
    source: str = "default"
    lang: str = "other"
