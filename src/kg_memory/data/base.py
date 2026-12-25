"""Dataset adapter interface: every benchmark is exposed as a list of :class:`Episode`."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

from kg_memory.core.config import PROJECT_ROOT
from kg_memory.core.exceptions import DatasetUnavailable
from kg_memory.core.schemas import Episode

DATA_DIR = PROJECT_ROOT / "data"


class DatasetAdapter(ABC):
    name: str = "dataset"

    @abstractmethod
    def load(self, split: str = "test", limit: int | None = None) -> list[Episode]: ...


def save_episodes(episodes: list[Episode], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for ep in episodes:
            fh.write(ep.model_dump_json() + "\n")


def load_episodes(path: Path, limit: int | None = None) -> list[Episode]:
    if not path.exists():
        raise DatasetUnavailable(f"{path} not found - run `uv run python scripts/prepare_data.py` first")
    episodes = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                episodes.append(Episode.model_validate(json.loads(line)))
            if limit is not None and len(episodes) >= limit:
                break
    return episodes


class ProcessedAdapter(DatasetAdapter):
    """Reads ``data/processed/<name>_<split>.jsonl`` written by ``scripts/prepare_data.py``."""

    def __init__(self, name: str) -> None:
        self.name = name

    def load(self, split: str = "test", limit: int | None = None) -> list[Episode]:
        return load_episodes(DATA_DIR / "processed" / f"{self.name}_{split}.jsonl", limit)
