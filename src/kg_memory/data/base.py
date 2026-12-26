"""Dataset adapter interface: every benchmark is exposed as a list of :class:`Episode`."""

from __future__ import annotations

import json
import random
from abc import ABC, abstractmethod
from pathlib import Path

from kg_memory.core.config import PROJECT_ROOT
from kg_memory.core.exceptions import DatasetUnavailable
from kg_memory.core.schemas import Episode

DATA_DIR = PROJECT_ROOT / "data"


def stratified_sample(episodes: list[Episode], n: int, seed: int = 0) -> list[Episode]:
    """A reproducible subset of ``n`` episodes, spread as evenly as possible over question categories.

    Episodes are grouped by the category of their first question. Each group gets ``n // groups``
    episodes; the remainder goes to groups drawn with the same seed. File order is kept, so the
    subset does not depend on how the groups were visited.
    """
    if n >= len(episodes):
        return list(episodes)
    groups: dict[str, list[int]] = {}
    for i, ep in enumerate(episodes):
        key = ep.questions[0].category if ep.questions else ""
        groups.setdefault(key or "", []).append(i)
    rng = random.Random(seed)
    keys = sorted(groups)
    quota = dict.fromkeys(keys, n // len(keys))
    for key in rng.sample(keys, n % len(keys)):
        quota[key] += 1
    chosen: list[int] = []
    for key in keys:
        idx = groups[key]
        chosen += rng.sample(idx, min(quota[key], len(idx)))
    return [episodes[i] for i in sorted(chosen)]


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
