"""Shared fixtures.  Unit tests use spaCy (small, local) but no neural retrieval/reader models."""

from __future__ import annotations

import zlib
from datetime import datetime, timedelta

import numpy as np
import pytest

from kg_memory.core.config import MemoryConfig
from kg_memory.core.schemas import MemoryItem
from kg_memory.extraction.fact_extractor import FactExtractor
from kg_memory.memory.memory_manager import MemoryManager

T0 = datetime(2023, 1, 1, 9, 0)


def item(i: int, text: str, days: float = 0, source: str = "user", speaker: str | None = None) -> MemoryItem:
    return MemoryItem(item_id=f"m{i}", text=text, timestamp=T0 + timedelta(days=days), source=source, speaker=speaker)


@pytest.fixture(scope="session")
def extractor() -> FactExtractor:
    return FactExtractor(mode="pattern")


@pytest.fixture
def make_memory(extractor):  # type: ignore[no-untyped-def]
    def _make(**flags) -> MemoryManager:  # type: ignore[no-untyped-def]
        return MemoryManager(MemoryConfig(**flags), extractor=extractor)

    return _make


class HashEmbedder:
    """Deterministic bag-of-words embedder: lets retrieval code run without model downloads."""

    dim = 64
    n_encoded = 0

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in text.lower().replace(".", " ").replace("?", " ").split():
                out[row, zlib.crc32(tok.encode()) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


@pytest.fixture
def hash_embedder() -> HashEmbedder:
    return HashEmbedder()
