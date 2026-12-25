"""Dense retrieval baseline: Sentence-Transformers embeddings in a local Qdrant collection."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from kg_memory.core.schemas import MemoryItem

log = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _load_model(name: str, device: str):  # type: ignore[no-untyped-def]
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device=device)


class Embedder:
    """Thin, cached wrapper around a SentenceTransformer (unit-normalised vectors)."""

    def __init__(
        self, model: str = "sentence-transformers/all-MiniLM-L6-v2", device: str = "cpu", batch_size: int = 64
    ):
        self.model_name = model
        self.device = device
        self.batch_size = batch_size
        self.n_encoded = 0

    @property
    def model(self):  # type: ignore[no-untyped-def]
        return _load_model(self.model_name, self.device)

    @property
    def dim(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        self.n_encoded += len(texts)
        vecs = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


@dataclass
class Chunk:
    chunk_id: str
    text: str
    item_ids: list[str]


def format_item(item: MemoryItem) -> str:
    """Render an item with its date and speaker, as the RAG index and readers see it."""
    prefix = f"[{item.timestamp.date().isoformat()}] " if item.timestamp else ""
    speaker = f"{item.speaker}: " if item.speaker else ""
    return f"{prefix}{speaker}{item.text}"


def chunk_items(items: list[MemoryItem], mode: str = "item", chunk_tokens: int = 128, overlap: int = 32) -> list[Chunk]:
    """``item``: one chunk per memory item.  ``window``: sliding word windows across items."""
    if mode == "item":
        return [Chunk(f"c_{i.item_id}", format_item(i), [i.item_id]) for i in items]
    words: list[tuple[str, str]] = []
    for item in items:
        words.extend((w, item.item_id) for w in format_item(item).split())
    chunks: list[Chunk] = []
    step = max(1, chunk_tokens - overlap)
    for start in range(0, max(1, len(words)), step):
        window = words[start : start + chunk_tokens]
        if not window:
            break
        ids = list(dict.fromkeys(i for _, i in window))
        chunks.append(Chunk(f"c_w{start}", " ".join(w for w, _ in window), ids))
        if start + chunk_tokens >= len(words):
            break
    return chunks


class VectorRetriever:
    """Index chunks in an embedded (in-process) Qdrant collection and search by cosine."""

    def __init__(self, embedder: Embedder, location: str = ":memory:", collection: str | None = None) -> None:
        from qdrant_client import QdrantClient

        self.embedder = embedder
        self.client = QdrantClient(location=location)
        self.collection = collection or f"mem_{uuid.uuid4().hex[:8]}"
        self._chunks: dict[int, Chunk] = {}
        self._ready = False

    def _ensure(self) -> None:
        from qdrant_client.models import Distance, VectorParams

        if not self._ready:
            if self.client.collection_exists(self.collection):
                self.client.delete_collection(self.collection)
            self.client.create_collection(
                self.collection, vectors_config=VectorParams(size=self.embedder.dim, distance=Distance.COSINE)
            )
            self._ready = True

    def reset(self) -> None:
        if self._ready:
            self.client.delete_collection(self.collection)
        self._ready = False
        self._chunks.clear()

    def add(self, chunks: list[Chunk]) -> None:
        from qdrant_client.models import PointStruct

        if not chunks:
            return
        self._ensure()
        vecs = self.embedder.encode([c.text for c in chunks])
        start = len(self._chunks)
        points = []
        for offset, (chunk, vec) in enumerate(zip(chunks, vecs, strict=True)):
            pid = start + offset
            self._chunks[pid] = chunk
            points.append(PointStruct(id=pid, vector=vec.tolist(), payload={"chunk_id": chunk.chunk_id}))
        self.client.upsert(self.collection, points=points)

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        if not self._chunks:
            return []
        vec = self.embedder.encode([query])[0]
        hits = self.client.query_points(self.collection, query=vec.tolist(), limit=top_k).points
        return [(self._chunks[int(h.id)], float(h.score)) for h in hits]

    def __len__(self) -> int:
        return len(self._chunks)
