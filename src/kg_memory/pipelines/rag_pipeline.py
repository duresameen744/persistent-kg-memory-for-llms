"""System B - conventional RAG: chunk, embed, store in Qdrant, retrieve top-k, read."""

from __future__ import annotations

import time

from kg_memory.core.schemas import MemoryItem, PipelineOutput, QAExample, RetrievalStats, RetrievedEvidence
from kg_memory.pipelines.base import MemoryPipeline
from kg_memory.retrieval.vector_retriever import Embedder, VectorRetriever, chunk_items

RANK_DEPTH = 20  # items ranked for retrieval metrics; only top_k reach the reader


class RAGPipeline(MemoryPipeline):
    def __init__(self, config, reader, embedder: Embedder | None = None) -> None:  # type: ignore[no-untyped-def]
        super().__init__(config, reader)
        emb = config.embedding
        self.embedder = embedder or Embedder(emb.model, emb.device, emb.batch_size)
        self.vector = VectorRetriever(self.embedder)

    def _ingest(self, items: list[MemoryItem]) -> None:
        r = self.config.retrieval
        self.vector.add(chunk_items(items, r.chunk_mode, r.chunk_tokens, r.chunk_overlap))

    def reset(self) -> None:
        self.vector.reset()

    def answer(self, question: QAExample) -> PipelineOutput:
        start = time.perf_counter()
        top_k = self.config.retrieval.top_k
        hits = self.vector.search(question.question, top_k=max(top_k, RANK_DEPTH))
        retrieval_latency = time.perf_counter() - start
        ranked: list[str] = []
        for chunk, _score in hits:
            ranked.extend(i for i in chunk.item_ids if i not in ranked)
        evidence = [
            RetrievedEvidence(evidence_id=c.chunk_id, text=c.text, score=s, source_item_ids=c.item_ids)
            for c, s in hits[:top_k]
        ]
        out = PipelineOutput(
            answer="",
            evidence=evidence,
            ranked_item_ids=ranked,
            stats=RetrievalStats(retrieval_latency_s=retrieval_latency, n_retrieved=len(evidence), n_retrieval_ops=1),
        )
        return self._read(question, out, start)

    def memory_stats(self) -> dict[str, int]:
        return {"chunks": len(self.vector)}
