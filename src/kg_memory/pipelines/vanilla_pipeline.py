"""System A - vanilla LLM without external memory.

``vanilla_context: recent_window`` gives the reader the most recent history
that fits a fixed token budget - by default the reader's own native input
(512 sub-word tokens for DistilBERT, minus room for the question) - so older
information is simply lost, as in a model without external memory.  ``none``
is the closed-book variant.  Tokens are counted with the reader's tokenizer
when it exposes ``count_tokens``; otherwise approximated from word counts.
"""

from __future__ import annotations

import time

from kg_memory.core.schemas import MemoryItem, PipelineOutput, QAExample, RetrievalStats, RetrievedEvidence
from kg_memory.pipelines.base import MemoryPipeline
from kg_memory.retrieval.vector_retriever import format_item

TOKENS_PER_WORD = 1.3  # rough English sub-word ratio, used only for the window budget


class VanillaPipeline(MemoryPipeline):
    def __init__(self, config, reader) -> None:  # type: ignore[no-untyped-def]
        super().__init__(config, reader)
        self.history: list[MemoryItem] = []

    def _ingest(self, items: list[MemoryItem]) -> None:
        self.history.extend(items)

    def reset(self) -> None:
        self.history = []

    def _window(self) -> list[MemoryItem]:
        if self.config.retrieval.vanilla_context == "none":
            return []
        budget = self.config.retrieval.vanilla_window_tokens
        window: list[MemoryItem] = []
        used = 0.0
        counter = getattr(self.reader, "count_tokens", None)
        for item in reversed(self.history):
            text = f"[00] {format_item(item)}"
            cost = counter(text) if counter else len(text.split()) * TOKENS_PER_WORD
            if used + cost > budget and window:
                break
            window.append(item)
            used += cost
        return window  # most recent first

    def answer(self, question: QAExample) -> PipelineOutput:
        start = time.perf_counter()
        window = self._window()
        chronological = list(reversed(window))
        evidence = [
            RetrievedEvidence(
                evidence_id=i.item_id,
                text=format_item(i),
                score=1.0,
                source_item_ids=[i.item_id],
                timestamp=i.timestamp,
            )
            for i in chronological
        ]
        out = PipelineOutput(
            answer="",
            evidence=evidence,
            ranked_item_ids=[i.item_id for i in window],
            stats=RetrievalStats(n_retrieved=len(evidence)),
        )
        return self._read(question, out, start)

    def memory_stats(self) -> dict[str, int]:
        return {"items": len(self.history)}
