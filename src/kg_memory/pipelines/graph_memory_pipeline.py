"""System C - persistent Knowledge Graph Memory (basic or enhanced), optionally hybrid.

Answering a question:

1. temporal intent routing (enhanced only): current / history / when / as-of;
2. graph retrieval with the temporal view applied to candidate facts;
3. open contradictions touching the selected facts become reader notes;
4. context = verbalised facts (+ the highest-ranked source items);
5. optional hybrid mode fuses the graph item ranking with dense retrieval (RRF).
"""

from __future__ import annotations

import time

from kg_memory.core.predicates import predicates_in_question
from kg_memory.core.schemas import (
    ContradictionStatus,
    Fact,
    FactStatus,
    MemoryItem,
    PipelineOutput,
    QAExample,
    RetrievalStats,
    RetrievedEvidence,
)
from kg_memory.extraction.fact_extractor import FactExtractor
from kg_memory.graph.graph_retriever import GraphRetriever
from kg_memory.memory.memory_manager import MemoryManager
from kg_memory.memory.temporal_memory import TemporalIntent, TemporalMemory, classify_temporal_intent
from kg_memory.pipelines.base import MemoryPipeline
from kg_memory.retrieval.hybrid_retriever import reciprocal_rank_fusion
from kg_memory.retrieval.vector_retriever import Embedder, VectorRetriever, chunk_items, format_item

RANK_DEPTH = 20


class GraphMemoryPipeline(MemoryPipeline):
    def __init__(  # type: ignore[no-untyped-def]
        self,
        config,
        reader,
        embedder: Embedder | None = None,
        extractor: FactExtractor | None = None,
    ) -> None:
        super().__init__(config, reader)
        emb = config.embedding
        self.embedder = embedder or Embedder(emb.model, emb.device, emb.batch_size)
        mem = config.memory
        consolidation_embedder = self.embedder if mem.consolidation else None
        self.memory = MemoryManager(mem, extractor=extractor, embedder=consolidation_embedder)
        self.context_mode = config.retrieval.kg_context
        self.vector = VectorRetriever(self.embedder) if config.retrieval.hybrid else None
        self._retriever = self._make_retriever()

    def _make_retriever(self) -> GraphRetriever:
        r = self.config.retrieval
        return GraphRetriever(
            self.memory.store,  # type: ignore[arg-type]
            self.memory.entities,
            self.memory.extractor.entities,
            max_hops=r.max_hops,
            hop_decay=r.hop_decay,
            scoring=r.graph_scoring,
            ppr_alpha=r.ppr_alpha,
        )

    def _ingest(self, items: list[MemoryItem]) -> None:
        self.memory.add_many(items)
        if self.config.memory.consolidation:
            self.consolidation_report = self.memory.consolidate()
        if self.vector is not None:
            r = self.config.retrieval
            self.vector.add(chunk_items(items, r.chunk_mode, r.chunk_tokens, r.chunk_overlap))

    def reset(self) -> None:
        self.memory.reset()
        self._retriever = self._make_retriever()
        if self.vector is not None:
            self.vector.reset()

    # ----------------------------------------------------------------------------------
    def _fact_filter(self, intent: TemporalIntent, as_of):  # type: ignore[no-untyped-def]
        mem = self.config.memory
        if mem.temporal:
            return lambda facts: TemporalMemory.select(facts, intent, as_of)
        if mem.update_policy == "overwrite":
            return lambda facts: [f for f in facts if f.status != FactStatus.SUPERSEDED]
        return None

    def _conflict_notes(self, facts: list[Fact], question: str) -> list[str]:
        if not self.config.memory.contradiction:
            return []
        selected = {f.fact_id for f in facts}
        wanted = predicates_in_question(question)
        notes = []
        for record in self.memory.contradictions():
            if record.status != ContradictionStatus.OPEN or not selected.intersection(record.fact_ids):
                continue
            if wanted and record.predicate not in wanted:
                continue
            values = " vs. ".join(dict.fromkeys(record.values))
            notes.append(
                f"Conflicting information about {record.subject_name} ({record.predicate.replace('_', ' ')}): {values}."
            )
        return notes

    def _stale_items(self, facts: list[Fact], question: str) -> set[str]:
        """Items that only support a *superseded* value of the predicate the question asks about.

        The temporal view already removes superseded facts; without this their source items
        would still reach the reader and compete with the current value.  They are ranked
        last and kept out of the reader's context for current-value questions.
        """
        wanted = predicates_in_question(question)
        if not wanted:
            return set()
        keep = {p.item_id for f in facts for p in f.provenance}
        stale: set[str] = set()
        for f in facts:
            if f.predicate not in wanted:
                continue
            for old in self.memory.store.facts(subject_id=f.subject_id, predicate=f.predicate):
                if old.status == FactStatus.SUPERSEDED:
                    stale.update(p.item_id for p in old.provenance)
        return stale - keep

    def answer(self, question: QAExample) -> PipelineOutput:
        start = time.perf_counter()
        r, mem = self.config.retrieval, self.config.memory
        intent, explicit = (
            classify_temporal_intent(question.question) if mem.temporal else (TemporalIntent.CURRENT, None)
        )
        as_of = explicit or question.as_of
        result = self._retriever.retrieve(
            question.question,
            top_k=RANK_DEPTH,
            max_facts=r.max_facts,
            fact_filter=self._fact_filter(intent, as_of),
        )
        ranked = [item_id for item_id, _ in result.items]
        ops = 1
        if self.vector is not None:
            vec_ranked: list[str] = []
            for chunk, _s in self.vector.search(question.question, top_k=RANK_DEPTH):
                vec_ranked.extend(i for i in chunk.item_ids if i not in vec_ranked)
            ranked = [d for d, _ in reciprocal_rank_fusion([ranked, vec_ranked], k=r.rrf_k)][:RANK_DEPTH]
            ops += 1
        facts = [f for f, _ in result.facts]
        stale: set[str] = set()
        if mem.temporal and intent == TemporalIntent.CURRENT:
            stale = self._stale_items(facts, question.question)
            ranked = [i for i in ranked if i not in stale] + [i for i in ranked if i in stale]
        retrieval_latency = time.perf_counter() - start

        evidence: list[RetrievedEvidence] = []
        if self.context_mode in ("facts", "facts+docs"):
            for fact, score in result.facts:
                evidence.append(
                    RetrievedEvidence(
                        evidence_id=fact.fact_id,
                        text=fact.verbalize(temporal=mem.temporal),
                        score=score,
                        kind="fact",
                        source_item_ids=[p.item_id for p in fact.provenance],
                        timestamp=fact.valid_from,
                    )
                )
        if self.context_mode in ("docs", "facts+docs"):
            for item_id in [i for i in ranked if i not in stale][: r.top_k]:
                item = self.memory.store.get_item(item_id)
                if item is not None:
                    evidence.append(
                        RetrievedEvidence(
                            evidence_id=item_id,
                            text=format_item(item),
                            score=0.0,
                            source_item_ids=[item_id],
                            timestamp=item.timestamp,
                        )
                    )
        out = PipelineOutput(
            answer="",
            evidence=evidence,
            ranked_item_ids=ranked,
            notes=self._conflict_notes(facts, question.question),
            stats=RetrievalStats(
                retrieval_latency_s=retrieval_latency,
                n_retrieved=len(evidence),
                n_nodes_visited=result.nodes_visited,
                n_edges_visited=result.edges_visited,
                n_retrieval_ops=ops,
            ),
        )
        return self._read(question, out, start)

    def memory_stats(self) -> dict[str, int]:
        return self.memory.stats()
