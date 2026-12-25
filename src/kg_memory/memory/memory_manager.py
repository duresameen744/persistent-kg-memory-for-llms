"""Memory manager: the write path (ingest -> extract -> resolve -> integrate) of KG memory.

The three research components are switched independently by
:class:`~kg_memory.core.config.MemoryConfig`, which is what the ablation study
varies:

* ``temporal``      - close validity intervals on updates (else: append / overwrite)
* ``contradiction`` - classify new-vs-old facts and record contradictions
* ``consolidation`` - merge restatements into one fact with combined provenance

With all three off the system is the *basic* KG memory: every extracted triple
is appended as a new edge.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from kg_memory.core.config import MemoryConfig
from kg_memory.core.predicates import cardinality
from kg_memory.core.schemas import (
    AssertionType,
    Contradiction,
    ContradictionStatus,
    Fact,
    FactStatus,
    MemoryItem,
)
from kg_memory.extraction.fact_extractor import FactExtractor
from kg_memory.graph.entity_manager import EntityManager
from kg_memory.graph.graph_store import GraphStore, NetworkXGraphStore
from kg_memory.graph.relationship_manager import RelationshipManager
from kg_memory.memory.contradiction_detector import ContradictionDetector, Relation, mark_conflicted
from kg_memory.memory.memory_consolidator import MemoryConsolidator
from kg_memory.memory.temporal_memory import TemporalMemory

if TYPE_CHECKING:  # pragma: no cover
    from kg_memory.retrieval.vector_retriever import Embedder

log = logging.getLogger(__name__)


class MemoryManager:
    def __init__(
        self,
        config: MemoryConfig | None = None,
        store: GraphStore | None = None,
        extractor: FactExtractor | None = None,
        embedder: Embedder | None = None,
        detector: ContradictionDetector | None = None,
    ) -> None:
        self.config = config or MemoryConfig()
        self.store = store or NetworkXGraphStore()
        self.extractor = extractor or FactExtractor(mode="pattern")
        self.entities = EntityManager(self.store, self.config.entity_match_threshold)
        self.relations = RelationshipManager(self.store, self.entities)
        self.temporal = TemporalMemory(self.store, self.relations)
        self.detector = detector or ContradictionDetector(
            self.config.conflict_window_days,
            self.config.source_reliability,
            naive=self.config.detector == "naive",
        )
        self.consolidator = MemoryConsolidator(self.store, embedder, self.config.consolidation_threshold)
        self.n_candidates = 0

    # write path ---------------------------------------------------------------------
    def add(self, item: MemoryItem) -> list[Fact]:
        return self.add_many([item])

    def add_many(self, items: list[MemoryItem]) -> list[Fact]:
        """Ingest items in the given (chronological) order; return the facts stored."""
        stored: list[Fact] = []
        for item, result in zip(items, self.extractor.extract_batch(items), strict=True):
            self.store.add_item(item)
            for mention in result.entities:
                entity_id = self.entities.resolve(mention.name, mention.entity_type, item.timestamp)
                self.store.add_mention(entity_id, item.item_id)
            for cand in result.facts:
                self.n_candidates += 1
                fact = self.relations.build_fact(cand, item)
                self.store.add_mention(fact.subject_id, item.item_id)
                self.store.add_mention(fact.object_id, item.item_id)
                kept = self._integrate(fact)
                if kept is not None:
                    stored.append(kept)
        return stored

    def _integrate(self, new: Fact) -> Fact | None:
        cfg = self.config
        existing = self.store.facts(new.subject_id, new.predicate)

        if cfg.consolidation:
            dup = self.consolidator.find_duplicate(new, existing)
            if dup is not None:
                self.consolidator.merge_into(dup, new)
                return None

        if new.assertion == AssertionType.PAST and cfg.temporal:
            for old in existing:
                if old.object_id == new.object_id and old.valid_until is None:
                    self.temporal.end(old, new)

        open_others = [f for f in existing if f.valid_until is None and f.object_id != new.object_id]
        for old in open_others:
            if cfg.contradiction:
                relation = self.detector.classify(new, old)
            elif cfg.temporal:
                relation = (
                    Relation.UPDATE
                    if cardinality(new.predicate) != "multi" and new.assertion != AssertionType.PAST
                    else Relation.COMPATIBLE
                )
            else:
                relation = Relation.COMPATIBLE

            if relation == Relation.CONFLICT and cfg.contradiction:
                record = self.detector.make_record(new, old)
                self.store.add_contradiction(record)
                mark_conflicted(new, old)
                self.store.update_fact(old)
            elif relation == Relation.UPDATE:
                if cfg.temporal:
                    self.temporal.supersede(old, new)
                    self._resolve_by_update(old, new)
                elif cfg.update_policy == "overwrite":
                    self.relations.close(old, new.valid_from, superseded_by=new.fact_id)

        if not cfg.temporal and cfg.update_policy == "overwrite" and cardinality(new.predicate) == "functional":
            for old in open_others:
                if old.valid_until is None:
                    self.relations.close(old, new.valid_from, superseded_by=new.fact_id)

        self.store.add_fact(new)
        return new

    def _resolve_by_update(self, old: Fact, new: Fact) -> None:
        """An explicit later change closes any open contradiction involving ``old``."""
        for record in self.store.contradictions():
            if record.status == ContradictionStatus.OPEN and old.fact_id in record.fact_ids:
                record.status = ContradictionStatus.RESOLVED
                record.resolution_strategy = f"superseded_by_update:{new.fact_id}"
                for fid in record.fact_ids:
                    fact = self.store.get_fact(fid)
                    if fact.status == FactStatus.CONFLICTED and fact.valid_until is not None:
                        fact.status = FactStatus.SUPERSEDED
                        self.store.update_fact(fact)

    # maintenance / inspection -------------------------------------------------------
    def consolidate(self) -> dict[str, int]:
        return self.consolidator.consolidate()

    def contradictions(self, open_only: bool = False) -> list[Contradiction]:
        records = self.store.contradictions()
        if open_only:
            records = [r for r in records if r.status == ContradictionStatus.OPEN]
        return records

    def history(self, entity_id: str) -> list[Fact]:
        return self.temporal.history(entity_id)

    def stats(self) -> dict[str, int]:
        return {**self.store.stats(), "candidate_facts": self.n_candidates}

    def reset(self) -> None:
        self.store.clear()
        self.entities = EntityManager(self.store, self.config.entity_match_threshold)
        self.relations = RelationshipManager(self.store, self.entities)
        self.temporal = TemporalMemory(self.store, self.relations)
        self.consolidator = MemoryConsolidator(
            self.store, self.consolidator.embedder, self.config.consolidation_threshold
        )
        self.n_candidates = 0
