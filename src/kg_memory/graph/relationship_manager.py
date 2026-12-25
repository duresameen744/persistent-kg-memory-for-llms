"""Create facts (reified, provenance-carrying edges) from extracted candidates."""

from __future__ import annotations

from kg_memory.core.schemas import (
    AssertionType,
    CandidateFact,
    Fact,
    FactStatus,
    MemoryItem,
    Provenance,
    stable_id,
)
from kg_memory.graph.entity_manager import EntityManager
from kg_memory.graph.graph_store import GraphStore


class RelationshipManager:
    def __init__(self, store: GraphStore, entities: EntityManager) -> None:
        self.store = store
        self.entities = entities
        self._counter = 0

    def build_fact(self, cand: CandidateFact, item: MemoryItem) -> Fact:
        """Resolve both endpoints and wrap a candidate into a :class:`Fact`.

        ``valid_from`` is the explicit time if the text gave one, otherwise the
        time the statement was made.  PAST assertions ("used to live in") are
        known to have ended no later than the statement, so they are closed at
        ``recorded_at`` and their start is unknown.
        """
        subject_id = self.entities.resolve(cand.subject, cand.subject_type, item.timestamp)
        object_id = self.entities.resolve(cand.object, cand.object_type, item.timestamp)
        self._counter += 1
        fact_id = stable_id(item.item_id, subject_id, cand.predicate, object_id, str(self._counter), prefix="f_")
        valid_from = cand.explicit_time or item.timestamp
        valid_until = None
        if cand.assertion == AssertionType.PAST:
            valid_from, valid_until = None, item.timestamp
        return Fact(
            fact_id=fact_id,
            subject_id=subject_id,
            predicate=cand.predicate,
            object_id=object_id,
            subject_name=self.store.get_entity(subject_id).name,
            object_name=self.store.get_entity(object_id).name,
            relation_text=cand.relation_text,
            assertion=cand.assertion,
            valid_from=valid_from,
            valid_until=valid_until,
            recorded_at=item.timestamp,
            source=item.source,
            confidence=cand.confidence,
            evidence=cand.evidence,
            status=FactStatus.ACTIVE if valid_until is None else FactStatus.SUPERSEDED,
            provenance=[
                Provenance(
                    item_id=item.item_id,
                    source=item.source,
                    evidence=cand.evidence,
                    recorded_at=item.timestamp,
                    confidence=cand.confidence,
                )
            ],
        )

    def open_facts(self, subject_id: str, predicate: str) -> list[Fact]:
        """Facts for (subject, predicate) whose validity has not been closed."""
        return [f for f in self.store.facts(subject_id, predicate) if f.valid_until is None]

    def close(self, fact: Fact, at, superseded_by: str | None = None) -> Fact:  # type: ignore[no-untyped-def]
        """Close a fact's validity interval (history is kept, nothing is deleted)."""
        fact.valid_until = at
        fact.status = FactStatus.SUPERSEDED
        fact.superseded_by = superseded_by
        self.store.update_fact(fact)
        return fact
