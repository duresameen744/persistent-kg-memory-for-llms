"""Memory consolidation: fold redundant facts into canonical ones, keeping provenance.

Two mechanisms:

* **online exact merge** (:meth:`MemoryConsolidator.find_duplicate`) - a new fact
  with the same subject, predicate and object as an *open* fact is not stored
  again; its provenance is appended to the existing fact and confidences are
  combined with a noisy-OR.
* **batch semantic merge** (:meth:`MemoryConsolidator.consolidate`) - facts
  linking the same two entities whose verbalisations are near-identical under
  a sentence embedding (cosine >= ``threshold``) are merged, e.g. the open
  predicates ``make_home_in`` and the canonical ``lives_in``.  The schema
  predicate wins when one of the pair has it.

Merged facts are never deleted: they get ``status=merged`` and point to their
canonical fact through ``canonical_id``.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import TYPE_CHECKING

from kg_memory.core.predicates import PREDICATES
from kg_memory.core.schemas import Fact, FactStatus
from kg_memory.graph.graph_store import GraphStore

if TYPE_CHECKING:  # pragma: no cover
    from kg_memory.retrieval.vector_retriever import Embedder


def noisy_or(a: float, b: float) -> float:
    return 1.0 - (1.0 - a) * (1.0 - b)


class MemoryConsolidator:
    def __init__(self, store: GraphStore, embedder: Embedder | None = None, threshold: float = 0.86) -> None:
        self.store = store
        self.embedder = embedder
        self.threshold = threshold
        self.merges = 0

    def find_duplicate(self, new: Fact, existing: list[Fact]) -> Fact | None:
        """An open fact equal to ``new`` in (subject, predicate, object), if any."""
        for old in existing:
            if old.object_id == new.object_id and old.valid_until is None and new.valid_until is None:
                return old
        return None

    def merge_into(self, canonical: Fact, duplicate: Fact, store_duplicate: bool = False) -> Fact:
        """Attach ``duplicate``'s provenance to ``canonical``; optionally keep it as merged."""
        seen = {(p.item_id, p.evidence) for p in canonical.provenance}
        for prov in duplicate.provenance:
            if (prov.item_id, prov.evidence) not in seen:
                canonical.provenance.append(prov)
        canonical.confidence = noisy_or(canonical.confidence, duplicate.confidence)
        if duplicate.valid_from and (canonical.valid_from is None or duplicate.valid_from < canonical.valid_from):
            canonical.valid_from = duplicate.valid_from
        self.store.update_fact(canonical)
        duplicate.status = FactStatus.MERGED
        duplicate.canonical_id = canonical.fact_id
        if store_duplicate:
            self.store.update_fact(duplicate)
        self.merges += 1
        return canonical

    def consolidate(self) -> dict[str, int]:
        """Batch pass: exact duplicates, then embedding-based near-duplicates."""
        before = self.store.stats()["facts_stored"]
        exact = self._merge_exact()
        semantic = self._merge_semantic() if self.embedder is not None else 0
        after = self.store.stats()["facts_stored"]
        return {"facts_before": before, "facts_after": after, "exact_merges": exact, "semantic_merges": semantic}

    def _merge_exact(self) -> int:
        groups: dict[tuple, list[Fact]] = defaultdict(list)
        for fact in self.store.facts():
            key = (fact.subject_id, fact.predicate, fact.object_id, fact.valid_until is None)
            groups[key].append(fact)
        merged = 0
        for facts in groups.values():
            if len(facts) < 2:
                continue
            facts.sort(key=lambda f: (-len(f.provenance), f.recorded_at or f.valid_from or datetime.min))
            canonical = facts[0]
            for dup in facts[1:]:
                self.merge_into(canonical, dup, store_duplicate=True)
                merged += 1
        return merged

    def _merge_semantic(self) -> int:
        assert self.embedder is not None
        pairs: dict[tuple[str, str], list[Fact]] = defaultdict(list)
        for fact in self.store.facts():
            if fact.valid_until is None:
                pairs[(fact.subject_id, fact.object_id)].append(fact)
        merged = 0
        for facts in pairs.values():
            if len(facts) < 2 or len({f.predicate for f in facts}) < 2:
                continue
            texts = [f"{f.subject_name} {f.relation_text or f.predicate} {f.object_name}" for f in facts]
            vecs = self.embedder.encode(texts)
            sims = vecs @ vecs.T
            alive = [True] * len(facts)
            # schema predicates first so they become canonical
            order = sorted(range(len(facts)), key=lambda i: facts[i].predicate not in PREDICATES)
            for a_pos, i in enumerate(order):
                if not alive[i]:
                    continue
                for j in order[a_pos + 1 :]:
                    if alive[j] and sims[i, j] >= self.threshold:
                        self.merge_into(facts[i], facts[j], store_duplicate=True)
                        alive[j] = False
                        merged += 1
        return merged
