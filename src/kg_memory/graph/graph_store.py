"""Graph storage behind an abstract interface.

:class:`GraphStore` is the only API the memory layer uses, so a Neo4j (or any
property-graph) backend can be added by implementing it without touching
extraction, memory or retrieval code.  :class:`NetworkXGraphStore` keeps the
graph in memory (``networkx.MultiDiGraph``) and persists it as JSON.

Node kinds:   ``entity`` (people, places, concepts, values), ``item`` (raw memory items)
Edge kinds:   ``fact`` (subject -> object, keyed by fact id), ``mention`` (entity -> item)
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import networkx as nx

from kg_memory.core.exceptions import EntityNotFound
from kg_memory.core.schemas import Contradiction, Entity, Fact, FactStatus, MemoryItem


class GraphStore(ABC):
    """Backend-independent graph operations used by the memory system."""

    # entities -----------------------------------------------------------------
    @abstractmethod
    def upsert_entity(self, entity: Entity) -> None: ...

    @abstractmethod
    def get_entity(self, entity_id: str) -> Entity: ...

    @abstractmethod
    def entities(self) -> Iterator[Entity]: ...

    @abstractmethod
    def has_entity(self, entity_id: str) -> bool: ...

    # memory items -------------------------------------------------------------
    @abstractmethod
    def add_item(self, item: MemoryItem) -> None: ...

    @abstractmethod
    def get_item(self, item_id: str) -> MemoryItem | None: ...

    @abstractmethod
    def items(self) -> Iterator[MemoryItem]: ...

    @abstractmethod
    def count_items(self) -> int: ...

    @abstractmethod
    def add_mention(self, entity_id: str, item_id: str) -> None: ...

    @abstractmethod
    def items_mentioning(self, entity_id: str) -> list[str]: ...

    @abstractmethod
    def entities_in(self, item_id: str) -> list[str]: ...

    # facts --------------------------------------------------------------------
    @abstractmethod
    def add_fact(self, fact: Fact) -> None: ...

    @abstractmethod
    def update_fact(self, fact: Fact) -> None: ...

    @abstractmethod
    def get_fact(self, fact_id: str) -> Fact: ...

    @abstractmethod
    def facts(
        self,
        subject_id: str | None = None,
        predicate: str | None = None,
        include_merged: bool = False,
    ) -> list[Fact]: ...

    @abstractmethod
    def facts_touching(self, entity_id: str) -> list[Fact]:
        """Facts where the entity is subject or object (merged facts excluded)."""

    # contradictions -----------------------------------------------------------
    @abstractmethod
    def add_contradiction(self, record: Contradiction) -> None: ...

    @abstractmethod
    def contradictions(self) -> list[Contradiction]: ...

    # bookkeeping ----------------------------------------------------------------
    @abstractmethod
    def stats(self) -> dict[str, int]: ...

    @abstractmethod
    def clear(self) -> None: ...


class NetworkXGraphStore(GraphStore):
    """In-memory property graph with JSON persistence."""

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self._entities: dict[str, Entity] = {}
        self._items: dict[str, MemoryItem] = {}
        self._facts: dict[str, Fact] = {}
        self._by_sp: dict[tuple[str, str], list[str]] = defaultdict(list)
        self._by_entity: dict[str, set[str]] = defaultdict(set)
        self._mentions: dict[str, set[str]] = defaultdict(set)
        self._item_entities: dict[str, set[str]] = defaultdict(set)
        self._contradictions: dict[str, Contradiction] = {}

    # entities -----------------------------------------------------------------
    def upsert_entity(self, entity: Entity) -> None:
        self._entities[entity.entity_id] = entity
        self.graph.add_node(entity.entity_id, kind="entity", etype=entity.entity_type.value)

    def get_entity(self, entity_id: str) -> Entity:
        try:
            return self._entities[entity_id]
        except KeyError as exc:
            raise EntityNotFound(entity_id) from exc

    def entities(self) -> Iterator[Entity]:
        return iter(list(self._entities.values()))

    def has_entity(self, entity_id: str) -> bool:
        return entity_id in self._entities

    # items ----------------------------------------------------------------------
    def add_item(self, item: MemoryItem) -> None:
        self._items[item.item_id] = item
        self.graph.add_node(item.item_id, kind="item")

    def get_item(self, item_id: str) -> MemoryItem | None:
        return self._items.get(item_id)

    def items(self) -> Iterator[MemoryItem]:
        return iter(list(self._items.values()))

    def count_items(self) -> int:
        return len(self._items)

    def add_mention(self, entity_id: str, item_id: str) -> None:
        if item_id in self._mentions[entity_id]:
            return
        self._mentions[entity_id].add(item_id)
        self._item_entities[item_id].add(entity_id)
        self.graph.add_edge(entity_id, item_id, key="mention", kind="mention")

    def items_mentioning(self, entity_id: str) -> list[str]:
        return sorted(self._mentions.get(entity_id, ()))

    def entities_in(self, item_id: str) -> list[str]:
        return sorted(self._item_entities.get(item_id, ()))

    # facts ------------------------------------------------------------------------
    def add_fact(self, fact: Fact) -> None:
        self._facts[fact.fact_id] = fact
        self._by_sp[(fact.subject_id, fact.predicate)].append(fact.fact_id)
        self._by_entity[fact.subject_id].add(fact.fact_id)
        self._by_entity[fact.object_id].add(fact.fact_id)
        self.graph.add_edge(fact.subject_id, fact.object_id, key=fact.fact_id, kind="fact", predicate=fact.predicate)

    def update_fact(self, fact: Fact) -> None:
        if fact.fact_id not in self._facts:
            raise KeyError(fact.fact_id)
        self._facts[fact.fact_id] = fact

    def get_fact(self, fact_id: str) -> Fact:
        return self._facts[fact_id]

    def facts(
        self,
        subject_id: str | None = None,
        predicate: str | None = None,
        include_merged: bool = False,
    ) -> list[Fact]:
        if subject_id is not None and predicate is not None:
            ids: Iterable[str] = self._by_sp.get((subject_id, predicate), [])
        elif subject_id is not None:
            ids = (f for f in self._by_entity.get(subject_id, ()) if self._facts[f].subject_id == subject_id)
        else:
            ids = self._facts.keys()
        out = [self._facts[i] for i in ids]
        if predicate is not None:
            out = [f for f in out if f.predicate == predicate]
        if not include_merged:
            out = [f for f in out if f.status != FactStatus.MERGED]
        return out

    def facts_touching(self, entity_id: str) -> list[Fact]:
        return [
            self._facts[i]
            for i in sorted(self._by_entity.get(entity_id, ()))
            if self._facts[i].status != FactStatus.MERGED
        ]

    # contradictions -------------------------------------------------------------
    def add_contradiction(self, record: Contradiction) -> None:
        self._contradictions[record.contradiction_id] = record

    def contradictions(self) -> list[Contradiction]:
        return list(self._contradictions.values())

    # bookkeeping ------------------------------------------------------------------
    def stats(self) -> dict[str, int]:
        facts = list(self._facts.values())
        return {
            "entities": len(self._entities),
            "items": len(self._items),
            "facts_total": len(facts),
            "facts_stored": sum(f.status != FactStatus.MERGED for f in facts),
            "facts_active": sum(f.status == FactStatus.ACTIVE for f in facts),
            "facts_superseded": sum(f.status == FactStatus.SUPERSEDED for f in facts),
            "facts_conflicted": sum(f.status == FactStatus.CONFLICTED for f in facts),
            "facts_merged": sum(f.status == FactStatus.MERGED for f in facts),
            "mentions": sum(len(v) for v in self._mentions.values()),
            "contradictions": len(self._contradictions),
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "entities": [e.model_dump(mode="json") for e in self._entities.values()],
            "items": [i.model_dump(mode="json") for i in self._items.values()],
            "facts": [f.model_dump(mode="json") for f in self._facts.values()],
            "mentions": {k: sorted(v) for k, v in self._mentions.items()},
            "contradictions": [c.model_dump(mode="json") for c in self._contradictions.values()],
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> NetworkXGraphStore:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        store = cls()
        for e in data["entities"]:
            store.upsert_entity(Entity.model_validate(e))
        for i in data["items"]:
            store.add_item(MemoryItem.model_validate(i))
        for f in data["facts"]:
            store.add_fact(Fact.model_validate(f))
        for entity_id, item_ids in data["mentions"].items():
            for item_id in item_ids:
                store.add_mention(entity_id, item_id)
        for c in data["contradictions"]:
            store.add_contradiction(Contradiction.model_validate(c))
        return store
