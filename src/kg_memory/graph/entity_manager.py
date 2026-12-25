"""Entity resolution: map surface names onto stable entity identifiers.

Resolution order for a new mention:

1. exact match of the lower-cased name against the alias index;
2. for named types (PERSON/ORG/LOCATION) a *unique* candidate that either
   shares the name as a token prefix ("Sarah" ~ "Sarah Khan") or reaches a
   character-similarity ratio above ``threshold``;
3. otherwise a new entity.

Ambiguous partial matches (two different "Sarah ..." entities) create a new
entity rather than guessing - a wrong merge corrupts every fact downstream,
while a missed merge only costs recall.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from difflib import SequenceMatcher

from kg_memory.core.schemas import Entity, EntityType, stable_id
from kg_memory.extraction.entity_extractor import normalize_name
from kg_memory.graph.graph_store import GraphStore

NAMED_TYPES = {EntityType.PERSON, EntityType.ORG, EntityType.LOCATION}


class EntityManager:
    def __init__(self, store: GraphStore, threshold: float = 0.88) -> None:
        self.store = store
        self.threshold = threshold
        self._alias: dict[str, str] = {}
        self._by_first_token: dict[str, set[str]] = defaultdict(set)
        for entity in store.entities():
            self._index(entity)

    def _index(self, entity: Entity) -> None:
        for name in [entity.name, *entity.aliases]:
            key = name.lower()
            self._alias[key] = entity.entity_id
            if entity.entity_type in NAMED_TYPES and key:
                self._by_first_token[key.split()[0]].add(entity.entity_id)

    def lookup(self, name: str) -> str | None:
        """Entity id for an exact (case-insensitive) name or alias, else None."""
        return self._alias.get(normalize_name(name).lower())

    def alias_index(self) -> dict[str, str]:
        return dict(self._alias)

    def resolve(
        self,
        name: str,
        entity_type: EntityType = EntityType.CONCEPT,
        seen_at: datetime | None = None,
    ) -> str:
        """Return the id of the entity named ``name``, creating it if needed."""
        clean = normalize_name(name)
        key = clean.lower()
        entity_id = self._alias.get(key)
        if entity_id is None and entity_type in NAMED_TYPES:
            entity_id = self._fuzzy(key, entity_type)
            if entity_id is not None:
                entity = self.store.get_entity(entity_id)
                if clean not in entity.aliases and clean != entity.name:
                    entity.aliases.append(clean)
                    # prefer the longer, more specific surface form as display name
                    if len(clean) > len(entity.name):
                        entity.aliases.append(entity.name)
                        entity.name = clean
                self._index(entity)
        if entity_id is None:
            entity_id = stable_id(key, prefix="ent_")
            entity = Entity(entity_id=entity_id, name=clean, entity_type=entity_type, first_seen=seen_at)
            self.store.upsert_entity(entity)
            self._index(entity)
        entity = self.store.get_entity(entity_id)
        entity.mention_count += 1
        if entity.name.islower() and not clean.islower() and clean.lower() == entity.name:
            entity.name = clean  # a lower-cased concept lemma first created this entity; keep the cased form
        if entity.entity_type == EntityType.CONCEPT and entity_type in NAMED_TYPES:
            entity.entity_type = entity_type  # upgrade a generic concept to a typed entity
        if seen_at is not None and (entity.first_seen is None or seen_at < entity.first_seen):
            entity.first_seen = seen_at
        self.store.upsert_entity(entity)
        return entity_id

    def _fuzzy(self, key: str, entity_type: EntityType) -> str | None:
        tokens = key.split()
        if not tokens:
            return None
        candidates: set[str] = set()
        for token_key, ids in self._by_first_token.items():
            if token_key == tokens[0] or SequenceMatcher(None, token_key, tokens[0]).ratio() >= 0.8:
                candidates.update(ids)
        matches: set[str] = set()
        for cid in candidates:
            entity = self.store.get_entity(cid)
            if entity.entity_type not in (entity_type, EntityType.CONCEPT):
                continue
            for name in [entity.name, *entity.aliases]:
                other = name.lower()
                other_tokens = other.split()
                prefix = (
                    len(tokens) != len(other_tokens)
                    and min(len(tokens), len(other_tokens)) >= 1
                    and (other_tokens[: len(tokens)] == tokens or tokens[: len(other_tokens)] == other_tokens)
                    and entity_type == EntityType.PERSON
                )
                if prefix or SequenceMatcher(None, key, other).ratio() >= self.threshold:
                    matches.add(cid)
                    break
        return matches.pop() if len(matches) == 1 else None
