"""Pydantic data models shared by every component.

The central object is :class:`Fact`, a reified, time-qualified triple
``(subject, predicate, object)`` that carries its own provenance.  Facts are
never deleted by the memory layer: updates close a fact's validity interval and
contradictions are recorded next to the facts they concern.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


def stable_id(*parts: str, prefix: str = "") -> str:
    """Deterministic short identifier built from ``parts`` (SHA-1, 12 hex chars)."""
    digest = hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()[:12]
    return f"{prefix}{digest}"


class EntityType(StrEnum):
    PERSON = "PERSON"
    ORG = "ORG"
    LOCATION = "LOCATION"
    DATE = "DATE"
    CONCEPT = "CONCEPT"
    VALUE = "VALUE"


class AssertionType(StrEnum):
    """How a statement relates to time, as cued by its wording."""

    STATE = "state"  # "Ali lives in Lahore"            -> true from now on, until changed
    CHANGE = "change"  # "Ali moved to Berlin"          -> starts now, ends the previous value
    PAST = "past"  # "Ali used to live in Lahore"       -> ended before the statement


class FactStatus(StrEnum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"  # validity closed by a later update
    CONFLICTED = "conflicted"  # participates in an unresolved contradiction
    MERGED = "merged"  # folded into a canonical fact by consolidation


class MemoryItem(BaseModel):
    """A unit of raw information given to a memory system (a turn, a paragraph...)."""

    item_id: str
    text: str
    timestamp: datetime | None = None
    source: str = "user"
    speaker: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Entity(BaseModel):
    entity_id: str
    name: str
    entity_type: EntityType = EntityType.CONCEPT
    aliases: list[str] = Field(default_factory=list)
    first_seen: datetime | None = None
    mention_count: int = 0
    attributes: dict[str, Any] = Field(default_factory=dict)


class Provenance(BaseModel):
    """Where (and when) a fact was observed."""

    item_id: str
    source: str
    evidence: str
    recorded_at: datetime | None = None
    confidence: float = 1.0


class CandidateFact(BaseModel):
    """Output of the extraction layer, before entity resolution."""

    subject: str
    subject_type: EntityType = EntityType.CONCEPT
    predicate: str  # canonical predicate when the schema recognises it, else normalised phrase
    relation_text: str  # surface relation phrase as it appeared in text
    object: str
    object_type: EntityType = EntityType.CONCEPT
    assertion: AssertionType = AssertionType.STATE
    explicit_time: datetime | None = None
    confidence: float = 0.8
    evidence: str = ""
    extractor: str = "pattern"


class Fact(BaseModel):
    fact_id: str
    subject_id: str
    predicate: str
    object_id: str
    subject_name: str
    object_name: str
    relation_text: str = ""
    assertion: AssertionType = AssertionType.STATE
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    recorded_at: datetime | None = None
    source: str = "user"
    confidence: float = 1.0
    evidence: str = ""
    status: FactStatus = FactStatus.ACTIVE
    canonical_id: str | None = None  # set when merged into another fact
    superseded_by: str | None = None
    provenance: list[Provenance] = Field(default_factory=list)

    def is_valid_at(self, when: datetime | None) -> bool:
        """True if the fact's validity interval contains ``when`` (None = now/latest)."""
        if when is None:
            return self.valid_until is None
        if self.valid_from is not None and when < self.valid_from:
            return False
        return not (self.valid_until is not None and when >= self.valid_until)

    def verbalize(self, temporal: bool = True) -> str:
        """Natural-language rendering used as LLM/reader evidence."""
        pred = self.predicate.replace("_", " ")
        text = f"{self.subject_name} {pred} {self.object_name}"
        if not temporal:
            return text + "."
        start = self.valid_from.date().isoformat() if self.valid_from else "unknown"
        if self.valid_until is not None:
            end = self.valid_until.date().isoformat()
            return f"{text} (from {start} until {end}; no longer current)."
        return f"{text} (since {start}; current)."


class ContradictionStatus(StrEnum):
    OPEN = "open"
    RESOLVED = "resolved"


class Contradiction(BaseModel):
    contradiction_id: str
    subject_id: str
    subject_name: str
    predicate: str
    fact_ids: list[str]
    values: list[str]
    reason: str
    detected_at: datetime | None = None
    status: ContradictionStatus = ContradictionStatus.OPEN
    preferred_fact_id: str | None = None
    resolution_strategy: str = "unresolved"


class RetrievedEvidence(BaseModel):
    """One piece of context given to the reader, with the id used for scoring."""

    evidence_id: str
    text: str
    score: float
    kind: str = "document"  # document | fact | conflict
    source_item_ids: list[str] = Field(default_factory=list)
    timestamp: datetime | None = None


class RetrievalStats(BaseModel):
    retrieval_latency_s: float = 0.0
    n_retrieved: int = 0
    n_nodes_visited: int = 0
    n_edges_visited: int = 0
    n_retrieval_ops: int = 0


class PipelineOutput(BaseModel):
    answer: str
    evidence: list[RetrievedEvidence] = Field(default_factory=list)
    ranked_item_ids: list[str] = Field(default_factory=list)  # memory items, best first (for retrieval metrics)
    notes: list[str] = Field(default_factory=list)
    conflict_flagged: bool = False
    stats: RetrievalStats = Field(default_factory=RetrievalStats)
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class QAExample(BaseModel):
    question_id: str
    question: str
    answers: list[str]  # acceptable gold answers (empty for abstention / conflict-only)
    category: str
    evidence_ids: list[str] = Field(default_factory=list)  # gold memory items
    as_of: datetime | None = None
    expect_conflict: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class Episode(BaseModel):
    """A memory stream plus the questions asked after it has been ingested."""

    episode_id: str
    dataset: str
    items: list[MemoryItem]
    questions: list[QAExample]
    metadata: dict[str, Any] = Field(default_factory=dict)
