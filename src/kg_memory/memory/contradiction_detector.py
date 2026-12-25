"""Contradiction detection with an explicit, inspectable rule set.

Two statements about the same subject and predicate with different objects are
*not* automatically contradictory.  :meth:`ContradictionDetector.classify`
decides between four relations:

==============  ===============================================================
``duplicate``   same object - a restatement (handled by consolidation)
``compatible``  multi-valued predicate, a PAST statement, or the old fact is
                already closed before the new one starts
``update``      functional predicate and either the wording signals a change
                ("moved to", "joined") or the new statement comes more than
                ``conflict_window`` after the old fact was last (re)asserted
``conflict``    immutable predicate with two values, or a functional predicate
                with two values asserted within ``conflict_window``
==============  ===============================================================

Conflicts are recorded as :class:`Contradiction` objects; both facts are kept
and marked ``conflicted``.  A *preferred* fact is chosen transparently from
source reliability x extraction confidence (ties: most recent), but the record
stays ``open`` until a later explicit change resolves it.

``naive=True`` gives the baseline used in Experiment 4: any two open facts with
the same subject and predicate and different objects are a contradiction.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from enum import StrEnum

from kg_memory.core.predicates import cardinality
from kg_memory.core.schemas import (
    AssertionType,
    Contradiction,
    ContradictionStatus,
    Fact,
    FactStatus,
    stable_id,
)


class Relation(StrEnum):
    DUPLICATE = "duplicate"
    COMPATIBLE = "compatible"
    UPDATE = "update"
    CONFLICT = "conflict"


DEFAULT_RELIABILITY = 0.7


class ContradictionDetector:
    def __init__(
        self,
        conflict_window_days: float = 7.0,
        source_reliability: dict[str, float] | None = None,
        naive: bool = False,
    ) -> None:
        self.window = timedelta(days=conflict_window_days)
        self.reliability = source_reliability or {}
        self.naive = naive

    def classify(self, new: Fact, old: Fact) -> Relation:
        if new.object_id == old.object_id:
            return Relation.DUPLICATE
        if self.naive:
            both_open = new.valid_until is None and old.valid_until is None
            return Relation.CONFLICT if both_open else Relation.COMPATIBLE
        kind = cardinality(new.predicate)
        if kind == "multi":
            return Relation.COMPATIBLE
        if kind == "immutable":
            return Relation.CONFLICT
        # functional predicate from here on
        if new.assertion == AssertionType.PAST:
            return Relation.COMPATIBLE
        if old.valid_until is not None and (new.valid_from is None or old.valid_until <= new.valid_from):
            return Relation.COMPATIBLE
        if new.assertion == AssertionType.CHANGE:
            return Relation.UPDATE
        gap = _gap(new.recorded_at, last_seen(old))
        if gap is None or gap <= self.window:
            return Relation.CONFLICT
        return Relation.UPDATE

    def reliability_of(self, fact: Fact) -> float:
        return self.reliability.get(fact.source, DEFAULT_RELIABILITY) * fact.confidence

    def make_record(self, new: Fact, old: Fact, reason: str | None = None) -> Contradiction:
        preferred = max(
            (old, new),
            key=lambda f: (self.reliability_of(f), f.recorded_at or datetime.min),
        )
        kind = cardinality(new.predicate)
        return Contradiction(
            contradiction_id=stable_id(old.fact_id, new.fact_id, prefix="c_"),
            subject_id=new.subject_id,
            subject_name=new.subject_name,
            predicate=new.predicate,
            fact_ids=[old.fact_id, new.fact_id],
            values=[old.object_name, new.object_name],
            reason=reason
            or (
                f"{kind} predicate '{new.predicate}' has two values "
                f"({old.object_name!r} from {old.source}, {new.object_name!r} from {new.source})"
                + ("" if kind == "immutable" else f" asserted within {self.window.days} days")
            ),
            detected_at=new.recorded_at,
            status=ContradictionStatus.OPEN,
            preferred_fact_id=preferred.fact_id,
            resolution_strategy="reliability_x_confidence_then_recency",
        )


def last_seen(fact: Fact) -> datetime | None:
    """Most recent time the fact was (re)asserted, across its merged provenance."""
    times = [p.recorded_at for p in fact.provenance if p.recorded_at is not None]
    return max(times) if times else fact.recorded_at


def mark_conflicted(*facts: Fact) -> None:
    for fact in facts:
        if fact.status == FactStatus.ACTIVE:
            fact.status = FactStatus.CONFLICTED


def _gap(a: datetime | None, b: datetime | None) -> timedelta | None:
    if a is None or b is None:
        return None
    return abs(a - b)
