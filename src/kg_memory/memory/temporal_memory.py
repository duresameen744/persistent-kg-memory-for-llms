"""Bi-temporal fact handling and time-aware query routing.

Every fact carries ``valid_from`` / ``valid_until`` (when it was true in the
world) and ``recorded_at`` (when the system learned it).  Updates *close* the
old fact's interval instead of overwriting it, so the memory can answer:

* "Where does X live now?"              -> facts valid at the query time
* "Where did X live before Y?"          -> superseded facts
* "When did X move to Y?"               -> ``valid_from`` of the newer fact

:func:`classify_temporal_intent` routes a question to one of these views.
"""

from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum

from kg_memory.core.schemas import Fact, FactStatus
from kg_memory.graph.graph_store import GraphStore
from kg_memory.graph.relationship_manager import RelationshipManager


class TemporalIntent(StrEnum):
    CURRENT = "current"  # default: what is true at the query time
    HISTORY = "history"  # previous / former values
    WHEN = "when"  # time of a change
    AS_OF = "as_of"  # value at an explicit past date


_HISTORY = re.compile(
    r"\b(previous(ly)?|before|formerly|former|used to|originally|first|earlier|prior|old|past)\b",
    re.IGNORECASE,
)
_WHEN = re.compile(r"^\s*(when|since when|what date|which date|in which year|what year)\b", re.IGNORECASE)
_AS_OF = re.compile(r"\b(?:in|on|during|as of)\s+((?:19|20)\d{2})(?:-(\d{2})-(\d{2}))?\b", re.IGNORECASE)


def classify_temporal_intent(question: str) -> tuple[TemporalIntent, datetime | None]:
    """Rule-based temporal intent of a question, plus an explicit date if present."""
    if _WHEN.search(question):
        return TemporalIntent.WHEN, None
    m = _AS_OF.search(question)
    if m:
        year, month, day = int(m.group(1)), int(m.group(2) or 6), int(m.group(3) or 30)
        try:
            return TemporalIntent.AS_OF, datetime(year, month, day)
        except ValueError:
            pass
    if _HISTORY.search(question):
        return TemporalIntent.HISTORY, None
    return TemporalIntent.CURRENT, None


class TemporalMemory:
    def __init__(self, store: GraphStore, relations: RelationshipManager) -> None:
        self.store = store
        self.relations = relations

    def supersede(self, old: Fact, new: Fact) -> None:
        """Close ``old`` where ``new`` starts (or, if ``new`` is older, close ``new``)."""
        if new.valid_from is not None and old.valid_from is not None and new.valid_from < old.valid_from:
            # out-of-order information: the new statement describes an earlier period
            new.valid_until = old.valid_from
            new.status = FactStatus.SUPERSEDED
            new.superseded_by = old.fact_id
            return
        self.relations.close(old, new.valid_from or new.recorded_at, superseded_by=new.fact_id)

    def end(self, open_fact: Fact, past_statement: Fact) -> None:
        """A PAST statement ("used to live in L") ends a matching open fact."""
        self.relations.close(open_fact, past_statement.recorded_at, superseded_by=past_statement.fact_id)

    @staticmethod
    def select(facts: list[Fact], intent: TemporalIntent, as_of: datetime | None) -> list[Fact]:
        """Filter facts to the view requested by the temporal intent.

        Falls back to all facts when the filter would leave nothing, so that a
        mis-routed question degrades to the non-temporal behaviour instead of
        returning empty context.
        """
        if intent == TemporalIntent.CURRENT or intent == TemporalIntent.AS_OF:
            chosen = [f for f in facts if f.is_valid_at(as_of)]
        elif intent == TemporalIntent.HISTORY:
            chosen = [f for f in facts if f.valid_until is not None]
        else:  # WHEN: change events carry the date of interest
            chosen = sorted(facts, key=lambda f: f.valid_until is not None)
        return chosen or facts

    def history(self, entity_id: str) -> list[Fact]:
        """All facts about an entity in chronological order of validity."""
        facts = self.store.facts(entity_id)
        return sorted(facts, key=lambda f: (f.predicate, f.valid_from or f.recorded_at or datetime.min))
