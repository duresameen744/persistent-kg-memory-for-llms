"""Temporal memory, contradiction detection and consolidation behaviour."""

from __future__ import annotations

from kg_memory.core.schemas import ContradictionStatus, FactStatus
from kg_memory.memory.temporal_memory import TemporalIntent, TemporalMemory, classify_temporal_intent
from tests.conftest import item


def facts_of(mem, subject: str, predicate: str):  # type: ignore[no-untyped-def]
    sid = mem.entities.lookup(subject)
    return sorted(mem.store.facts(sid, predicate), key=lambda f: f.recorded_at)


def test_explicit_move_closes_previous_fact(make_memory) -> None:  # type: ignore[no-untyped-def]
    mem = make_memory()
    mem.add_many([item(1, "Ali lives in Lahore."), item(2, "Ali moved to Berlin.", days=100)])
    old, new = facts_of(mem, "Ali", "lives_in")
    assert old.object_name == "Lahore" and old.status == FactStatus.SUPERSEDED
    assert old.valid_until == new.valid_from and new.valid_until is None
    assert old.superseded_by == new.fact_id
    assert not mem.contradictions()


def test_history_and_temporal_views(make_memory) -> None:  # type: ignore[no-untyped-def]
    mem = make_memory()
    mem.add_many([item(1, "Ali lives in Lahore."), item(2, "Ali moved to Berlin.", days=100)])
    facts = facts_of(mem, "Ali", "lives_in")
    current = TemporalMemory.select(facts, TemporalIntent.CURRENT, None)
    history = TemporalMemory.select(facts, TemporalIntent.HISTORY, None)
    assert [f.object_name for f in current] == ["Berlin"]
    assert [f.object_name for f in history] == ["Lahore"]
    assert [f.object_name for f in mem.history(mem.entities.lookup("Ali"))] == ["Lahore", "Berlin"]


def test_past_statement_ends_open_fact(make_memory) -> None:  # type: ignore[no-untyped-def]
    mem = make_memory()
    mem.add_many([item(1, "Ali lives in Lahore."), item(2, "Ali used to live in Lahore.", days=50)])
    open_facts = [f for f in facts_of(mem, "Ali", "lives_in") if f.valid_until is None]
    assert open_facts == []


def test_same_window_different_values_is_contradiction(make_memory) -> None:  # type: ignore[no-untyped-def]
    mem = make_memory()
    mem.add_many(
        [
            item(1, "Sarah works at Quartz Analytics.", source="hr_record"),
            item(2, "Sarah works at Helio Systems.", days=1, source="chat:bob"),
        ]
    )
    records = mem.contradictions()
    assert len(records) == 1
    rec = records[0]
    assert set(rec.values) == {"Quartz Analytics", "Helio Systems"}
    assert rec.status == ContradictionStatus.OPEN
    # both facts are kept, neither is discarded
    assert {f.status for f in facts_of(mem, "Sarah", "works_at")} == {FactStatus.CONFLICTED}


def test_reliability_picks_preferred_fact(make_memory) -> None:  # type: ignore[no-untyped-def]
    mem = make_memory(source_reliability={"hr_record": 0.95, "chat:bob": 0.5})
    mem.add_many(
        [
            item(1, "Sarah works at Helio Systems.", source="chat:bob"),
            item(2, "Sarah works at Quartz Analytics.", days=1, source="hr_record"),
        ]
    )
    rec = mem.contradictions()[0]
    assert mem.store.get_fact(rec.preferred_fact_id).object_name == "Quartz Analytics"


def test_job_change_is_not_contradiction(make_memory) -> None:  # type: ignore[no-untyped-def]
    mem = make_memory()
    mem.add_many([item(1, "Sarah works at Quartz Analytics."), item(2, "Sarah joined Helio Systems.", days=2)])
    assert mem.contradictions() == []
    assert [f.object_name for f in facts_of(mem, "Sarah", "works_at") if f.valid_until is None] == ["Helio Systems"]


def test_implicit_update_after_window(make_memory) -> None:  # type: ignore[no-untyped-def]
    mem = make_memory(conflict_window_days=7)
    mem.add_many([item(1, "Omar lives in Oslo."), item(2, "Omar lives in Porto.", days=90)])
    assert mem.contradictions() == []
    assert [f.object_name for f in facts_of(mem, "Omar", "lives_in") if f.valid_until is None] == ["Porto"]


def test_restatement_refreshes_conflict_window(make_memory) -> None:  # type: ignore[no-untyped-def]
    """A fact re-asserted recently is compared against its *latest* sighting."""
    mem = make_memory()
    mem.add_many(
        [
            item(1, "Sarah works at Quartz Analytics."),
            item(2, "Sarah works for Quartz Analytics.", days=200, source="hr_record"),
            item(3, "Sarah works at Helio Systems.", days=200.5, source="chat:bob"),
        ]
    )
    assert len(mem.contradictions()) == 1


def test_multivalued_predicate_never_conflicts(make_memory) -> None:  # type: ignore[no-untyped-def]
    mem = make_memory()
    mem.add_many([item(1, "Mei speaks French."), item(2, "Mei speaks German.", days=1)])
    assert mem.contradictions() == []
    assert len([f for f in facts_of(mem, "Mei", "speaks") if f.valid_until is None]) == 2


def test_immutable_predicate_conflicts_regardless_of_time(make_memory) -> None:  # type: ignore[no-untyped-def]
    mem = make_memory()
    mem.add_many([item(1, "Mei was born in Osaka."), item(2, "Mei was born in Dublin.", days=400)])
    assert len(mem.contradictions()) == 1


def test_naive_detector_flags_updates_and_multivalued(make_memory) -> None:  # type: ignore[no-untyped-def]
    mem = make_memory(detector="naive")
    mem.add_many([item(1, "Mei speaks French."), item(2, "Mei speaks German.", days=1)])
    assert len(mem.contradictions()) == 1


def test_later_change_resolves_open_contradiction(make_memory) -> None:  # type: ignore[no-untyped-def]
    mem = make_memory()
    mem.add_many(
        [
            item(1, "Sarah works at Quartz Analytics.", source="hr_record"),
            item(2, "Sarah works at Helio Systems.", days=1, source="chat:bob"),
            item(3, "Sarah joined Arbor Robotics.", days=60),
        ]
    )
    rec = mem.contradictions()[0]
    assert rec.status == ContradictionStatus.RESOLVED
    assert rec.resolution_strategy.startswith("superseded_by_update")


def test_consolidation_merges_restatements_with_provenance(make_memory) -> None:  # type: ignore[no-untyped-def]
    mem = make_memory()
    mem.add_many(
        [
            item(1, "John lives in Lahore."),
            item(2, "John is a resident of Lahore.", days=3),
            item(3, "John's current city is Lahore.", days=9),
        ]
    )
    facts = facts_of(mem, "John", "lives_in")
    assert len(facts) == 1
    assert {p.item_id for p in facts[0].provenance} == {"m1", "m2", "m3"}
    assert facts[0].confidence > 0.9


def test_basic_memory_appends_duplicates(make_memory) -> None:  # type: ignore[no-untyped-def]
    mem = make_memory(temporal=False, contradiction=False, consolidation=False)
    mem.add_many([item(1, "John lives in Lahore."), item(2, "John is a resident of Lahore.", days=3)])
    assert len(facts_of(mem, "John", "lives_in")) == 2


def test_basic_memory_append_keeps_old_value_open(make_memory) -> None:  # type: ignore[no-untyped-def]
    mem = make_memory(temporal=False, contradiction=False, consolidation=False)
    mem.add_many([item(1, "Ali lives in Lahore."), item(2, "Ali moved to Berlin.", days=100)])
    assert all(f.valid_until is None for f in facts_of(mem, "Ali", "lives_in"))


def test_overwrite_policy_hides_history(make_memory) -> None:  # type: ignore[no-untyped-def]
    mem = make_memory(temporal=False, contradiction=False, consolidation=False, update_policy="overwrite")
    mem.add_many([item(1, "Ali lives in Lahore."), item(2, "Ali moved to Berlin.", days=100)])
    statuses = {f.object_name: f.status for f in facts_of(mem, "Ali", "lives_in")}
    assert statuses == {"Lahore": FactStatus.SUPERSEDED, "Berlin": FactStatus.ACTIVE}


def test_semantic_consolidation_merges_open_predicate(make_memory, hash_embedder) -> None:  # type: ignore[no-untyped-def]
    mem = make_memory()
    mem.consolidator.embedder = hash_embedder
    mem.consolidator.threshold = 0.5
    mem.add_many([item(1, "Tom lives in Oslo."), item(2, "Tom resides happily in Oslo.", days=1)])
    # second sentence yields an open/dependency predicate between the same entities
    before = mem.stats()["facts_stored"]
    report = mem.consolidate()
    assert report["facts_after"] <= before
    assert any(f.predicate == "lives_in" for f in facts_of(mem, "Tom", "lives_in"))


def test_temporal_intent_classifier() -> None:
    assert classify_temporal_intent("Where does Ali live now?")[0] == TemporalIntent.CURRENT
    assert classify_temporal_intent("Where did Ali live before moving to Berlin?")[0] == TemporalIntent.HISTORY
    assert classify_temporal_intent("When did Ali move to Berlin?")[0] == TemporalIntent.WHEN
    intent, when = classify_temporal_intent("Where did Ali live in 2021?")
    assert intent == TemporalIntent.AS_OF and when is not None and when.year == 2021
