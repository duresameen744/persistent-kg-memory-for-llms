from __future__ import annotations

from kg_memory.core.schemas import AssertionType, EntityType
from kg_memory.extraction.entity_extractor import EntityExtractor, normalize_name
from kg_memory.extraction.relation_extractor import (
    DependencyRelationExtractor,
    PatternRelationExtractor,
    parse_llm_triples,
    resolve_first_person,
)
from tests.conftest import item


def triples(facts):  # type: ignore[no-untyped-def]
    return {(f.subject, f.predicate, f.object, f.assertion) for f in facts}


def test_pattern_state_change_past() -> None:
    ex = PatternRelationExtractor()
    assert ("Ali Raza", "lives_in", "Lahore", AssertionType.STATE) in triples(ex.extract("Ali Raza lives in Lahore."))
    assert ("Ali Raza", "lives_in", "Berlin", AssertionType.CHANGE) in triples(ex.extract("Ali Raza moved to Berlin."))
    assert ("Ali", "lives_in", "Lahore", AssertionType.PAST) in triples(ex.extract("Ali used to live in Lahore."))


def test_pattern_possessive_and_adverbs() -> None:
    ex = PatternRelationExtractor()
    assert ("John", "lives_in", "Lahore", AssertionType.STATE) in triples(ex.extract("John's current city is Lahore."))
    assert ("Sara", "works_at", "Nimbus Labs", AssertionType.STATE) in triples(
        ex.extract("Yesterday Sara now works at Nimbus Labs.")
    )


def test_longest_phrase_wins() -> None:
    facts = PatternRelationExtractor().extract("Mia has moved to Oslo.")
    assert len(facts) == 1 and facts[0].relation_text == "has moved to"


def test_phrase_object_for_hobbies() -> None:
    facts = PatternRelationExtractor().extract("Leo enjoys rock climbing on weekends.")
    assert ("Leo", "enjoys", "rock climbing", AssertionType.STATE) in triples(facts)


def test_first_person_resolution() -> None:
    assert resolve_first_person("I moved to Oslo and my sister helped me.", "Mia") == (
        "Mia moved to Oslo and Mia's sister helped Mia."
    )
    assert resolve_first_person("I live here.", None) == "I live here."
    assert resolve_first_person("I work at Nimbus Labs.", "Ana") == "Ana works at Nimbus Labs."
    assert (
        resolve_first_person("I really enjoy chess and I have a cat.", "Ana")
        == "Ana really enjoys chess and Ana has a cat."
    )
    assert resolve_first_person("I studied in Oslo.", "Ana") == "Ana studied in Oslo."


def test_fact_extractor_uses_speaker(extractor) -> None:  # type: ignore[no-untyped-def]
    res = extractor.extract(item(1, "I just moved to Berlin!", speaker="Amara Okafor"))
    assert ("Amara Okafor", "lives_in", "Berlin", AssertionType.CHANGE) in triples(res.facts)
    assert any(m.name == "Amara Okafor" and m.entity_type == EntityType.PERSON for m in res.entities)


def test_fact_extractor_explicit_year(extractor) -> None:  # type: ignore[no-untyped-def]
    res = extractor.extract(item(1, "Ana works at Lumen Bank since 2019."))
    assert res.facts and res.facts[0].explicit_time is not None and res.facts[0].explicit_time.year == 2019


def test_dependency_open_triple(extractor) -> None:  # type: ignore[no-untyped-def]
    doc = extractor.nlp("Bilal visited Dublin for a conference.")
    facts = DependencyRelationExtractor().extract(next(doc.sents))
    assert any(f.subject == "Bilal" and f.predicate == "visit" and f.object == "Dublin" for f in facts)


def test_entity_extractor_named_and_concepts(extractor) -> None:  # type: ignore[no-untyped-def]
    mentions = EntityExtractor(extractor.nlp).extract("Caroline went to a pottery class in Berlin.")
    names = {m.name: m.entity_type for m in mentions}
    assert names.get("Berlin") == EntityType.LOCATION
    assert "pottery class" in names


def test_normalize_name() -> None:
    assert normalize_name("  the Nimbus   Labs's ") == "Nimbus Labs"


def test_parse_llm_triples_valid_and_malformed() -> None:
    raw = 'Sure: [{"subject": "Ana", "predicate": "lives in", "object": "Porto", "assertion": "change"}]'
    facts = parse_llm_triples(raw)
    assert len(facts) == 1 and facts[0].predicate == "lives_in" and facts[0].assertion == AssertionType.CHANGE
    assert parse_llm_triples("no json here") == []
    assert parse_llm_triples('[{"subject": "Ana",]') == []
    assert parse_llm_triples('[{"subject": "Ana", "predicate": "x"}]') == []  # missing object
