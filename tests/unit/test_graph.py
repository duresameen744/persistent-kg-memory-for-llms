from __future__ import annotations

from kg_memory.core.schemas import EntityType
from kg_memory.graph.entity_manager import EntityManager
from kg_memory.graph.graph_retriever import GraphRetriever
from kg_memory.graph.graph_store import NetworkXGraphStore
from tests.conftest import item


def test_entity_resolution_alias_and_prefix() -> None:
    em = EntityManager(NetworkXGraphStore())
    a = em.resolve("Sarah Khan", EntityType.PERSON)
    assert em.resolve("sarah khan", EntityType.PERSON) == a
    assert em.resolve("Sarah", EntityType.PERSON) == a  # unique token-prefix match


def test_ambiguous_prefix_is_not_merged() -> None:
    em = EntityManager(NetworkXGraphStore())
    a = em.resolve("Sarah Khan", EntityType.PERSON)
    b = em.resolve("Sarah Ahmed", EntityType.PERSON)
    c = em.resolve("Sarah", EntityType.PERSON)
    assert len({a, b, c}) == 3


def test_concepts_need_exact_match() -> None:
    em = EntityManager(NetworkXGraphStore())
    assert em.resolve("pottery class") != em.resolve("pottery")


def test_store_roundtrip(tmp_path, make_memory) -> None:  # type: ignore[no-untyped-def]
    mem = make_memory()
    mem.add_many([item(1, "Ali lives in Lahore."), item(2, "Ali moved to Berlin.", days=30)])
    path = tmp_path / "graph.json"
    mem.store.save(path)
    loaded = NetworkXGraphStore.load(path)
    assert loaded.stats() == mem.store.stats()
    fid = next(iter(f.fact_id for f in mem.store.facts()))
    assert loaded.get_fact(fid) == mem.store.get_fact(fid)


def _chain_memory(make_memory):  # type: ignore[no-untyped-def]
    mem = make_memory()
    mem.add_many(
        [
            item(1, "Alice works at Nimbus Labs."),
            item(2, "Nimbus Labs is headquartered in Porto.", days=1),
            item(3, "Bob works at Helio Systems.", days=2),
            item(4, "Helio Systems is headquartered in Oslo.", days=3),
        ]
    )
    return mem


def test_multi_hop_retrieval(make_memory) -> None:  # type: ignore[no-untyped-def]
    mem = _chain_memory(make_memory)
    retriever = GraphRetriever(mem.store, mem.entities, max_hops=2)
    res = retriever.retrieve("In which city is the company that Alice works for headquartered?", top_k=5)
    texts = [f.verbalize(temporal=False) for f, _ in res.facts]
    assert "Alice works at Nimbus Labs." in texts[:2]
    assert "Nimbus Labs located in Porto." in texts[:2]
    assert {"m1", "m2"} <= {i for i, _ in res.items[:2]}
    assert res.edges_visited > 0


def test_one_hop_cannot_reach_second_hop(make_memory) -> None:  # type: ignore[no-untyped-def]
    mem = _chain_memory(make_memory)
    retriever = GraphRetriever(mem.store, mem.entities, max_hops=0)
    res = retriever.retrieve("Where is the company that Alice works for headquartered?")
    assert all(f.object_name != "Porto" for f, _ in res.facts)


def test_ppr_scoring_ranks_items(make_memory) -> None:  # type: ignore[no-untyped-def]
    mem = _chain_memory(make_memory)
    retriever = GraphRetriever(mem.store, mem.entities, scoring="ppr")
    res = retriever.retrieve("Where does Bob work?", top_k=4)
    assert res.items and res.items[0][0] == "m3"


def test_unknown_question_returns_empty(make_memory) -> None:  # type: ignore[no-untyped-def]
    mem = _chain_memory(make_memory)
    res = GraphRetriever(mem.store, mem.entities).retrieve("What is the meaning of life?")
    assert res.facts == [] and res.items == []


def test_cased_name_replaces_lowercase_concept() -> None:
    """A noun-chunk concept ("ana ruiz") seen first must not leave the person's name lower-cased."""
    em = EntityManager(NetworkXGraphStore())
    eid = em.resolve("ana ruiz", EntityType.CONCEPT)
    assert em.resolve("Ana Ruiz", EntityType.PERSON) == eid
    entity = em.store.get_entity(eid)
    assert entity.name == "Ana Ruiz" and entity.entity_type == EntityType.PERSON
