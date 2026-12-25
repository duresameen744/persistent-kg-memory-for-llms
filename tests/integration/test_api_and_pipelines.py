"""Integration tests: real spaCy, real embedded Qdrant, deterministic embedder and mock reader."""

from __future__ import annotations

from fastapi.testclient import TestClient

from kg_memory.api.main import create_app
from kg_memory.core.config import load_config
from kg_memory.core.schemas import QAExample
from kg_memory.data.synthetic import SyntheticGenerator
from kg_memory.evaluation.evaluator import Evaluator
from kg_memory.llm.provider import GenerativeReader, MockLLM
from kg_memory.pipelines import build_pipeline
from tests.conftest import item

ITEMS = [
    item(1, "Ali lives in Lahore."),
    item(2, "Ali works at Nimbus Labs.", days=1),
    item(3, "Nimbus Labs is headquartered in Porto.", days=2),
    item(4, "Ali moved to Berlin.", days=200),
    item(5, "The weather was lovely.", days=201),
]


def reader() -> GenerativeReader:
    return GenerativeReader(MockLLM())


def ask(text: str) -> QAExample:
    return QAExample(question_id="q", question=text, answers=["Berlin"], category="t", evidence_ids=["m4"])


def test_rag_pipeline_with_qdrant(hash_embedder) -> None:  # type: ignore[no-untyped-def]
    pipe = build_pipeline(load_config("rag"), reader=reader(), embedder=hash_embedder)
    pipe.ingest(ITEMS)
    out = pipe.answer(ask("Where did Ali move?"))
    assert out.ranked_item_ids and len(out.evidence) <= 5
    assert "m4" in out.ranked_item_ids[:3]
    pipe.reset()
    assert pipe.answer(ask("x")).ranked_item_ids == []


def test_vanilla_window_truncates_old_history() -> None:
    cfg = load_config("vanilla", {"retrieval": {"vanilla_window_tokens": 12}})
    pipe = build_pipeline(cfg, reader=reader())
    pipe.ingest(ITEMS)
    out = pipe.answer(ask("Where does Ali live?"))
    assert out.ranked_item_ids[0] == "m5" and "m1" not in out.ranked_item_ids


def test_enhanced_graph_pipeline_answers_current_value(hash_embedder) -> None:  # type: ignore[no-untyped-def]
    pipe = build_pipeline(
        load_config("graph_memory", {"retrieval": {"kg_context": "facts"}}), reader=reader(), embedder=hash_embedder
    )
    pipe.ingest(ITEMS)
    out = pipe.answer(ask("Where does Ali live now?"))
    assert out.evidence[0].text.startswith("Ali lives in Berlin")
    hist = pipe.answer(ask("Where did Ali live before moving to Berlin?"))
    assert hist.evidence[0].text.startswith("Ali lives in Lahore")


def test_hybrid_pipeline_fuses_rankings(hash_embedder) -> None:  # type: ignore[no-untyped-def]
    pipe = build_pipeline(load_config("kg_hybrid"), reader=reader(), embedder=hash_embedder)
    pipe.ingest(ITEMS)
    out = pipe.answer(ask("Where is the company that Ali works for headquartered?"))
    assert out.stats.n_retrieval_ops == 2
    assert {"m2", "m3"} <= set(out.ranked_item_ids[:4])


def test_evaluator_on_synthetic_episode(hash_embedder) -> None:  # type: ignore[no-untyped-def]
    ep = SyntheticGenerator(seed=3).generate("t")
    pipe = build_pipeline(load_config("graph_memory"), reader=reader(), embedder=hash_embedder)
    q, e = Evaluator(pipe, "synthetic").run([ep])
    assert len(q) == len(ep.questions)
    assert {"recall@5", "mrr", "em", "f1"} <= set(q.columns)
    assert e.loc[0, "cd_gold"] == len(ep.metadata["gold_conflicts"])
    assert e.loc[0, "cd_tp"] >= 1  # at least one injected contradiction is found


def test_api_endpoints(hash_embedder) -> None:  # type: ignore[no-untyped-def]
    app = create_app(load_config("graph_memory"), reader=reader(), embedder=hash_embedder)
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    r = client.post(
        "/memory/add",
        json={"text": "Sarah works at Quartz Analytics.", "source": "hr_record", "timestamp": "2024-01-01T10:00:00"},
    )
    assert r.status_code == 200 and r.json()["facts"][0]["predicate"] == "works_at"
    client.post(
        "/memory/add",
        json={"text": "Sarah works at Helio Systems.", "source": "chat:bob", "timestamp": "2024-01-02T10:00:00"},
    )
    conflicts = client.get("/memory/contradictions", params={"open_only": True}).json()
    assert len(conflicts) == 1
    q = client.post("/memory/query", json={"question": "Where does Sarah work?"}).json()
    assert q["conflict_flagged"] and q["notes"]
    ents = client.get("/memory/entities").json()
    sarah = next(e for e in ents if e["name"] == "Sarah")
    assert len(client.get(f"/memory/history/{sarah['entity_id']}").json()) == 2
    assert client.get("/memory/history/nope").status_code == 404
    assert client.post("/memory/entities", json={"name": "Porto", "entity_type": "LOCATION"}).status_code == 200
    graph = client.get("/memory/graph", params={"limit": 5}).json()
    assert len(graph["nodes"]) <= 5 and graph["stats"]["facts_stored"] == 2
    assert "facts_after" in client.post("/memory/consolidate").json()
    cmp = client.post("/memory/compare", json={"question": "Where does Sarah work?"}).json()
    assert cmp["graph"] and cmp["vector"]
    assert client.post("/memory/add", json={"text": ""}).status_code == 422
    assert isinstance(client.get("/evaluate/results").json(), list)


def test_current_question_demotes_items_of_superseded_values(hash_embedder) -> None:  # type: ignore[no-untyped-def]
    pipe = build_pipeline(load_config("graph_memory"), reader=reader(), embedder=hash_embedder)
    pipe.ingest(ITEMS)
    ranked = pipe.answer(ask("Where does Ali live now?")).ranked_item_ids
    assert ranked.index("m4") < ranked.index("m1")  # Berlin (current) before Lahore (superseded)
    history = pipe.answer(ask("Where did Ali live before moving to Berlin?")).ranked_item_ids
    assert "m1" in history[:2]
