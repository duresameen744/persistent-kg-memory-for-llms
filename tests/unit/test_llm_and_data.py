from __future__ import annotations

import httpx
import pytest

from kg_memory.core.config import LLMConfig, load_config
from kg_memory.core.exceptions import ConfigurationError, LLMError
from kg_memory.core.schemas import Episode, QAExample, RetrievedEvidence
from kg_memory.data import stratified_sample
from kg_memory.data.synthetic import SyntheticGenerator, generate_split
from kg_memory.llm.provider import GenerativeReader, MockLLM, OpenAICompatibleClient


def test_config_layering_and_overrides() -> None:
    cfg = load_config("kg_basic", {"retrieval": {"top_k": 3}})
    assert cfg.name == "kg_basic" and not cfg.memory.temporal and cfg.retrieval.top_k == 3
    assert cfg.retrieval.max_hops == 2  # inherited from default.yaml
    with pytest.raises(FileNotFoundError):
        load_config("does_not_exist")


def test_mock_reader_and_conflict_flag() -> None:
    reader = GenerativeReader(MockLLM(lambda m: "CONFLICT: A or B"))
    out = reader.answer("q?", [RetrievedEvidence(evidence_id="e", text="x", score=1.0)])
    assert out.conflict_flagged and out.answer.startswith("CONFLICT")


def test_openai_compatible_client_parses_and_retries(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr("time.sleep", lambda s: None)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": " Porto "}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 1},
            },
        )

    cfg = LLMConfig(provider="openai_compatible", base_url="http://test/v1", model="m")
    client = OpenAICompatibleClient(cfg, transport=httpx.MockTransport(handler))
    resp = client.generate([{"role": "user", "content": "hi"}])
    assert resp.text == "Porto" and resp.prompt_tokens == 11 and calls["n"] == 2


def test_openai_compatible_client_gives_up(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr("time.sleep", lambda s: None)
    cfg = LLMConfig(provider="openai_compatible", base_url="http://test/v1", max_retries=2)
    client = OpenAICompatibleClient(cfg, transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    with pytest.raises(LLMError):
        client.generate([{"role": "user", "content": "hi"}])
    with pytest.raises(ConfigurationError):
        OpenAICompatibleClient(LLMConfig(provider="openai_compatible"))


def test_synthetic_generator_is_deterministic_and_labelled() -> None:
    a = SyntheticGenerator(seed=7).generate("e")
    b = SyntheticGenerator(seed=7).generate("e")
    assert a.model_dump() == b.model_dump()
    assert a.metadata["synthetic"] is True and a.metadata["gold_conflicts"]
    item_ids = {i.item_id for i in a.items}
    for q in a.questions:
        assert set(q.evidence_ids) <= item_ids
        if not q.expect_conflict:
            assert q.answers and q.evidence_ids
    cats = {q.category for q in a.questions}
    assert {"recall", "multi_hop", "temporal_current", "temporal_history", "contradiction"} <= cats


def test_dev_and_test_splits_differ() -> None:
    dev = generate_split("dev", 1, 1000)[0]
    test = generate_split("test", 1, 2000)[0]
    assert [i.text for i in dev.items] != [i.text for i in test.items]


def test_stratified_sample_is_seeded_balanced_and_ordered() -> None:
    def ep(i: int, cat: str) -> Episode:
        q = QAExample(question_id=f"q{i}", question="?", answers=["a"], category=cat)
        return Episode(episode_id=f"e{i}", dataset="x", items=[], questions=[q])

    episodes = [ep(i, cat) for i, cat in enumerate(["a"] * 10 + ["b"] * 10 + ["c"] * 10)]
    first = stratified_sample(episodes, 7, seed=0)
    assert [e.episode_id for e in first] == [e.episode_id for e in stratified_sample(episodes, 7, seed=0)]
    counts = sorted(sum(e.questions[0].category == c for e in first) for c in "abc")
    assert counts == [2, 2, 3]
    ids = [int(e.episode_id[1:]) for e in first]
    assert ids == sorted(ids)
    assert len(stratified_sample(episodes, 99)) == 30
