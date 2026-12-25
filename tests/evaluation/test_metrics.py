from __future__ import annotations

import math

import pytest

from kg_memory.core.schemas import PipelineOutput, QAExample, RetrievedEvidence
from kg_memory.evaluation import metrics as M
from kg_memory.evaluation.error_analysis import categorise
from kg_memory.evaluation.evaluator import score_question
from kg_memory.retrieval.hybrid_retriever import reciprocal_rank_fusion


def test_answer_metrics() -> None:
    assert M.exact_match("The Berlin.", ["berlin"]) == 1.0
    assert M.exact_match("Bonn", ["Berlin"]) == 0.0
    assert M.token_f1("Nimbus Labs Porto", ["Nimbus Labs"]) == pytest.approx(0.8)
    assert M.contains_answer("She lives in Berlin now", ["Berlin"]) == 1.0
    assert M.token_f1("", ["x"]) == 0.0


def test_retrieval_metrics() -> None:
    ranked = ["a", "b", "c", "d"]
    rel = {"b", "d"}
    assert M.precision_at_k(ranked, rel, 2) == 0.5
    assert M.recall_at_k(ranked, rel, 2) == 0.5
    assert M.recall_at_k(ranked, rel, 4) == 1.0
    assert M.hit_at_k(ranked, rel, 1) == 0.0
    assert M.reciprocal_rank(ranked, rel) == 0.5
    ideal = 1 + 1 / math.log2(3)
    assert M.ndcg_at_k(ranked, rel, 4) == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / ideal)
    assert M.recall_all_groups_at_k(ranked, [["a"], ["d", "x"]], 3) == 0.0
    assert M.recall_all_groups_at_k(ranked, [["a"], ["d", "x"]], 4) == 1.0


def test_prf_and_bootstrap() -> None:
    prf = M.precision_recall_f1({1, 2, 3}, {2, 3, 4, 5})
    assert prf["precision"] == pytest.approx(2 / 3) and prf["recall"] == 0.5
    mean, lo, hi = M.bootstrap_ci([0, 1] * 50, n_boot=300)
    assert mean == 0.5 and lo < 0.5 < hi
    assert M.paired_bootstrap_pvalue([1] * 30, [0] * 30, n_boot=200) < 0.05
    assert M.paired_bootstrap_pvalue([1, 0] * 15, [0, 1] * 15, n_boot=200) > 0.05


def test_rrf_is_deterministic_and_rewards_agreement() -> None:
    fused = [d for d, _ in reciprocal_rank_fusion([["a", "b", "c"], ["b", "x", "a"]])]
    assert fused[0] == "b" and set(fused) == {"a", "b", "c", "x"}


def test_score_question_and_error_category() -> None:
    q = QAExample(
        question_id="q",
        question="?",
        answers=["Porto"],
        category="multi_hop",
        evidence_ids=["m1", "m2"],
        metadata={"evidence_groups": [["m1"], ["m2"]]},
    )
    out = PipelineOutput(
        answer="Oslo",
        evidence=[RetrievedEvidence(evidence_id="e", text="Labs in Porto", score=1)],
        ranked_item_ids=["m2", "m9", "m1"],
    )
    rec = score_question(q, out)
    assert rec["em"] == 0.0 and rec["answer_in_context"] == 1.0
    assert rec["recall_all@1"] == 0.0 and rec["recall_all@3"] == 1.0 and rec["mrr"] == 1.0
    assert categorise({**rec, "n_evidence": 1}) == "reader_error"
    assert categorise({**rec, "n_evidence": 1, "answer_in_context": 0.0}) == "retrieval_miss"
    assert categorise({"expect_conflict": True, "conflict_flagged": False}) == "conflict_missed"


def test_session_level_metrics() -> None:
    q = QAExample(
        question_id="q",
        question="?",
        answers=["x"],
        category="ku",
        evidence_ids=["s2::t1"],
        metadata={"session_evidence": ["s2"]},
    )
    out = PipelineOutput(answer="x", ranked_item_ids=["s1::t0", "s1::t3", "s2::t1"])
    rec = score_question(q, out)
    assert rec["sess_recall_any@1"] == 0.0 and rec["sess_recall_any@3"] == 1.0
