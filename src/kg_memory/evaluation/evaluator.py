"""Run a memory system over episodes and record per-question and per-episode results."""

from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
import time
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import psutil

from kg_memory.core.config import PROJECT_ROOT, SystemConfig
from kg_memory.core.schemas import Episode, PipelineOutput, QAExample
from kg_memory.evaluation import metrics as M
from kg_memory.pipelines.base import MemoryPipeline

log = logging.getLogger(__name__)
KS = (1, 3, 5, 10)


def _session_of(item_id: str) -> str:
    return item_id.split("::", 1)[0]


def score_question(q: QAExample, out: PipelineOutput) -> dict[str, Any]:
    """All per-question metrics (answer, retrieval, conflict awareness)."""
    evidence_text = "\n".join(e.text for e in out.evidence)
    rec: dict[str, Any] = {
        "em": M.exact_match(out.answer, q.answers) if q.answers else None,
        "f1": M.token_f1(out.answer, q.answers) if q.answers else None,
        "contains": M.contains_answer(out.answer, q.answers) if q.answers else None,
        "answer_in_context": M.answer_in_evidence(evidence_text, q.answers) if q.answers else None,
        "conflict_flagged": out.conflict_flagged,
        "expect_conflict": q.expect_conflict,
    }
    if q.answers:
        rec["supported_correct"] = float(bool(rec["contains"]) and bool(rec["answer_in_context"]))
    relevant = set(q.evidence_ids)
    if relevant:
        ranked = out.ranked_item_ids
        groups = q.metadata.get("evidence_groups") or [[e] for e in q.evidence_ids]
        for k in KS:
            rec[f"recall@{k}"] = M.recall_at_k(ranked, relevant, k)
            rec[f"precision@{k}"] = M.precision_at_k(ranked, relevant, k)
            rec[f"hit@{k}"] = M.hit_at_k(ranked, relevant, k)
            rec[f"recall_all@{k}"] = M.recall_all_groups_at_k(ranked, groups, k)
            rec[f"ndcg@{k}"] = M.ndcg_at_k(ranked, relevant, k)
        rec["mrr"] = M.reciprocal_rank(ranked, relevant)
    sessions = q.metadata.get("session_evidence")
    if sessions:
        sess_ranked = list(dict.fromkeys(_session_of(i) for i in out.ranked_item_ids))
        rel = set(sessions)
        for k in KS:
            rec[f"sess_recall_any@{k}"] = M.hit_at_k(sess_ranked, rel, k)
            rec[f"sess_recall_all@{k}"] = float(rel.issubset(sess_ranked[:k]))
            rec[f"sess_ndcg@{k}"] = M.ndcg_at_k(sess_ranked, rel, k)
    return rec


class Evaluator:
    def __init__(self, pipeline: MemoryPipeline, dataset: str, keep_evidence: int = 3) -> None:
        self.pipeline = pipeline
        self.dataset = dataset
        self.keep_evidence = keep_evidence
        self.process = psutil.Process(os.getpid())

    def run(self, episodes: Iterable[Episode]) -> tuple[pd.DataFrame, pd.DataFrame]:
        q_rows: list[dict[str, Any]] = []
        e_rows: list[dict[str, Any]] = []
        for ep in episodes:
            self.pipeline.reset()
            rss0 = self.process.memory_info().rss
            t0 = time.perf_counter()
            self.pipeline.ingest(ep.items)
            ingest_s = time.perf_counter() - t0
            rss1 = self.process.memory_info().rss
            stats = self.pipeline.memory_stats()
            e_row: dict[str, Any] = {
                "dataset": self.dataset,
                "system": self.pipeline.name,
                "episode": ep.episode_id,
                "n_items": len(ep.items),
                "n_questions": len(ep.questions),
                "ingest_s": ingest_s,
                "rss_delta_mb": (rss1 - rss0) / 2**20,
                "rss_mb": rss1 / 2**20,
                **{f"mem_{k}": v for k, v in stats.items()},
                **{k: v for k, v in ep.metadata.items() if isinstance(v, int | float) and not isinstance(v, bool)},
            }
            e_row.update(self._contradiction_scores(ep))
            e_rows.append(e_row)
            for q in ep.questions:
                out = self.pipeline.answer(q)
                row: dict[str, Any] = {
                    "dataset": self.dataset,
                    "system": self.pipeline.name,
                    "episode": ep.episode_id,
                    "question_id": q.question_id,
                    "category": q.category,
                    "question": q.question,
                    "gold": " | ".join(q.answers),
                    "answer": out.answer,
                    "latency_s": out.latency_s,
                    "retrieval_latency_s": out.stats.retrieval_latency_s,
                    "prompt_tokens": out.prompt_tokens,
                    "completion_tokens": out.completion_tokens,
                    "n_evidence": len(out.evidence),
                    "n_retrieval_ops": out.stats.n_retrieval_ops,
                    "nodes_visited": out.stats.n_nodes_visited,
                    "edges_visited": out.stats.n_edges_visited,
                    "notes": " || ".join(out.notes),
                    "top_evidence": " || ".join(e.text[:200] for e in out.evidence[: self.keep_evidence]),
                }
                row.update(score_question(q, out))
                q_rows.append(row)
            log.info("%s %s %s: %d questions", self.dataset, self.pipeline.name, ep.episode_id, len(ep.questions))
        return pd.DataFrame(q_rows), pd.DataFrame(e_rows)

    def _contradiction_scores(self, ep: Episode) -> dict[str, Any]:
        """Memory-level contradiction detection P/R/F1 against synthetic gold pairs."""
        memory = getattr(self.pipeline, "memory", None)
        gold = ep.metadata.get("gold_conflicts")
        if memory is None or gold is None or not self.pipeline.config.memory.contradiction:
            return {}
        predicted = {(c.subject_name.lower(), c.predicate) for c in memory.contradictions()}
        gold_set = {(p.lower(), pred) for p, pred in gold}
        negatives = {(p.lower(), pred) for p, pred in ep.metadata.get("gold_nonconflicts", [])}
        prf = M.precision_recall_f1(predicted, gold_set)
        return {
            "cd_tp": prf["tp"],
            "cd_pred": prf["n_pred"],
            "cd_gold": prf["n_gold"],
            "cd_false_on_updates": len(predicted & negatives),
        }


def add_semantic_similarity(df: pd.DataFrame, embedder) -> pd.DataFrame:  # type: ignore[no-untyped-def]
    """Cosine similarity between each answer and its closest gold answer (MiniLM embeddings)."""
    if df.empty:
        return df
    pairs = [
        (a or "", [g for g in str(gold).split(" | ") if g]) for a, gold in zip(df["answer"], df["gold"], strict=True)
    ]
    texts = sorted({a for a, _ in pairs} | {g for _, gs in pairs for g in gs})
    vecs = dict(zip(texts, embedder.encode(texts), strict=True))
    sims = []
    for a, golds in pairs:
        if not golds or not a:
            sims.append(0.0 if golds else None)
            continue
        sims.append(max(float(vecs[a] @ vecs[g]) for g in golds))
    df = df.copy()
    df["semantic_sim"] = sims
    return df


def run_metadata(configs: list[SystemConfig], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Provenance of an experiment run: versions, hardware, git commit, configs."""
    from importlib.metadata import version

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()
    except OSError:
        commit = ""
    pkgs = ["torch", "transformers", "sentence-transformers", "qdrant-client", "networkx", "spacy", "pandas"]
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": commit or None,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "packages": {p: version(p) for p in pkgs},
        "configs": [c.model_dump() for c in configs],
        **(extra or {}),
    }


def save_results(name: str, questions: pd.DataFrame, episodes: pd.DataFrame, meta: dict[str, Any]) -> Path:
    out = PROJECT_ROOT / "results" / "raw" / name
    out.mkdir(parents=True, exist_ok=True)
    questions.to_csv(out / "questions.csv", index=False)
    questions.to_json(out / "questions.jsonl", orient="records", lines=True)
    episodes.to_csv(out / "episodes.csv", index=False)
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return out
