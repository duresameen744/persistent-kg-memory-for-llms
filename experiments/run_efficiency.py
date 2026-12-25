"""Experiment 6: computational cost as memory grows.

Synthetic episodes with 10 -> 120 sessions are ingested by RAG, basic KG and enhanced KG.
A deterministic mock reader is used so that the measured latency is the *memory system's*
(the shared reader's cost is reported separately by the main runs).  Measured per system and size:
ingest wall time, Python peak allocation during ingest (tracemalloc), stored facts/chunks,
embeddings computed, retrieval latency (median/p95), nodes/edges visited, context size.

    uv run python experiments/run_efficiency.py
"""

from __future__ import annotations

import statistics
import time
import tracemalloc

import pandas as pd
from _common import setup_logging

from kg_memory.core.config import PROJECT_ROOT, load_config
from kg_memory.data.synthetic import SyntheticGenerator
from kg_memory.evaluation.evaluator import run_metadata
from kg_memory.llm.provider import GenerativeReader, MockLLM
from kg_memory.pipelines import build_pipeline
from kg_memory.retrieval.vector_retriever import Embedder

SIZES = [10, 30, 60, 120]
SYSTEMS = ["rag", "kg_basic", "graph_memory"]


def main() -> None:
    setup_logging()
    configs = [load_config(s) for s in SYSTEMS]
    embedder = Embedder(configs[0].embedding.model)
    embedder.encode(["warm-up"])  # exclude model loading from timings
    reader = GenerativeReader(MockLLM())
    rows = []
    for n_sessions in SIZES:
        ep = SyntheticGenerator(seed=3000 + n_sessions, n_people=16, n_sessions=n_sessions).generate(f"eff{n_sessions}")
        for cfg in configs:
            pipe = build_pipeline(cfg, reader=reader, embedder=embedder)
            if hasattr(pipe, "memory"):
                pipe.memory.extractor.extract(ep.items[0])  # warm spaCy
            encoded0 = embedder.n_encoded
            tracemalloc.start()
            t0 = time.perf_counter()
            pipe.ingest(ep.items)
            ingest_s = time.perf_counter() - t0
            _cur, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            lat, nodes, edges, ctx = [], [], [], []
            for q in ep.questions:
                out = pipe.answer(q)
                lat.append(out.stats.retrieval_latency_s)
                nodes.append(out.stats.n_nodes_visited)
                edges.append(out.stats.n_edges_visited)
                ctx.append(sum(len(e.text.split()) for e in out.evidence))
            stats = pipe.memory_stats()
            rows.append(
                {
                    "system": cfg.name,
                    "n_sessions": n_sessions,
                    "n_items": len(ep.items),
                    "n_questions": len(ep.questions),
                    "ingest_s": ingest_s,
                    "ingest_ms_per_item": 1000 * ingest_s / len(ep.items),
                    "peak_alloc_mb": peak / 2**20,
                    "embeddings_computed": embedder.n_encoded - encoded0,
                    "stored_units": stats.get("facts_stored", stats.get("chunks", 0)),
                    "candidate_facts": stats.get("candidate_facts"),
                    "graph_nodes": stats.get("nodes"),
                    "graph_edges": stats.get("edges"),
                    "retrieval_ms_median": 1000 * statistics.median(lat),
                    "retrieval_ms_p95": 1000 * sorted(lat)[int(0.95 * (len(lat) - 1))],
                    "nodes_visited_mean": statistics.mean(nodes),
                    "edges_visited_mean": statistics.mean(edges),
                    "context_words_mean": statistics.mean(ctx),
                }
            )
            print(
                f"  sessions={n_sessions:4d} {cfg.name:<12} ingest={ingest_s:6.1f}s "
                f"retrieval_med={rows[-1]['retrieval_ms_median']:.1f}ms",
                flush=True,
            )
    out = PROJECT_ROOT / "results" / "raw" / "efficiency"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "efficiency.csv", index=False)
    import json

    (out / "run_meta.json").write_text(
        json.dumps(run_metadata(configs, {"sizes": SIZES, "reader": "mock"}), indent=2, default=str)
    )
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
