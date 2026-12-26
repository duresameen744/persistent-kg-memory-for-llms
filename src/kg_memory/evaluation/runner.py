"""Shared experiment runner used by the scripts in ``experiments/``."""

from __future__ import annotations

import logging
import time
from typing import Any

import pandas as pd

from kg_memory.core.config import SystemConfig, load_config
from kg_memory.data import get_adapter, stratified_sample
from kg_memory.evaluation.evaluator import Evaluator, add_semantic_similarity, run_metadata, save_results
from kg_memory.llm.base import Reader
from kg_memory.llm.provider import create_reader
from kg_memory.pipelines import build_pipeline
from kg_memory.retrieval.vector_retriever import Embedder

log = logging.getLogger("kg_memory.runner")


def configs_from_names(names: list[str], overrides: dict[str, Any] | None = None) -> list[SystemConfig]:
    return [load_config(n, overrides) for n in names]


def run_systems(
    dataset: str,
    split: str,
    configs: list[SystemConfig],
    run_name: str,
    limit: int | None = None,
    reader: Reader | None = None,
    extra_meta: dict[str, Any] | None = None,
    sample: int | None = None,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate each system on the same episodes; save CSV/JSON under results/raw/<run_name>."""
    episodes = get_adapter(dataset).load(split, limit)
    if sample is not None:
        episodes = stratified_sample(episodes, sample, seed)
    first = configs[0]
    embedder = Embedder(first.embedding.model, first.embedding.device, first.embedding.batch_size)
    reader = reader or create_reader(first.llm)
    q_frames, e_frames = [], []
    for cfg in configs:
        start = time.perf_counter()
        pipeline = build_pipeline(cfg, reader=reader, embedder=embedder)
        q, e = Evaluator(pipeline, dataset).run(episodes)
        q_frames.append(q)
        e_frames.append(e)
        log.info("%s/%s done in %.1fs (%d questions)", dataset, cfg.name, time.perf_counter() - start, len(q))
        print(
            f"  {dataset}:{split} {cfg.name:<24} {len(q):5d} questions  {time.perf_counter() - start:7.1f}s", flush=True
        )
    questions = add_semantic_similarity(pd.concat(q_frames, ignore_index=True), embedder)
    episodes_df = pd.concat(e_frames, ignore_index=True)
    meta = run_metadata(
        configs,
        {
            "dataset": dataset,
            "split": split,
            "limit": limit,
            "sample": sample,
            "sample_seed": seed if sample else None,
            "reader": reader.name,
            **(extra_meta or {}),
        },
    )
    path = save_results(run_name, questions, episodes_df, meta)
    print(f"  saved -> {path}")
    return questions, episodes_df
