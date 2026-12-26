"""Shared CLI helpers for the experiment scripts (offline model loading, logging, arguments)."""

from __future__ import annotations

import argparse
import logging
import os

# Models are downloaded once (scripts/validate_environment.py --download-models); runs then stay offline
# so that a network hiccup cannot silently change or break an experiment.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--datasets", nargs="+", default=["synthetic", "hotpotqa", "locomo", "longmemeval"])
    p.add_argument("--split", default="test", help="test (default) or dev/tune for development runs")
    p.add_argument("--limit", type=int, default=None, help="max episodes per dataset (smoke runs)")
    p.add_argument(
        "--sample",
        nargs="+",
        default=[],
        metavar="DATASET=N",
        help="evaluate a seeded subset of N episodes, stratified by question category (e.g. longmemeval=15)",
    )
    p.add_argument("--seed", type=int, default=0, help="seed for --sample")
    p.add_argument("--tag", default="", help="suffix for the results/raw/<run> directory")
    return p


def setup_logging() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s")


def split_for(dataset: str, split: str) -> str:
    """HotpotQA calls its development slice 'tune'; the other datasets use 'dev'."""
    if dataset == "hotpotqa" and split == "dev":
        return "tune"
    if dataset in {"locomo", "longmemeval"} and split != "test":
        raise SystemExit(f"{dataset} has no development split; it is used for final evaluation only")
    return split


def sample_for(dataset: str, specs: list[str]) -> int | None:
    """Parse ``--sample longmemeval=15`` into the subset size for one dataset (None = all episodes)."""
    for spec in specs:
        name, _, n = spec.partition("=")
        if name == dataset:
            return int(n)
    return None
