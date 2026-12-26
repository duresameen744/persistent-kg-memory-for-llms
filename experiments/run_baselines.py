"""Experiments 1-3 baselines: System A (vanilla) and System B (vector RAG).

uv run python experiments/run_baselines.py --datasets synthetic hotpotqa locomo longmemeval
"""

from __future__ import annotations

from _common import parser, sample_for, setup_logging, split_for

from kg_memory.evaluation.runner import configs_from_names, run_systems

SYSTEMS = ["vanilla", "rag"]


def main() -> None:
    args = parser(__doc__).parse_args()
    setup_logging()
    for ds in args.datasets:
        split = split_for(ds, args.split)
        run_systems(
            ds,
            split,
            configs_from_names(SYSTEMS),
            f"{ds}_{split}_baselines{args.tag}",
            limit=args.limit,
            sample=sample_for(ds, args.sample),
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
