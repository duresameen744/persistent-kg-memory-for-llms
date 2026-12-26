"""Experiments 1-5: System C - basic KG memory, enhanced KG memory, and enhanced + hybrid retrieval.

uv run python experiments/run_graph_memory.py --datasets synthetic hotpotqa locomo longmemeval
"""

from __future__ import annotations

from _common import parser, sample_for, setup_logging, split_for

from kg_memory.evaluation.runner import configs_from_names, run_systems

SYSTEMS = ["kg_basic", "graph_memory", "kg_hybrid"]


def main() -> None:
    args = parser(__doc__).parse_args()
    setup_logging()
    for ds in args.datasets:
        split = split_for(ds, args.split)
        run_systems(
            ds,
            split,
            configs_from_names(SYSTEMS),
            f"{ds}_{split}_graph{args.tag}",
            limit=args.limit,
            sample=sample_for(ds, args.sample),
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
