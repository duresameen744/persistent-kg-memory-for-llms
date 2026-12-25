"""Ablations of the enhanced KG memory (synthetic benchmark by default).

Each variant switches off or changes exactly one thing relative to ``configs/graph_memory.yaml``.

    uv run python experiments/run_ablation.py --datasets synthetic
"""

from __future__ import annotations

from _common import parser, setup_logging, split_for

from kg_memory.core.config import load_config
from kg_memory.evaluation.runner import run_systems

VARIANTS: dict[str, dict] = {
    "kg_enhanced": {},
    "minus_temporal": {"memory": {"temporal": False}},
    "minus_contradiction": {"memory": {"contradiction": False}},
    "minus_consolidation": {"memory": {"consolidation": False}},
    "basic_overwrite": {
        "memory": {"temporal": False, "contradiction": False, "consolidation": False, "update_policy": "overwrite"}
    },
    "naive_detector": {"memory": {"detector": "naive"}},
    "window_1d": {"memory": {"conflict_window_days": 1}},
    "window_30d": {"memory": {"conflict_window_days": 30}},
    "window_90d": {"memory": {"conflict_window_days": 90}},
    "hops_1": {"retrieval": {"max_hops": 1}},
    "ppr_scoring": {"retrieval": {"graph_scoring": "ppr"}},
    "facts_only_context": {"retrieval": {"kg_context": "facts"}},
}


def main() -> None:
    p = parser(__doc__)
    p.set_defaults(datasets=["synthetic"])
    p.add_argument("--variants", nargs="*", default=list(VARIANTS))
    args = p.parse_args()
    setup_logging()
    configs = [load_config("graph_memory", {**VARIANTS[v], "name": f"abl_{v}"}) for v in args.variants]
    for ds in args.datasets:
        split = split_for(ds, args.split)
        run_systems(ds, split, configs, f"{ds}_{split}_ablation{args.tag}", limit=args.limit)


if __name__ == "__main__":
    main()
