#!/usr/bin/env bash
# Full experiment suite on the test splits (CPU: several hours). Usage: bash scripts/run_all_experiments.sh
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
run() { echo "=== $(date -u +%FT%TZ) $*"; uv run python "$@"; }
run experiments/run_baselines.py --datasets synthetic hotpotqa
run experiments/run_graph_memory.py --datasets synthetic hotpotqa
run experiments/run_ablation.py --datasets synthetic
run experiments/run_efficiency.py
run experiments/run_graph_memory.py --datasets locomo longmemeval --sample longmemeval=15 --seed 42
run experiments/run_baselines.py --datasets locomo longmemeval --sample longmemeval=15 --seed 42
run experiments/compare_results.py
echo "=== $(date -u +%FT%TZ) all done"
