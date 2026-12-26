# Reproduction Guide

Tested on Windows 10, Python 3.11.9, uv 0.14.0, 4-core Intel i5-5300U, 8 GB RAM, no GPU.
Everything runs on CPU.

## 1. Install uv

```bash
# official installers (https://docs.astral.sh/uv/getting-started/installation/)
curl -LsSf https://astral.sh/uv/install.sh | sh                                   # macOS / Linux
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex" # Windows
# or, if you already have Python:  pip install uv
```

## 2. Clone and create the environment from the lockfile

```bash
git clone https://github.com/duresameen744/persistent-kg-memory-for-llms.git
cd persistent-kg-memory-for-llms
uv sync                      # creates .venv from uv.lock (Python 3.11 pinned in .python-version)
# optional: activate
source .venv/bin/activate    # Windows: .venv\Scripts\activate
```

## 3. Models and data (network needed once)

```bash
uv run python scripts/validate_environment.py --download-models
uv run python scripts/prepare_data.py
uv run python scripts/generate_synthetic_data.py   # regenerates the committed synthetic files
```

## 4. Tests and lint

```bash
uv run pytest
uv run ruff check .
```

## 5. Experiments

```bash
bash scripts/run_all_experiments.sh          # everything (several hours on a laptop CPU)
# or individually:
uv run python experiments/run_baselines.py    --datasets synthetic hotpotqa locomo longmemeval
uv run python experiments/run_graph_memory.py --datasets synthetic hotpotqa locomo longmemeval
# the reported LongMemEval numbers use a 15-question subset; add to both commands above:
#   --sample longmemeval=15 --seed 42      (omit it to run all 60 prepared questions, ~3.5 h on CPU)
uv run python experiments/run_ablation.py     --datasets synthetic
uv run python experiments/run_efficiency.py
uv run python experiments/compare_results.py  # tables -> results/tables, figures -> results/figures
```

Smoke run: add `--split dev --limit 1` (synthetic) — development splits are excluded from the
reported tables automatically.

Wall-clock times of the reported run on the hardware above are in `docs/results_analysis.md`.

## 6. API

```bash
uv run uvicorn kg_memory.api.main:app --reload
# http://127.0.0.1:8000/docs
```

## 7. Using an LLM instead of the extractive reader

```bash
cp .env.example .env   # set LLM_PROVIDER=openai_compatible, LLM_BASE_URL, LLM_MODEL, LLM_API_KEY
```

The API reads `.env`. For experiments, pass a config override, e.g. create
`configs/rag_llm.yaml` with `llm: {provider: openai_compatible, model: ..., base_url: ...}` and
add it to a runner's `SYSTEMS` list (the key stays in the environment variable `LLM_API_KEY`).
Results from a generative reader are not comparable with the reported extractive-reader numbers
and must be reported separately.

## Determinism

Synthetic generation, dataset sampling and bootstrap resampling are seeded. Qdrant search and
the extractive reader are deterministic on CPU. Latency and memory numbers vary with hardware and
background load.
