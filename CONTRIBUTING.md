# Contributing

Thanks for your interest. This is a research codebase, so changes are judged by whether results
stay reproducible and claims stay supported.

## Setup

```bash
uv sync
uv run python scripts/validate_environment.py --download-models
uv run pytest && uv run ruff check .
```

## Rules

- Use `uv add` / `uv add --dev` for dependencies; commit `pyproject.toml` and `uv.lock` together.
- Add or update tests for any behavioural change (`tests/unit`, `tests/integration`,
  `tests/evaluation`). Unit tests must not need network access or neural models.
- Never commit `.env`, API keys, downloaded datasets (`data/raw`, `data/processed`) or per-question
  outputs (`results/raw`).
- Do not tune anything on LoCoMo, LongMemEval or the HotpotQA test slice; use the synthetic `dev`
  split or the HotpotQA `tune` slice.
- Results in `results/tables` must come from `experiments/compare_results.py` over runs made from a
  committed revision (`run_meta.json` records it). Never edit result numbers by hand.
- New memory components should be switchable in `MemoryConfig` so they can be ablated.
- Commit messages follow Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`).

## Adding a storage backend (e.g. Neo4j)

Implement `kg_memory.graph.graph_store.GraphStore` and pass the instance to `MemoryManager(store=...)`.
See `docs/system_architecture.md` ("Neo4j extension point").
