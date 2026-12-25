"""Configuration: YAML files layered on ``configs/default.yaml`` plus environment variables.

Secrets (API keys) are only ever read from the environment / ``.env``; they never
appear in YAML files or in saved experiment results.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = PROJECT_ROOT / "configs"


class LLMConfig(BaseModel):
    """Answer generator.  ``provider`` selects the implementation in :mod:`kg_memory.llm`."""

    provider: Literal["mock", "extractive", "openai_compatible", "hf_local"] = "extractive"
    model: str = "distilbert/distilbert-base-cased-distilled-squad"
    base_url: str | None = None
    api_key_env: str = "LLM_API_KEY"
    temperature: float = 0.0
    max_tokens: int = 64
    timeout_s: float = 60.0
    max_retries: int = 3


class EmbeddingConfig(BaseModel):
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 64
    device: str = "cpu"


class RetrievalConfig(BaseModel):
    top_k: int = 5
    max_hops: int = 2
    hop_decay: float = 0.5
    graph_scoring: Literal["bfs", "ppr"] = "bfs"
    ppr_alpha: float = 0.5
    max_facts: int = 8
    hybrid: bool = False
    rrf_k: int = 60
    kg_context: Literal["facts", "docs", "facts+docs"] = "facts+docs"
    chunk_mode: Literal["item", "window"] = "item"
    chunk_tokens: int = 128
    chunk_overlap: int = 32
    vanilla_context: Literal["none", "recent_window"] = "recent_window"
    vanilla_window_tokens: int = 448


class MemoryConfig(BaseModel):
    """Feature flags for the Knowledge Graph Memory (the ablation axes)."""

    temporal: bool = True
    contradiction: bool = True
    consolidation: bool = True
    update_policy: Literal["append", "overwrite"] = "append"  # only used when temporal=False
    conflict_window_days: float = 7.0
    detector: Literal["rules", "naive"] = "rules"
    entity_match_threshold: float = 0.88
    consolidation_threshold: float = 0.86
    extractor: Literal["pattern", "llm"] = "pattern"
    source_reliability: dict[str, float] = Field(default_factory=dict)


class SystemConfig(BaseModel):
    name: str = "kg_enhanced"
    system: Literal["vanilla", "rag", "graph_memory"] = "graph_memory"
    seed: int = 42
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _env_overrides() -> dict[str, Any]:
    """LLM settings that may come from the environment (see ``.env.example``)."""
    llm: dict[str, Any] = {}
    if os.getenv("LLM_PROVIDER"):
        llm["provider"] = os.environ["LLM_PROVIDER"]
    if os.getenv("LLM_MODEL"):
        llm["model"] = os.environ["LLM_MODEL"]
    if os.getenv("LLM_BASE_URL"):
        llm["base_url"] = os.environ["LLM_BASE_URL"]
    return {"llm": llm} if llm else {}


def load_config(
    name_or_path: str | Path = "graph_memory",
    overrides: dict[str, Any] | None = None,
    use_env: bool = False,
) -> SystemConfig:
    """Load ``configs/default.yaml`` + a system config (name or path) + overrides.

    Environment variables are applied only when ``use_env`` is true, so that
    experiment runs are not silently changed by a developer's local shell.
    """
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    data: dict[str, Any] = {}
    default = CONFIG_DIR / "default.yaml"
    if default.exists():
        data = _read_yaml(default)
    path = Path(name_or_path)
    if not path.suffix:
        path = CONFIG_DIR / f"{name_or_path}.yaml"
    if path.exists():
        data = deep_merge(data, _read_yaml(path))
    elif str(name_or_path) != "default":
        raise FileNotFoundError(f"config not found: {path}")
    if use_env:
        data = deep_merge(data, _env_overrides())
    if overrides:
        data = deep_merge(data, overrides)
    return SystemConfig.model_validate(data)
