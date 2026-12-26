"""Dataset adapters (LoCoMo, LongMemEval, HotpotQA, synthetic)."""

from kg_memory.data.base import DatasetAdapter, ProcessedAdapter, load_episodes, save_episodes, stratified_sample

DATASETS = ("synthetic", "locomo", "longmemeval", "hotpotqa")


def get_adapter(name: str) -> DatasetAdapter:
    """Adapter for a prepared dataset; all read ``data/processed/<name>_<split>.jsonl``."""
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")
    return ProcessedAdapter(name)


__all__ = [
    "DATASETS",
    "DatasetAdapter",
    "ProcessedAdapter",
    "get_adapter",
    "load_episodes",
    "save_episodes",
    "stratified_sample",
]
