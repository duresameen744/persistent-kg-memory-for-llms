"""The evaluated memory systems and a factory that builds them from configs."""

from __future__ import annotations

from kg_memory.core.config import SystemConfig
from kg_memory.llm.base import Reader
from kg_memory.llm.provider import create_reader
from kg_memory.pipelines.base import MemoryPipeline
from kg_memory.retrieval.vector_retriever import Embedder


def build_pipeline(
    config: SystemConfig,
    reader: Reader | None = None,
    embedder: Embedder | None = None,
    **kwargs: object,
) -> MemoryPipeline:
    """Instantiate the system named by ``config.system`` with a shared reader/embedder."""
    reader = reader or create_reader(config.llm)
    if config.system == "vanilla":
        from kg_memory.pipelines.vanilla_pipeline import VanillaPipeline

        return VanillaPipeline(config, reader)
    if embedder is None:
        e = config.embedding
        embedder = Embedder(e.model, e.device, e.batch_size)
    if config.system == "rag":
        from kg_memory.pipelines.rag_pipeline import RAGPipeline

        return RAGPipeline(config, reader, embedder)
    from kg_memory.pipelines.graph_memory_pipeline import GraphMemoryPipeline

    return GraphMemoryPipeline(config, reader, embedder, **kwargs)  # type: ignore[arg-type]
