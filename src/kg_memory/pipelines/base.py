"""Common interface of the evaluated memory systems."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

from kg_memory.core.config import SystemConfig
from kg_memory.core.schemas import MemoryItem, PipelineOutput, QAExample
from kg_memory.llm.base import Reader


class MemoryPipeline(ABC):
    """ingest(items) once per episode, then answer(question) for each question."""

    def __init__(self, config: SystemConfig, reader: Reader) -> None:
        self.config = config
        self.reader = reader
        self.ingest_seconds = 0.0

    @property
    def name(self) -> str:
        return self.config.name

    def ingest(self, items: list[MemoryItem]) -> None:
        start = time.perf_counter()
        self._ingest(sorted(items, key=lambda i: (i.timestamp is None, i.timestamp)))
        self.ingest_seconds += time.perf_counter() - start

    @abstractmethod
    def _ingest(self, items: list[MemoryItem]) -> None: ...

    @abstractmethod
    def answer(self, question: QAExample) -> PipelineOutput: ...

    @abstractmethod
    def reset(self) -> None: ...

    def memory_stats(self) -> dict[str, int]:
        return {}

    def _read(self, question: QAExample, output: PipelineOutput, start: float) -> PipelineOutput:
        """Run the shared reader over ``output.evidence`` and fill latency/token fields."""
        result = self.reader.answer(question.question, output.evidence, output.notes or None)
        output.answer = result.answer
        # a conflict is surfaced if the memory attached a conflict note or the reader itself flagged one
        output.conflict_flagged = result.conflict_flagged or bool(output.notes)
        output.prompt_tokens = result.prompt_tokens
        output.completion_tokens = result.completion_tokens
        output.latency_s = time.perf_counter() - start
        return output
