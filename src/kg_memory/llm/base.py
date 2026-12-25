"""Provider-independent interfaces for language models and answer readers."""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel

from kg_memory.core.schemas import RetrievedEvidence


class LLMResponse(BaseModel):
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    model: str = ""


class LLMClient(ABC):
    """Chat-style text generation.  ``messages`` follow the OpenAI role/content format."""

    name: str = "llm"

    @abstractmethod
    def generate(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> LLMResponse: ...


class ReaderOutput(BaseModel):
    answer: str
    conflict_flagged: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0


class Reader(ABC):
    """Turns a question plus retrieved evidence into an answer.

    Every memory system is evaluated with the *same* reader, so differences in
    answer quality are attributable to what the memory retrieved.
    """

    name: str = "reader"

    @abstractmethod
    def answer(
        self, question: str, evidence: list[RetrievedEvidence], notes: list[str] | None = None
    ) -> ReaderOutput: ...
