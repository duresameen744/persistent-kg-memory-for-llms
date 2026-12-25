"""LLM providers and answer readers.

Providers (selected by ``LLMConfig.provider`` or the ``LLM_PROVIDER`` env var):

``mock``               deterministic offline stand-in for tests (never reported as an LLM result)
``extractive``         a SQuAD-trained extractive QA model (default; CPU-only, no API key)
``openai_compatible``  any ``/chat/completions`` endpoint: OpenAI, Groq, OpenRouter,
                       Together, vLLM, or Ollama (``http://localhost:11434/v1``)
``hf_local``           a local Hugging Face causal LM with a chat template
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Callable
from functools import lru_cache

import httpx

from kg_memory.core.config import LLMConfig
from kg_memory.core.exceptions import ConfigurationError, LLMError
from kg_memory.core.schemas import RetrievedEvidence
from kg_memory.llm.base import LLMClient, LLMResponse, Reader, ReaderOutput
from kg_memory.llm.prompt_templates import answer_messages, format_evidence

log = logging.getLogger(__name__)


class MockLLM(LLMClient):
    """Deterministic offline LLM.  Default behaviour: echo the first evidence line."""

    name = "mock"

    def __init__(self, responder: Callable[[list[dict[str, str]]], str] | None = None) -> None:
        self.responder = responder or self._echo_first_evidence
        self.calls = 0

    @staticmethod
    def _echo_first_evidence(messages: list[dict[str, str]]) -> str:
        content = messages[-1]["content"]
        m = re.search(r"^\[1\] (.+)$", content, flags=re.MULTILINE)
        return m.group(1)[:80] if m else "unknown"

    def generate(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> LLMResponse:
        self.calls += 1
        text = self.responder(messages)
        prompt_tokens = sum(len(m["content"].split()) for m in messages)
        return LLMResponse(text=text, prompt_tokens=prompt_tokens, completion_tokens=len(text.split()), model="mock")


class OpenAICompatibleClient(LLMClient):
    """Minimal ``/chat/completions`` client with retries for 429/5xx and timeouts."""

    name = "openai_compatible"

    def __init__(self, config: LLMConfig, transport: httpx.BaseTransport | None = None) -> None:
        if not config.base_url:
            raise ConfigurationError("openai_compatible provider needs LLM_BASE_URL / llm.base_url")
        self.config = config
        api_key = os.getenv(config.api_key_env, "")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = httpx.Client(
            base_url=config.base_url.rstrip("/"), headers=headers, timeout=config.timeout_s, transport=transport
        )

    def generate(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> LLMResponse:
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": max_tokens or self.config.max_tokens,
        }
        last_error: Exception | None = None
        for attempt in range(self.config.max_retries):
            start = time.perf_counter()
            try:
                resp = self.client.post("/chat/completions", json=payload)
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError("retryable", request=resp.request, response=resp)
                resp.raise_for_status()
                data = resp.json()
                text = data["choices"][0]["message"]["content"] or ""
                usage = data.get("usage") or {}
                return LLMResponse(
                    text=text.strip(),
                    prompt_tokens=int(usage.get("prompt_tokens", 0)),
                    completion_tokens=int(usage.get("completion_tokens", 0)),
                    latency_s=time.perf_counter() - start,
                    model=self.config.model,
                )
            except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                last_error = exc
                log.warning("LLM call failed (attempt %d/%d): %s", attempt + 1, self.config.max_retries, exc)
                time.sleep(min(2**attempt, 8))
        raise LLMError(f"LLM request failed after {self.config.max_retries} attempts: {last_error}")


@lru_cache(maxsize=2)
def _load_causal_lm(model_name: str):  # type: ignore[no-untyped-def]
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    return tok, model


class HFLocalClient(LLMClient):
    """Greedy generation with a local Hugging Face chat model on CPU."""

    name = "hf_local"

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    def generate(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> LLMResponse:
        import torch

        tok, model = _load_causal_lm(self.config.model)
        start = time.perf_counter()
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_tokens or self.config.max_tokens,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        new_tokens = out[0, inputs["input_ids"].shape[1] :]
        return LLMResponse(
            text=tok.decode(new_tokens, skip_special_tokens=True).strip(),
            prompt_tokens=int(inputs["input_ids"].shape[1]),
            completion_tokens=int(new_tokens.shape[0]),
            latency_s=time.perf_counter() - start,
            model=self.config.model,
        )


class GenerativeReader(Reader):
    """Answer with an LLM prompted with the numbered evidence."""

    def __init__(self, llm: LLMClient, max_tokens: int = 64) -> None:
        self.llm = llm
        self.max_tokens = max_tokens
        self.name = f"generative:{llm.name}"

    def answer(self, question: str, evidence: list[RetrievedEvidence], notes: list[str] | None = None) -> ReaderOutput:
        resp = self.llm.generate(answer_messages(question, evidence, notes), max_tokens=self.max_tokens)
        text = resp.text.strip()
        flagged = text.upper().startswith("CONFLICT")
        return ReaderOutput(
            answer=text,
            conflict_flagged=flagged,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
        )


@lru_cache(maxsize=2)
def _load_qa_model(model_name: str):  # type: ignore[no-untyped-def]
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForQuestionAnswering.from_pretrained(model_name)
    model.eval()
    return tok, model


def extract_span(
    question: str, context: str, model_name: str, max_answer_tokens: int = 24, max_len: int = 512, stride: int = 128
) -> tuple[str, float, int]:
    """Best answer span over sliding windows of ``context`` (SQuAD-style decoding).

    Returns ``(answer, score, n_input_tokens)``.  Implemented directly on the
    model because transformers >= 5 no longer ships the question-answering pipeline.
    """
    import torch

    tok, model = _load_qa_model(model_name)
    enc = tok(
        question,
        context,
        truncation="only_second",
        max_length=max_len,
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=True,
        return_tensors="pt",
    )
    offsets = enc.pop("offset_mapping")
    enc.pop("overflow_to_sample_mapping", None)
    n_tokens = len(tok(question, context)["input_ids"])
    with torch.no_grad():
        out = model(**{k: v for k, v in enc.items() if k in ("input_ids", "attention_mask")})
    best = ("", float("-inf"))
    for w in range(out.start_logits.shape[0]):
        seq_ids = enc.sequence_ids(w)
        ctx = [i for i, sid in enumerate(seq_ids) if sid == 1]
        if not ctx:
            continue
        lo, hi = ctx[0], ctx[-1]
        start_logits = out.start_logits[w, lo : hi + 1]
        end_logits = out.end_logits[w, lo : hi + 1]
        scores = start_logits[:, None] + end_logits[None, :]
        n = scores.shape[0]
        mask = (
            torch.ones(n, n, dtype=torch.bool)
            .triu()
            .logical_and(torch.ones(n, n, dtype=torch.bool).tril(max_answer_tokens - 1))
        )
        scores = scores.masked_fill(~mask, float("-inf"))
        flat = int(torch.argmax(scores))
        si, ei = divmod(flat, n)
        score = float(scores[si, ei])
        if score > best[1]:
            start_char = int(offsets[w, lo + si, 0])
            end_char = int(offsets[w, lo + ei, 1])
            best = (context[start_char:end_char], score)
    return best[0], best[1], n_tokens


class ExtractiveReader(Reader):
    """Select an answer span from the evidence with a SQuAD-trained QA model.

    This is a deterministic, LLM-free reader: it cannot abstain, reason over
    dates or flag conflicts by itself.  Conflict flags therefore come only from
    the memory system (``notes``), and answer metrics measure what the
    retrieved context makes *extractable*.
    """

    def __init__(self, model: str = "distilbert/distilbert-base-cased-distilled-squad") -> None:
        self.model_name = model
        self.name = f"extractive:{model.split('/')[-1]}"

    def count_tokens(self, text: str) -> int:
        """Sub-word tokens of ``text`` under the reader's own tokenizer (for context budgets)."""
        tok, _model = _load_qa_model(self.model_name)
        return len(tok(text, add_special_tokens=False)["input_ids"])

    def answer(self, question: str, evidence: list[RetrievedEvidence], notes: list[str] | None = None) -> ReaderOutput:
        context = format_evidence(evidence) if evidence else ""
        if not context.strip():
            return ReaderOutput(answer="", conflict_flagged=bool(notes))
        span, _score, n_tokens = extract_span(question, context, self.model_name)
        answer = re.sub(r"^\[\d+\]\s*", "", span).strip(" .,;()[]")
        return ReaderOutput(answer=answer, conflict_flagged=bool(notes), prompt_tokens=n_tokens)


def create_llm(config: LLMConfig) -> LLMClient:
    if config.provider == "mock":
        return MockLLM()
    if config.provider == "openai_compatible":
        return OpenAICompatibleClient(config)
    if config.provider == "hf_local":
        return HFLocalClient(config)
    raise ConfigurationError(f"provider {config.provider!r} is not a generative LLM")


def create_reader(config: LLMConfig) -> Reader:
    if config.provider == "extractive":
        return ExtractiveReader(config.model)
    return GenerativeReader(create_llm(config), max_tokens=config.max_tokens)
