"""Prompt templates (kept in one place so that every system uses identical wording)."""

from __future__ import annotations

from kg_memory.core.schemas import RetrievedEvidence

ANSWER_SYSTEM = (
    "You answer questions about a user's long-term memory using ONLY the numbered evidence. "
    "Facts may carry validity dates; prefer facts marked current unless the question asks about "
    "the past or a specific date. If the evidence gives conflicting values for what is asked, "
    "begin your answer with 'CONFLICT:' and list the values. If the evidence does not contain "
    "the answer, reply 'unknown'. Answer with a short phrase, not a sentence."
)

EXTRACTION_SYSTEM = (
    "Extract factual triples from the text. Return ONLY a JSON list of objects with keys "
    "'subject', 'predicate', 'object', 'assertion'. 'assertion' is 'state' (currently true), "
    "'change' (became true now, e.g. moved/joined) or 'past' (no longer true). "
    "Prefer these predicates when they fit: {predicates}."
)


def format_evidence(evidence: list[RetrievedEvidence], notes: list[str] | None = None) -> str:
    lines = [f"[{i}] {e.text}" for i, e in enumerate(evidence, start=1)]
    if notes:
        lines.extend(f"NOTE: {n}" for n in notes)
    return "\n".join(lines) if lines else "(no evidence)"


def answer_messages(
    question: str, evidence: list[RetrievedEvidence], notes: list[str] | None = None
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": ANSWER_SYSTEM},
        {"role": "user", "content": f"Evidence:\n{format_evidence(evidence, notes)}\n\nQuestion: {question}\nAnswer:"},
    ]


def extraction_messages(text: str, predicates: list[str]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": EXTRACTION_SYSTEM.format(predicates=", ".join(predicates))},
        {"role": "user", "content": text},
    ]
