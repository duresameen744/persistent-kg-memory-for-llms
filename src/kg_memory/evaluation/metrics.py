"""Evaluation metrics.

Answer metrics follow the SQuAD conventions (lower-case, strip punctuation and
articles).  Retrieval metrics use binary relevance over *memory items* (turns,
paragraphs, statements) and a ranked list produced by each system.
"""

from __future__ import annotations

import math
import random
import re
import string
from collections import Counter
from collections.abc import Callable, Sequence

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation)


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in _PUNCT)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def exact_match(prediction: str, golds: Sequence[str]) -> float:
    p = normalize_answer(prediction)
    return float(any(p == normalize_answer(g) for g in golds)) if golds else 0.0


def token_f1(prediction: str, golds: Sequence[str]) -> float:
    def f1(pred: str, gold: str) -> float:
        p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
        if not p or not g:
            return float(p == g)
        common = Counter(p) & Counter(g)
        same = sum(common.values())
        if same == 0:
            return 0.0
        precision, recall = same / len(p), same / len(g)
        return 2 * precision * recall / (precision + recall)

    return max((f1(prediction, g) for g in golds), default=0.0)


def contains_answer(prediction: str, golds: Sequence[str]) -> float:
    """1 if a normalised gold answer occurs inside the normalised prediction (lenient)."""
    p = normalize_answer(prediction)
    return float(any(normalize_answer(g) and normalize_answer(g) in p for g in golds))


def answer_in_evidence(evidence_text: str, golds: Sequence[str]) -> float:
    """1 if any gold answer string appears in the retrieved evidence (answerability)."""
    return contains_answer(evidence_text, golds)


# --- retrieval ---------------------------------------------------------------------------------
def precision_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    return sum(1 for d in ranked[:k] if d in relevant) / k


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def hit_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    return float(bool(set(ranked[:k]) & relevant))


def recall_all_groups_at_k(ranked: Sequence[str], groups: Sequence[Sequence[str]], k: int) -> float:
    """1 if every evidence group (e.g. each hop of a multi-hop chain) has a member in the top k."""
    top = set(ranked[:k])
    groups = [g for g in groups if g]
    return float(bool(groups) and all(top.intersection(g) for g in groups))


def reciprocal_rank(ranked: Sequence[str], relevant: set[str]) -> float:
    for i, d in enumerate(ranked, start=1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal > 0 else 0.0


# --- contradiction detection --------------------------------------------------------------------
def precision_recall_f1(predicted: set, gold: set) -> dict[str, float]:
    tp = len(predicted & gold)
    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "n_pred": len(predicted), "n_gold": len(gold)}


# --- uncertainty ---------------------------------------------------------------------------------
def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
    stat: Callable | None = None,
) -> tuple[float, float, float]:
    """Mean and percentile bootstrap (1-alpha) confidence interval."""
    vals = list(values)
    if not vals:
        return (float("nan"),) * 3  # type: ignore[return-value]
    stat = stat or (lambda xs: sum(xs) / len(xs))
    rng = random.Random(seed)
    boots = sorted(stat([vals[rng.randrange(len(vals))] for _ in vals]) for _ in range(n_boot))
    lo = boots[int((alpha / 2) * n_boot)]
    hi = boots[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return stat(vals), lo, hi


def paired_bootstrap_pvalue(a: Sequence[float], b: Sequence[float], n_boot: int = 2000, seed: int = 0) -> float:
    """Two-sided paired bootstrap p-value for mean(a) - mean(b) (same questions, same order)."""
    if len(a) != len(b) or not a:
        raise ValueError("paired samples must be non-empty and of equal length")
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    observed = sum(diffs) / len(diffs)
    centred = [d - observed for d in diffs]
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_boot):
        sample = [centred[rng.randrange(len(centred))] for _ in centred]
        if abs(sum(sample) / len(sample)) >= abs(observed):
            extreme += 1
    return (extreme + 1) / (n_boot + 1)
