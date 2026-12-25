"""Hybrid retrieval: fuse graph and vector rankings with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from collections import defaultdict


def reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = 60, weights: list[float] | None = None
) -> list[tuple[str, float]]:
    """RRF (Cormack et al., 2009): ``score(d) = sum_r w_r / (k + rank_r(d))``, ranks from 1.

    Ties are broken by the first ranking in which the document appears, then by id,
    so the fused order is deterministic.
    """
    weights = weights or [1.0] * len(rankings)
    scores: dict[str, float] = defaultdict(float)
    first_seen: dict[str, tuple[int, int]] = {}
    for r_idx, (ranking, weight) in enumerate(zip(rankings, weights, strict=True)):
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] += weight / (k + rank)
            first_seen.setdefault(doc, (r_idx, rank))
    return sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]], kv[0]))
