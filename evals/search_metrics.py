"""Ranking metrics for the search eval. ``ranked`` is a result list, best first; ``relevant``
maps each document that answers the query to its gain (1 unless graded)."""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence


def ndcg(ranked: Sequence[Hashable], relevant: Mapping[Hashable, int], k: int = 10) -> float:
    """Normalised discounted cumulative gain: 1.0 when the top ``k`` is the best possible."""
    gain = sum(relevant.get(doc, 0) / math.log2(i + 2) for i, doc in enumerate(ranked[:k]))
    ideal = sum(
        g / math.log2(i + 2) for i, g in enumerate(sorted(relevant.values(), reverse=True)[:k])
    )
    return gain / ideal if ideal else 0.0


def reciprocal_rank(
    ranked: Sequence[Hashable], relevant: Mapping[Hashable, int], k: int = 10
) -> float:
    """1 / rank of the first relevant result within the top ``k``, else 0."""
    for i, doc in enumerate(ranked[:k]):
        if relevant.get(doc, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def recall(ranked: Sequence[Hashable], relevant: Mapping[Hashable, int], k: int = 10) -> float:
    """Share of the relevant documents found in the top ``k``, out of as many as fit there."""
    wanted = min(len(relevant), k)
    found = sum(1 for doc in ranked[:k] if relevant.get(doc, 0) > 0)
    return found / wanted if wanted else 0.0


def precision(ranked: Sequence[Hashable], relevant: Mapping[Hashable, int], k: int = 10) -> float:
    """Share of the returned top ``k`` that is relevant (an empty list is not penalised)."""
    top = ranked[:k]
    return sum(1 for doc in top if relevant.get(doc, 0) > 0) / len(top) if top else 1.0


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]
