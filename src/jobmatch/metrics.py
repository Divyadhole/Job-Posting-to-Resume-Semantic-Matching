"""Ranking metrics over graded relevance labels (0-3). 'Relevant' means grade >= 2."""
from __future__ import annotations

import math

REL_THRESHOLD = 2


def recall_at_k(ranked: list[str], grades: dict[str, int], k: int = 10) -> float | None:
    relevant = {d for d, g in grades.items() if g >= REL_THRESHOLD}
    if not relevant:
        return None
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def precision_at_k(ranked: list[str], grades: dict[str, int], k: int = 10) -> float:
    return sum(grades.get(d, 0) >= REL_THRESHOLD for d in ranked[:k]) / k


def mrr(ranked: list[str], grades: dict[str, int], k: int = 10) -> float:
    for i, d in enumerate(ranked[:k], 1):
        if grades.get(d, 0) >= REL_THRESHOLD:
            return 1 / i
    return 0.0


def ndcg_at_k(ranked: list[str], grades: dict[str, int], k: int = 10) -> float | None:
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    if idcg == 0:
        return None
    dcg = sum((2 ** grades.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    return dcg / idcg
