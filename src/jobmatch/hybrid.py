"""Reciprocal rank fusion of BM25 and a dense ranker (exploratory, added post hoc)."""
from __future__ import annotations


def rrf(*rankings: list[str], k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for i, doc in enumerate(ranking):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + i + 1)
    return sorted(scores, key=lambda d: -scores[d])
