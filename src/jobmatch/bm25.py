"""Variant A: keyword baseline (Okapi BM25 over title + full description)."""
from __future__ import annotations

import numpy as np
from rank_bm25 import BM25Okapi

from .text import doc_text, tokenize


class BM25Matcher:
    name = "bm25"

    def __init__(self, postings: list[dict], k1: float = 1.5, b: float = 0.75) -> None:
        self.postings = postings
        # Title is repeated so a matching job title counts for more than a passing mention.
        docs = [tokenize(f"{p['title']} {p['title']} {doc_text(p)}") for p in postings]
        self.index = BM25Okapi(docs, k1=k1, b=b)

    def scores(self, resume: str) -> np.ndarray:
        return np.asarray(self.index.get_scores(tokenize(resume)), dtype=np.float32)

    def rank(self, resume: str, k: int = 10) -> list[tuple[int, float]]:
        s = self.scores(resume)
        top = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in top]
