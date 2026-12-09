"""Load the corpus and all matchers once (cached item embeddings)."""
from __future__ import annotations

import numpy as np

from . import paths
from .bm25 import BM25Matcher
from .hybrid import rrf
from .data import read_jsonl
from .text import doc_text
from .two_tower import DOC_CHARS, BaseEmbeddingMatcher, TwoTowerMatcher, encode_base, load_model


def load_corpus() -> list[dict]:
    return read_jsonl(paths.CORPUS)


def load_queries(split: str = "dev") -> list[dict]:
    return read_jsonl(paths.split_paths(split)["queries"])


def corpus_base_embeddings(corpus: list[dict]) -> np.ndarray:
    cache = paths.MODELS / "corpus_base_embeddings.npy"
    if cache.exists():
        emb = np.load(cache)
        if len(emb) == len(corpus):
            return emb
    emb = encode_base([doc_text(p, DOC_CHARS) for p in corpus])
    paths.MODELS.mkdir(exist_ok=True)
    np.save(cache, emb)
    return emb


def load_systems(corpus: list[dict]) -> dict:
    base = corpus_base_embeddings(corpus)
    return {
        "bm25": BM25Matcher(corpus),
        "two_tower": TwoTowerMatcher(corpus, load_model(paths.TOWER_WEIGHTS), base),
        "minilm_zero_shot": BaseEmbeddingMatcher(corpus, base),
    }


def run_all(systems: dict, corpus: list[dict], queries: list[dict], k: int = 100) -> dict[str, dict[str, list[str]]]:
    runs: dict[str, dict[str, list[str]]] = {}
    for name, m in systems.items():
        runs[name] = {q["query_id"]: [corpus[i]["job_id"] for i, _ in m.rank(q["resume"], k)] for q in queries}
    return runs


def add_hybrids(runs: dict[str, dict[str, list[str]]]) -> dict[str, dict[str, list[str]]]:
    for dense in ("two_tower", "minilm_zero_shot"):
        runs[f"hybrid_bm25+{dense}"] = {q: rrf(runs["bm25"][q], runs[dense][q]) for q in runs["bm25"]}
    return runs
