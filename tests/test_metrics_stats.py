import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from jobmatch.bm25 import BM25Matcher
from jobmatch.judge import build_pool
from jobmatch.metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k
from jobmatch.stats import compare


GRADES = {"a": 3, "b": 2, "c": 1, "d": 0, "e": 2}


def test_recall_counts_only_grade_two_and_up():
    assert recall_at_k(["a", "c", "d"], GRADES, 10) == 1 / 3
    assert recall_at_k(["a", "b", "e"], GRADES, 10) == 1.0
    assert recall_at_k(["a"], {"x": 1}, 10) is None


def test_precision_mrr_ndcg():
    assert precision_at_k(["c", "a"], GRADES, 2) == 0.5
    assert mrr(["c", "d", "b"], GRADES) == 1 / 3
    assert ndcg_at_k(["a", "b", "e", "c"], GRADES, 4) == 1.0
    assert ndcg_at_k(["d", "c"], GRADES, 2) < 0.2


def test_pool_is_union_without_duplicates():
    pool = build_pool({"s1": {"q": ["a", "b", "c"]}, "s2": {"q": ["c", "d", "e"]}}, depth=2)
    assert sorted(pool["q"]) == ["a", "b", "c", "d"]


def test_compare_detects_clear_improvement_and_null():
    rng = np.random.default_rng(0)
    a = rng.uniform(0.2, 0.5, 30)
    out = compare(list(a), list(a + 0.2))
    assert out["p_permutation"] < 0.001 and out["diff_ci95"][0] > 0
    same = compare(list(a), list(a))
    assert same["p_permutation"] == 1.0 and same["diff"] == 0


def test_bm25_ranks_keyword_match_first():
    docs = [
        {"job_id": "1", "title": "Registered Nurse", "description": "Telemetry unit nurse, BLS ACLS required."},
        {"job_id": "2", "title": "Software Engineer", "description": "Java Spring Boot microservices."},
    ]
    m = BM25Matcher(docs)
    assert m.rank("nurse with ACLS", 1)[0][0] == 0
