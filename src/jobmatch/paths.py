from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW_CSV = DATA / "raw" / "job_postings.csv"
CORPUS = DATA / "corpus.jsonl.gz"
TRAIN_PAIRS = DATA / "train_pairs.jsonl.gz"
QUERIES = DATA / "resume_queries.jsonl"
POOL = DATA / "labels" / "pool.jsonl"
JUDGMENTS = DATA / "labels" / "judgments.jsonl"
MODELS = ROOT / "models"
TOWER_WEIGHTS = MODELS / "two_tower.pt"
ITEM_EMBEDDINGS = MODELS / "item_embeddings.npy"
REPORTS = ROOT / "reports"


def split_paths(split: str = "dev") -> dict:
    """Queries / pool / judgments / report dir for the dev or holdout split."""
    if split == "dev":
        return {"queries": QUERIES, "pool": POOL, "judgments": JUDGMENTS, "reports": REPORTS}
    return {
        "queries": DATA / f"resume_queries_{split}.jsonl",
        "pool": DATA / "labels" / f"{split}_pool.jsonl",
        "judgments": DATA / "labels" / f"{split}_judgments.jsonl",
        "reports": REPORTS / split,
    }
