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
