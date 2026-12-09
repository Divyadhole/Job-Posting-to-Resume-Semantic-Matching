"""Corpus construction from the LinkedIn job-postings dataset (Kaggle, mirrored on HF).

The evaluation corpus and the two-tower training pool are disjoint: no posting the
model is trained on can appear in the ranked results it is evaluated on.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import random
import re
from pathlib import Path

import pandas as pd

from .text import clean

DATASET_URL = (
    "https://huggingface.co/datasets/xanderios/linkedin-job-postings/resolve/main/job_postings.csv"
)

KEEP = [
    "job_id", "title", "description", "location", "formatted_experience_level",
    "formatted_work_type", "min_salary", "max_salary", "pay_period", "job_posting_url",
]


def load_raw(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, usecols=KEEP, dtype={"job_id": str})
    df["title"] = df["title"].map(clean)
    df["description"] = df["description"].map(clean)
    df = df[(df["description"].str.len() >= 300) & (df["title"].str.len() > 0)]
    # Many employers post the same template under many requisitions; keep one copy.
    df["_fp"] = df["description"].str[:400].str.lower().map(
        lambda s: hashlib.md5(re.sub(r"\W+", "", s).encode()).hexdigest()
    )
    df = df.drop_duplicates("_fp").drop(columns="_fp")
    return df.reset_index(drop=True)


def _record(row: pd.Series) -> dict:
    def num(v):
        return None if pd.isna(v) else float(v)

    return {
        "job_id": row["job_id"],
        "title": row["title"],
        "description": row["description"],
        "location": None if pd.isna(row["location"]) else row["location"],
        "experience_level": None if pd.isna(row["formatted_experience_level"]) else row["formatted_experience_level"],
        "work_type": None if pd.isna(row["formatted_work_type"]) else row["formatted_work_type"],
        "min_salary": num(row["min_salary"]),
        "max_salary": num(row["max_salary"]),
        "pay_period": None if pd.isna(row["pay_period"]) else row["pay_period"],
        "url": None if pd.isna(row["job_posting_url"]) else row["job_posting_url"],
    }


def split_corpus(df: pd.DataFrame, n_corpus: int, n_train: int, seed: int = 42):
    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    corpus = [_record(r) for _, r in shuffled.iloc[:n_corpus].iterrows()]
    train = [_record(r) for _, r in shuffled.iloc[n_corpus : n_corpus + n_train].iterrows()]
    return corpus, train


SECTION_RE = re.compile(
    r"(requirements|qualifications|what you.ll need|what you bring|you have|skills|experience)\s*:?",
    re.I,
)


def pseudo_resume(posting: dict, rng: random.Random) -> str:
    """Self-supervised 'query view' of a posting, shaped like a short resume summary.

    Uses the requirements section when it can find one, otherwise a random window,
    and includes the title only some of the time so the model cannot rely on
    exact title overlap.
    """
    desc = posting["description"]
    m = SECTION_RE.search(desc)
    if m and m.start() < len(desc) - 200:
        start = m.start()
    else:
        start = rng.randrange(0, max(1, len(desc) - 400))
    snippet = desc[start : start + 400]
    parts = []
    if rng.random() < 0.5:
        parts.append(posting["title"] + ".")
    if posting.get("experience_level") and rng.random() < 0.5:
        parts.append(f"{posting['experience_level']}.")
    parts.append(snippet)
    return " ".join(parts)


def write_jsonl_gz(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
