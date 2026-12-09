"""Download the LinkedIn postings dataset and build the eval corpus + training pool."""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jobmatch import paths  # noqa: E402
from jobmatch.data import DATASET_URL, load_raw, split_corpus, write_jsonl_gz  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=paths.RAW_CSV)
    ap.add_argument("--n-corpus", type=int, default=1500)
    ap.add_argument("--n-train", type=int, default=24000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not args.csv.exists():
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {DATASET_URL}")
        urllib.request.urlretrieve(DATASET_URL, args.csv)

    df = load_raw(args.csv)
    corpus, train = split_corpus(df, args.n_corpus, args.n_train, args.seed)
    write_jsonl_gz(paths.CORPUS, corpus)
    write_jsonl_gz(paths.TRAIN_PAIRS, train)
    print(f"clean postings: {len(df)} | eval corpus: {len(corpus)} | training pool: {len(train)}")


if __name__ == "__main__":
    main()
