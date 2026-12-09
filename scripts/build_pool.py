"""Rank the corpus with every system and write the blind judging pool."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jobmatch import paths  # noqa: E402
from jobmatch.judge import build_pool  # noqa: E402
from jobmatch.systems import load_corpus, load_queries, load_systems, run_all  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=15)
    args = ap.parse_args()

    corpus, queries = load_corpus(), load_queries()
    runs = run_all(load_systems(corpus), corpus, queries)
    (paths.REPORTS / "runs.json").write_text(json.dumps(runs))
    pool = build_pool(runs, args.depth)
    paths.POOL.parent.mkdir(parents=True, exist_ok=True)
    with paths.POOL.open("w") as f:
        for qid, jids in pool.items():
            for jid in jids:
                f.write(json.dumps({"query_id": qid, "job_id": jid}) + "\n")
    sizes = [len(v) for v in pool.values()]
    print(f"pool: {sum(sizes)} pairs over {len(pool)} queries (min {min(sizes)}, max {max(sizes)} per query)")


if __name__ == "__main__":
    main()
