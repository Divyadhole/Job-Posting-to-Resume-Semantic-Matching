"""Grade every pooled (resume, posting) pair with Claude as judge. Resumable."""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import anthropic  # noqa: E402

from jobmatch import paths  # noqa: E402
from jobmatch.judge import JUDGE_MODEL, judge_pair, load_judgments  # noqa: E402
from jobmatch.systems import load_corpus, load_queries  # noqa: E402


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    sp = paths.split_paths(split)
    client = anthropic.Anthropic()
    corpus = {p["job_id"]: p for p in load_corpus()}
    queries = {q["query_id"]: q for q in load_queries(split)}
    done = load_judgments(sp["judgments"])
    todo = [json.loads(l) for l in sp["pool"].read_text().splitlines() if l.strip()]
    todo = [t for t in todo if t["job_id"] not in done.get(t["query_id"], {})]
    print(f"{len(todo)} pairs to judge with {JUDGE_MODEL}")

    def work(t):
        j = judge_pair(client, queries[t["query_id"]]["resume"], corpus[t["job_id"]])
        return {**t, "grade": j.grade, "reason": j.reason, "judge": JUDGE_MODEL}

    with ThreadPoolExecutor(8) as ex, sp["judgments"].open("a") as f:
        for i, row in enumerate(ex.map(work, todo), 1):
            f.write(json.dumps(row) + "\n")
            if i % 50 == 0:
                print(f"  {i}/{len(todo)}")


if __name__ == "__main__":
    main()
