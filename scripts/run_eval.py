"""Score every system against the judged pool and run the paired A/B tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from jobmatch import paths  # noqa: E402
from jobmatch.judge import load_judgments  # noqa: E402
from jobmatch.metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k  # noqa: E402
from jobmatch.stats import compare  # noqa: E402
from jobmatch.systems import add_hybrids  # noqa: E402

METRICS = {
    "recall@10": lambda r, g: recall_at_k(r, g, 10),
    "ndcg@10": lambda r, g: ndcg_at_k(r, g, 10),
    "precision@10": lambda r, g: precision_at_k(r, g, 10),
    "mrr@10": lambda r, g: mrr(r, g, 10),
}
A, B, ABLATION = "bm25", "two_tower", "minilm_zero_shot"
HYBRIDS = [f"hybrid_bm25+{B}", f"hybrid_bm25+{ABLATION}"]


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    sp = paths.split_paths(split)
    runs = json.loads((sp["reports"] / "runs.json").read_text())
    # Exploratory variants, defined after the confirmatory A/B was run (see README).
    runs = add_hybrids(runs)
    grades = load_judgments(sp["judgments"])
    qids = sorted(q for q in grades if any(g >= 2 for g in grades[q].values()))
    dropped = sorted(set(runs[A]) - set(qids))

    per_query = {s: {m: [] for m in METRICS} for s in runs}
    for q in qids:
        for s in runs:
            for m, fn in METRICS.items():
                per_query[s][m].append(fn(runs[s][q], grades[q]))

    summary = {s: {m: float(np.mean(v)) for m, v in per_query[s].items()} for s in runs}
    tests = {
        f"{B}_vs_{A}": {m: compare(per_query[A][m], per_query[B][m]) for m in METRICS},
        f"{ABLATION}_vs_{A}": {m: compare(per_query[A][m], per_query[ABLATION][m]) for m in METRICS},
        f"{B}_vs_{ABLATION}": {m: compare(per_query[ABLATION][m], per_query[B][m]) for m in METRICS},
        **{f"{h}_vs_{A}": {m: compare(per_query[A][m], per_query[h][m]) for m in METRICS} for h in HYBRIDS},
    }
    coverage = {s: float(np.mean([np.mean([d in grades[q] for d in runs[s][q][:10]]) for q in qids])) for s in runs}
    n_pairs = sum(len(grades[q]) for q in qids)
    n_rel = sum(sum(g >= 2 for g in grades[q].values()) for q in qids)
    out = {
        "n_queries": len(qids), "dropped_queries_no_relevant": dropped,
        "judged_pairs": n_pairs, "relevant_pairs": n_rel,
        "summary": summary, "tests": tests, "judged_coverage_at_10": coverage,
        "per_query": {s: {m: dict(zip(qids, v)) for m, v in per_query[s].items()} for s in runs},
    }
    out["split"] = split
    (sp["reports"] / "results.json").write_text(json.dumps(out, indent=2))
    write_markdown(out, sp["reports"])
    print((sp["reports"] / "results.md").read_text())


def write_markdown(out: dict, report_dir) -> None:
    s, t = out["summary"], out["tests"]
    lines = [
        f"# A/B results ({out['split']} split): BM25 (A) vs. two-tower (B)", "",
        f"{out['n_queries']} resume queries, {out['judged_pairs']} judged (resume, posting) pairs, "
        f"{out['relevant_pairs']} graded relevant (>= 2).", "",
        ("Pre-registered primary comparison (PREREGISTRATION.md): hybrid BM25+MiniLM vs. BM25 on Recall@10. "
         "All other comparisons are secondary." if out["split"] == "holdout" else
         "Confirmatory comparison is A vs. B. Hybrid rows are exploratory (defined after seeing A vs. B)."), "",
        "| Metric | A: BM25 | B: two-tower | MiniLM zero-shot | Hybrid BM25+two-tower | Hybrid BM25+MiniLM |",
        "|---|---|---|---|---|---|",
    ]
    for m in METRICS:
        lines.append(f"| {m} | {s[A][m]:.3f} | {s[B][m]:.3f} | {s[ABLATION][m]:.3f} | {s[HYBRIDS[0]][m]:.3f} | {s[HYBRIDS[1]][m]:.3f} |")
    cov = out["judged_coverage_at_10"]
    lines += ["", "Judged coverage of each system's top 10: " + ", ".join(f"{k} {v:.1%}" for k, v in cov.items())]
    holdout = out["split"] == "holdout"
    sections = [(f"{B}_vs_{A}", "B vs. A (replication)" if holdout else "B vs. A (confirmatory)"),
                (f"{ABLATION}_vs_{A}", "Zero-shot vs. A"), (f"{B}_vs_{ABLATION}", "B vs. zero-shot"),
                (f"{HYBRIDS[0]}_vs_{A}", "Hybrid BM25+two-tower vs. A" + ("" if holdout else " (exploratory)")),
                (f"{HYBRIDS[1]}_vs_{A}", "Hybrid BM25+MiniLM vs. A" + (" (PRE-REGISTERED PRIMARY)" if holdout else " (exploratory)"))]
    if holdout:
        sections = sections[-1:] + sections[:-1]
    for name, label in sections:
        lines += ["", f"## {label}", "",
                  "| Metric | Diff | 95% CI (diff) | Lift | 95% CI (lift) | W/L/T | p (perm) | p (Wilcoxon) |",
                  "|---|---|---|---|---|---|---|---|"]
        for m, r in t[name].items():
            lift = "n/a" if r["lift"] is None else f"{r['lift']:+.1%}"
            lines.append(
                f"| {m} | {r['diff']:+.3f} | [{r['diff_ci95'][0]:+.3f}, {r['diff_ci95'][1]:+.3f}] | {lift} | "
                f"[{r['lift_ci95'][0]:+.1%}, {r['lift_ci95'][1]:+.1%}] | {r['wins_b']}/{r['wins_a']}/{r['ties']} | "
                f"{r['p_permutation']:.4f} | {r['p_wilcoxon']:.4f} |"
            )
    (report_dir / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
