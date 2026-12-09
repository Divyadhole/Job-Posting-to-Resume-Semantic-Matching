# Pre-registration: confirmatory test of hybrid retrieval

Committed before any system was run on the held-out queries. The git history shows that this file and `data/resume_queries_holdout.jsonl` exist before `reports/holdout/`.

## Background
On the 30 development queries (`data/resume_queries.jsonl`), the pre-planned comparison (two-tower vs. BM25) failed: BM25 won. Two reciprocal-rank-fusion hybrids looked better than BM25, but I defined them after seeing those results, so they are only exploratory.

## Hypothesis
On new resume queries, reciprocal rank fusion of BM25 and MiniLM zero-shot embeddings (`hybrid_bm25+minilm_zero_shot`, RRF k = 60) has higher mean Recall@10 than BM25 alone.

## Fixed before running
- **Queries:** the 30 new profiles in `data/resume_queries_holdout.jsonl` (h01–h30), written before any system ranked them. None duplicate a development persona.
- **Corpus:** the same 1,500 postings (`data/corpus.jsonl.gz`).
- **Systems:** frozen as committed. No retraining, no RRF k tuning, and no query edits after ranking.
- **Primary comparison:** `hybrid_bm25+minilm_zero_shot` (B) vs. `bm25` (A).
- **Primary metric:** Recall@10, with relevant meaning judge grade ≥ 2.
- **Test:** two-sided paired sign-flip permutation test on per-query Recall@10 differences (100k permutations), α = 0.05. Effect size: relative lift with a 95% paired-bootstrap CI (10k resamples).
- **Queries excluded:** only those with no relevant posting in the pool. Every exclusion will be reported.
- **Labels:** pooled top-15 from bm25, two_tower, minilm_zero_shot and both hybrids, deduplicated and shuffled. Same blind 0–3 rubric (`src/jobmatch/judge.py`), same judge model (Claude Opus 5.5).

## Secondary (reported, not used for the confirmatory claim)
- nDCG@10, Precision@10 and MRR@10 for the same comparison.
- `hybrid_bm25+two_tower` vs. `bm25`.
- `two_tower` vs. `bm25`, as a replication of the development-set result.

## Outcome rule
- **p < 0.05 with a positive lift:** the claim "hybrid improves Recall@10 over BM25" is confirmed on held-out queries.
- **Otherwise:** it is not confirmed, and the README says so.
