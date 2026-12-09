# Job-Posting-to-Resume Semantic Matching: A/B Test vs. Keyword Baseline

An offline A/B evaluation of two ways to match a resume to job postings:

- **Variant A: keyword baseline.** Okapi BM25 over each posting's title and full description.
- **Variant B: two-tower semantic matcher.** A frozen `all-MiniLM-L6-v2` encoder under two trained projection towers (query tower and posting tower). The towers use the same block design as my [two-tower-retrieval-system](https://github.com/Divyadhole/two-tower-retrieval-system), and here they are actually trained on 22.8k job postings.

Both variants rank the same 1,500 real LinkedIn postings for 30 resume profiles. Graded relevance labels come from an LLM judge working on a blind, pooled candidate set. The comparison is paired by query, with bootstrap confidence intervals and permutation tests.

## Headline result

**The pre-registered hypothesis failed: the two-tower matcher did not beat BM25. BM25 won, and the gap is significant.**

| Metric (30 queries) | A: BM25 | B: two-tower | MiniLM zero-shot | Hybrid BM25 + two-tower* | Hybrid BM25 + MiniLM* |
|---|---|---|---|---|---|
| Recall@10 | **0.574** | 0.501 | 0.539 | 0.615 | **0.651** |
| nDCG@10 | 0.718 | 0.629 | 0.656 | **0.776** | 0.764 |
| Precision@10 | 0.550 | 0.473 | 0.513 | 0.587 | **0.613** |
| MRR@10 | 0.917 | 0.883 | 0.871 | **0.967** | 0.936 |

\*Exploratory. I defined the hybrids after seeing the A vs. B result, so they have not been confirmed (see [Limitations](#limitations-and-honest-caveats)).

**Confirmatory test, B vs. A:**
- Recall@10: −0.073, 95% CI [−0.131, −0.014], relative lift −12.7% [−22.5%, −2.5%]. Permutation p = 0.026; Wilcoxon p = 0.030. BM25 won 17 queries, B won 6, and 7 tied.
- nDCG@10: −0.089 (p = 0.022).

**Exploratory, hybrid vs. A:**
- Reciprocal-rank fusion of BM25 with MiniLM raised Recall@10 from 0.574 to 0.651: +13.4%, 95% CI [+3.1%, +25.2%], p = 0.021.
- Fusion of BM25 with the two-tower model raised nDCG@10 from 0.718 to 0.776: +8.0% [+2.9%, +14.1%], p = 0.005.

The full tables are in [reports/results.md](reports/results.md), and per-query numbers are in [reports/results.json](reports/results.json).

### Why semantic-only lost
- **Resume summaries are dense with exact keywords.** Credentials and tools such as CDL, ACLS, NetSuite, Procore, Splunk and Terraform pin down the occupation, and BM25 matches them exactly. Dense embeddings blur them. The largest losses were Registered Nurse (BM25 0.38 vs. B 0.04), Truck driver (0.88 vs. 0.50) and DevOps (0.70 vs. 0.40).
- **Semantic matching wins where the wording differs.** Customer service rep (0.22 → 0.56), physical therapist (0.50 → 0.75), UX designer, executive assistant and the entry-level analyst all improved. In the demo, a teacher moving into instructional design gets "Instructional Designer" as the #1 two-tower result. BM25 returns only teaching jobs.
- **The trained towers overfit to a self-supervised proxy task.** On held-out pairs, in-batch Recall@1 went from 0.782 to 0.798, but that proxy (a posting's requirements section → the posting) did not carry over to real resume queries. The towers ended up below the untuned encoder (Recall@10 0.501 vs. 0.539; not significant, p = 0.18).
- The two signals fail on different queries, which is why fusing them helps.

## Method

```
LinkedIn postings (Kaggle, 33k) ─┬─ 1,500  eval corpus  ─┐
   clean + dedupe → 25.9k        └─ 24,000 training pool  │  disjoint
                                         │                │
                     pseudo-resume ↔ posting pairs        │
                     InfoNCE on two-tower heads           │
                                         ▼                ▼
30 resume profiles ──► BM25 / two-tower / MiniLM ──► top-15 from each ──► union pool (920 pairs)
                                                                              │ shuffled, system-blind
                                                                              ▼
                                                              LLM judge, 0–3 graded relevance
                                                                              ▼
                                         Recall/nDCG/P/MRR@10 ─► paired bootstrap + permutation test
```

- **Data.** [LinkedIn Job Postings](https://huggingface.co/datasets/xanderios/linkedin-job-postings) (MIT; a mirror of the Kaggle dataset). Postings with descriptions under 300 characters are dropped, and employer templates are deduplicated by description fingerprint. The eval corpus and the training pool are disjoint, so no evaluated posting was seen in training.
- **Queries.** 30 synthetic resume summaries in [data/resume_queries.jsonl](data/resume_queries.jsonl), covering tech, healthcare, trades, logistics, finance, sales, education, legal and hospitality. I wrote them before running any system.
- **Two-tower training.** Each tower is `x + MLP(x)` followed by L2 normalisation, where the MLP is Linear-ReLU-LayerNorm-Dropout-Linear initialised to zero so training starts from the pretrained geometry. Training uses symmetric InfoNCE with a learned temperature and in-batch negatives, 8 epochs at batch size 256, on CPU in about 1 minute after encoding. The query side is a resume-shaped view of a posting: its requirements section, with the title included half the time.
- **Ground truth.** TREC-style pooling: the top-15 from each of the three systems, unioned per query, gives 920 (resume, posting) pairs, 24–38 per query. Pairs are shuffled and the judge never sees which system retrieved a posting or at what rank. The rubric is in [src/jobmatch/judge.py](src/jobmatch/judge.py); a grade of 2 or more counts as relevant, and 312 of the 920 pairs met it. The judge was Claude Opus 5.5 (`claude-opus-5-5`), run as Claude Code subagents with the same rubric and fields. `make judge` reruns the labeling through the Anthropic API with structured outputs. All judgments and reasons are in [data/labels/judgments.jsonl](data/labels/judgments.jsonl).
- **Statistics.** Each query is one paired unit. Reported: a 10k-resample paired bootstrap (CI on the difference and on the relative lift), a 100k-sample sign-flip permutation test, Wilcoxon signed-rank, and win/loss/tie counts.

## Limitations and honest caveats
- **This is an offline A/B over 30 queries, not an online experiment with users.** "Significant" here means the per-query paired difference is unlikely under the null hypothesis.
- **The hybrid gains are post hoc.** Confirming them needs a fresh, held-out set of resume queries judged the same way, with the hybrid declared as the primary variant up front. That is the next step.
- **The labels come from one LLM judge with no human agreement check yet.** Hand-labeling a sample of about 100 pairs and reporting Cohen's κ against the judge would close that gap.
- **Pooled recall only counts relevant postings that some system surfaced in its top 15.** Relevant postings that no system found are invisible. 97% or more of every reported system's top 10 is judged.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
make install
make corpus      # downloads ~135 MB CSV, builds corpus + training pool
make train       # two-tower heads -> models/two_tower.pt
make pool        # rank with every system, write blind judging pool
make judge       # LLM-as-judge (Anthropic credentials: `ant auth login` or ANTHROPIC_API_KEY)
make eval        # reports/results.md + results.json
make test
make demo        # http://localhost:8000 — paste a resume, compare both rankers side by side
```

The trained weights (`models/two_tower.pt`), the eval corpus and all judgments are committed, so `make pool && make eval` and `make demo` work without retraining or relabeling.

### Deploying the demo
The `Dockerfile` serves the app on port 7860, which matches Hugging Face Spaces (Docker SDK) and works on Render and Fly.io. The image bundles the encoder and the 1,500-posting corpus, and corpus embeddings are computed at startup (about 15 s on CPU).

## Layout
```
src/jobmatch/   bm25.py · two_tower.py · hybrid.py · judge.py · metrics.py · stats.py · data.py · systems.py
scripts/        build_corpus · train_two_tower · build_pool · run_judging · run_eval
app/            FastAPI demo + single-page UI
data/           resume_queries.jsonl · corpus.jsonl.gz · labels/{pool,judgments}.jsonl
reports/        results.md · results.json · runs.json · training.json
```
