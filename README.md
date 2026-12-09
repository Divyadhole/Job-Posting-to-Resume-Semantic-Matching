# Job-Posting-to-Resume Semantic Matching: A/B Test vs. Keyword Baseline

An offline A/B evaluation of two ways to match a resume to job postings:

- **Variant A: keyword baseline.** Okapi BM25 over each posting's title and full description.
- **Variant B: two-tower semantic matcher.** A frozen `all-MiniLM-L6-v2` encoder under two trained projection towers (query tower and posting tower). The towers use the same block design as my [two-tower-retrieval-system](https://github.com/Divyadhole/two-tower-retrieval-system), and here they are actually trained on 22.8k job postings.

Both variants rank the same 1,500 real LinkedIn postings for 30 development resume profiles, plus 30 held-out profiles used for a pre-registered confirmation test. Graded relevance labels come from an LLM judge working on a blind, pooled candidate set. The comparison is paired by query, with bootstrap confidence intervals and permutation tests.

## Headline result

**BM25 is the strongest single ranker. The semantic two-tower model lost to it on two independent sets of 30 queries. A hybrid that looked better on the first set did not hold up on a pre-registered held-out set.**

The study ran in two rounds:
1. **Development set** (30 queries): the planned test, two-tower (B) vs. BM25 (A). Hybrids were tried here only after seeing that result.
2. **Held-out set** (30 new queries): [pre-registered](PREREGISTRATION.md) and pushed before any system ranked these queries. The primary test was hybrid BM25+MiniLM vs. BM25 on Recall@10.

| Recall@10 | A: BM25 | B: two-tower | MiniLM zero-shot | Hybrid BM25+two-tower | Hybrid BM25+MiniLM |
|---|---|---|---|---|---|
| Development (30 queries, 920 judged pairs) | 0.574 | 0.501 | 0.539 | 0.615 | 0.651 |
| Held-out (30 queries, 1,078 judged pairs) | **0.690** | 0.525 | 0.617 | 0.636 | **0.699** |

| nDCG@10 | A: BM25 | B: two-tower | MiniLM zero-shot | Hybrid BM25+two-tower | Hybrid BM25+MiniLM |
|---|---|---|---|---|---|
| Development | 0.718 | 0.629 | 0.656 | 0.776 | 0.764 |
| Held-out | **0.723** | 0.563 | 0.651 | 0.709 | 0.720 |

### Findings
1. **The two-tower model loses to BM25, and this replicated.**
   - Development: Recall@10 −12.7% (95% CI [−22.5%, −2.5%], permutation p = 0.026).
   - Held-out: −24.0% (CI [−38.3%, −9.2%], p = 0.006); nDCG@10 −22.1% (p < 0.001). BM25 won 16 held-out queries, B won 6, and 8 tied.
2. **The hybrid gain did not replicate.** Pre-registered primary test on the held-out set: hybrid BM25+MiniLM vs. BM25 on Recall@10 was +1.3% (95% CI [−7.9%, +12.2%], p = 0.80). **Not confirmed.** The development-set gain (+13.4%, p = 0.021) was most likely a chance result from choosing a variant after seeing the data. That's the reason for a held-out test.
3. **Training the towers made the encoder worse.** On held-out queries, the trained two-tower model scored below the same encoder with no training (Recall@10 0.525 vs. 0.617, p = 0.045). It improved its own proxy task (in-batch Recall@1 rose from 0.782 to 0.798), but that didn't carry over to real resumes.

The full tables are in [reports/results.md](reports/results.md) (development) and [reports/holdout/results.md](reports/holdout/results.md) (held-out). Per-query numbers are in the matching `results.json` files.

### Why
- **Resume summaries are dense with exact keywords.** Credentials and tools such as CDL, ACLS, EPA 608, CCNA, NetSuite, Procore and Terraform pin down the occupation, and BM25 matches them exactly. Dense embeddings blur them. On the development set the largest losses were Registered Nurse (BM25 0.38 vs. B 0.04), Truck driver (0.88 vs. 0.50) and DevOps (0.70 vs. 0.40).
- **Semantic matching still helps on some queries.** It wins where the resume wording differs from the posting: customer service rep (0.22 → 0.56), physical therapist (0.50 → 0.75) and career changers. In the demo, a teacher moving into instructional design gets "Instructional Designer" as the #1 two-tower result, while BM25 returns only teaching jobs. Those wins are too few to lift the average.
- **The self-supervised training task was the wrong proxy.** Mapping a posting's requirements section back to the same posting teaches the towers to match postings to themselves. Real resumes are written differently. Training on real resume ↔ posting pairs (applications or recruiter matches) is the obvious next step.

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
- **Ground truth.** TREC-style pooling: the top-15 from each of the three systems, unioned per query, gives 920 (resume, posting) pairs, 24–38 per query. Pairs are shuffled and the judge never sees which system retrieved a posting or at what rank. The rubric is in [src/jobmatch/judge.py](src/jobmatch/judge.py); a grade of 2 or more counts as relevant, and 312 of the 920 pairs met it. The judge was Claude Opus 5.5 (`claude-opus-5-5`), run as Claude Code subagents with the same rubric and fields. `make judge` reruns the labeling through the Anthropic API with structured outputs. All judgments and reasons are in [data/labels/judgments.jsonl](data/labels/judgments.jsonl). The held-out set used the same process, with the two hybrids also contributing their top-15. That gave 1,078 pairs, 181 of them relevant, and 100% of every system's top 10 was judged ([data/labels/holdout_judgments.jsonl](data/labels/holdout_judgments.jsonl)).
- **Statistics.** Each query is one paired unit. Reported: a 10k-resample paired bootstrap (CI on the difference and on the relative lift), a 100k-sample sign-flip permutation test, Wilcoxon signed-rank, and win/loss/tie counts.

## Limitations and honest caveats
- **This is an offline A/B over 30 queries, not an online experiment with users.** "Significant" here means the per-query paired difference is unlikely under the null hypothesis.
- **Two sets of 30 queries are small.** The held-out confidence interval on the hybrid lift is [−7.9%, +12.2%], so a small real gain of a few percent can't be ruled out. A gain like the +13% seen on the development set is unlikely.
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
make eval        # development split -> reports/results.md + results.json
python scripts/build_pool.py --split holdout --pool-hybrids   # held-out split
python scripts/run_judging.py holdout && python scripts/run_eval.py holdout   # -> reports/holdout/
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
data/           resume_queries{,_holdout}.jsonl · corpus.jsonl.gz · labels/{,holdout_}{pool,judgments}.jsonl
reports/        results.md · results.json · runs.json · training.json · holdout/
```
