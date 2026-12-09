"""LLM-as-judge ground truth with pooled, blind relevance judgments.

Pooling (as in TREC): for each resume, take the union of the top-`depth` postings
from every system under test and have the judge grade each (resume, posting) pair
on a 0-3 scale. The judge never sees which system retrieved a posting or its rank,
and candidates are shuffled, so neither variant is favoured by the labelling.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "claude-opus-5-5")
SNIPPET_CHARS = 900

RUBRIC = """You are grading how well a job posting matches a candidate's resume summary,
as a recruiter would when deciding whether to send this candidate the posting.

Grades:
3 = Strong match: same occupation and the candidate meets the core requirements
    (skills, credentials, seniority roughly in range).
2 = Relevant: same or closely related occupation; the candidate could credibly apply,
    though some requirements or seniority may differ.
1 = Marginal: related field or transferable skills, but a different role the
    candidate is not really qualified for or would not target.
0 = Not relevant: different occupation.

Judge the occupation and requirements, not the wording. Ignore location, salary and company."""


class Judgment(BaseModel):
    grade: Literal[0, 1, 2, 3]
    reason: str = Field(description="One short sentence.")


def build_pool(run_by_system: dict[str, dict[str, list[str]]], depth: int, seed: int = 3) -> dict[str, list[str]]:
    rng = random.Random(seed)
    pool: dict[str, list[str]] = {}
    for system_runs in run_by_system.values():
        for qid, ranked in system_runs.items():
            pool.setdefault(qid, [])
            for jid in ranked[:depth]:
                if jid not in pool[qid]:
                    pool[qid].append(jid)
    for qid in pool:
        rng.shuffle(pool[qid])
    return pool


def format_pair(resume: str, posting: dict) -> str:
    return (
        f"RESUME SUMMARY:\n{resume}\n\n"
        f"JOB POSTING\nTitle: {posting['title']}\n"
        f"Experience level: {posting.get('experience_level') or 'n/a'}\n"
        f"Description (truncated): {posting['description'][:SNIPPET_CHARS]}"
    )


def judge_pair(client, resume: str, posting: dict) -> Judgment:
    response = client.messages.parse(
        model=JUDGE_MODEL,
        max_tokens=2000,
        output_config={"effort": "low"},
        system=RUBRIC,
        messages=[{"role": "user", "content": format_pair(resume, posting)}],
        output_format=Judgment,
    )
    if response.stop_reason == "refusal" or response.parsed_output is None:
        raise RuntimeError(f"judge returned no grade (stop_reason={response.stop_reason})")
    return response.parsed_output


def load_judgments(path: Path) -> dict[str, dict[str, int]]:
    grades: dict[str, dict[str, int]] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                grades.setdefault(r["query_id"], {})[r["job_id"]] = int(r["grade"])
    return grades
