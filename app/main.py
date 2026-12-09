"""Live demo: paste a resume, see ranked job matches from both variants side by side."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from jobmatch.systems import load_corpus, load_systems  # noqa: E402

app = FastAPI(title="Resume to Job Matching")
CORPUS = load_corpus()
SYSTEMS = load_systems(CORPUS)


class MatchRequest(BaseModel):
    resume: str = Field(min_length=20, max_length=8000)
    k: int = Field(default=10, ge=1, le=25)


def _hit(i: int, score: float) -> dict:
    p = CORPUS[i]
    return {
        "job_id": p["job_id"], "title": p["title"], "location": p.get("location"),
        "experience_level": p.get("experience_level"), "score": round(score, 4),
        "snippet": p["description"][:280], "url": p.get("url"),
    }


@app.post("/api/match")
def match(req: MatchRequest) -> dict:
    if not req.resume.strip():
        raise HTTPException(422, "resume is empty")
    return {
        name: [_hit(i, s) for i, s in SYSTEMS[name].rank(req.resume, req.k)]
        for name in ("two_tower", "bm25")
    }


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "corpus_size": len(CORPUS)}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "app" / "static" / "index.html")
