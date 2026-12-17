"""Local read-only research API. Run with python -m uvicorn api:app."""

import hashlib
import json
import math
import os
import threading
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator, model_validator

from analysis_notes import analyze, local_model, preparatory_notes
from recent import recent_request
from research import card, review, source_id
from retriever import Retriever
from search_text import semantic_query
from storage import paths
from study import PATHS, reading_path, recent_topics
from survey import synthesize

ROOT = Path(__file__).resolve().parent


@asynccontextmanager
async def lifespan(application):
    stop = threading.Event()
    if os.getenv("PAPERPULSE_AUTO_REFRESH", "1") == "1":
        from live_ingest import refresh_loop

        threading.Thread(target=refresh_loop, args=(stop,), daemon=True).start()
    try:
        yield
    finally:
        stop.set()


app = FastAPI(title="PaperPulse", version="1.0", lifespan=lifespan)
_lock = threading.Lock()
_active = None
_signature = None
_reliability = json.loads((ROOT / "experiments/reliability.json").read_text())


def library():
    global _signature, _active
    with _lock:
        try:
            ip, mp = paths()
            signature = tuple(
                (str(p), p.stat().st_mtime_ns if p.exists() else None) for p in (ip, mp)
            )
            if signature != _signature:
                candidate = Retriever(str(ip), str(mp))
                _active, _signature = candidate, signature
        except (ValueError, KeyError, OSError, RuntimeError) as error:
            raise HTTPException(
                503,
                "The local index could not be loaded. Check the model cache and matching index files.",
            ) from error
        return _active


class Query(BaseModel):
    query: str = Field(min_length=1, max_length=600)
    mode: Literal["topic", "paper", "review", "survey", "learn", "gaps"] = "topic"
    level: Literal["introductory", "advanced"] = "introductory"
    paper_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{20}$")
    source: Literal["all", "research", "pdf"] = "all"
    start: date | None = None
    end: date | None = None
    limit: int = Field(default=6, ge=1, le=12)

    @field_validator("query")
    @classmethod
    def require_words(cls, value):
        if not value.strip() or not any(c.isalnum() for c in value):
            raise ValueError("Enter a research question")
        return value.strip()

    @model_validator(mode="after")
    def check_dates(self):
        if self.start and self.end and self.start > self.end:
            raise ValueError("Start date must precede end date")
        return self


def selection(rows, request):
    window = recent_request(request.query)
    start = max(str(request.start or ""), window[1] if window else "")
    end = min(str(request.end or "9999"), window[2] if window else "9999")
    if not start and end == "9999" and request.source == "all":
        return None
    return [
        i
        for i, r in enumerate(rows)
        if (request.source == "all" or r.get("type") == request.source)
        and (
            (not start and end == "9999")
            or bool(r.get("timestamp"))
            and start <= r["timestamp"][:10] <= end
        )
    ]


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/library")
def stats():
    data = library()
    papers = [r for r in data.metadata if r.get("type") == "research"]
    latest = sorted(papers, key=lambda r: r.get("timestamp", ""), reverse=True)[:8]
    return {
        "deep_model": local_model(),
        "concepts": [p[0] for p in PATHS],
        "papers": len(papers),
        "passages": len(data.metadata) - len(papers),
        "recent": [card(r, "") for r in latest],
        "latest": max((r.get("timestamp", "") for r in papers), default="")[:10],
    }


@app.get("/api/trends")
def trends():
    data = library()
    if not hasattr(data, "trends"):
        data.trends = recent_topics(
            [r for r in data.metadata if r.get("type") == "research"]
        )
    return data.trends


@app.post("/api/search")
def search(request: Query):
    data = library()
    ids = selection(data.metadata, request)
    window = recent_request(request.query)
    topic = (window[0] or "research papers") if window else request.query
    if request.mode in {"review", "survey", "learn", "gaps"}:
        if request.paper_id:
            ids = [
                i
                for i in (range(len(data.metadata)) if ids is None else ids)
                if source_id(data.metadata[i]) == request.paper_id
            ]
            if request.mode in {"learn", "gaps"}:
                source = None
                for i in ids:
                    candidate = card(data.metadata[i], topic)
                    if not candidate["evidence"]:
                        continue
                    if source is None:
                        source = candidate
                    else:
                        source["evidence"].extend(candidate["evidence"])
                    if len(source["evidence"]) >= 24:
                        break
                report = {
                    "sources": [source] if source else [],
                    "objective": topic,
                    "level": request.level,
                    "status": "Evidence found" if source else "No supporting passage",
                }
                preparatory_notes(report, request.mode)
                return report
        report = review(
            lambda q: data.retrieve(
                q, 80 if request.mode != "review" else 16, eligible=ids
            ),
            request.query,
            min(request.limit, 8),
            focused=request.mode != "review",
            lens=request.mode,
        )
        if request.mode == "survey":
            report["survey"] = synthesize(report)
        if request.mode == "learn":
            reading_path(report, data.metadata, ids, min(request.limit, 8))
        if request.mode != "review":
            report["level"] = request.level
            preparatory_notes(report, request.mode)
        return report
    hits = data.retrieve(
        topic,
        max(24, request.limit) if request.mode == "paper" else request.limit,
        hybrid=request.mode == "topic",
        eligible=ids,
    )
    status = "Search results"
    if request.mode == "paper" and hits:
        # Compare distinct candidate titles. A PDF with several matching pages gets one vote.
        unique = {}
        for row in hits:
            unique.setdefault((row.get("title") or row["text"]).casefold(), row)
        hits = list(unique.values())
        vectors = data.model.encode(
            [semantic_query(topic)] + [r.get("title") or r["text"] for r in hits],
            normalize_embeddings=True,
        )
        scores = vectors[1:] @ vectors[0]
        ordered = np.argsort(-scores, kind="stable")
        hits = [hits[i] for i in ordered]
        status = "Single candidate"
        if len(ordered) > 1:
            a, b = map(float, scores[ordered[:2]])
            w, g = _reliability["weights"]
            p = 1 / (1 + math.exp(-(_reliability["intercept"] + w * a + g * (a - b))))
            status = (
                "Likely title match"
                if p >= _reliability["threshold"]
                else "Uncertain title match"
            )
    elif (
        hits
        and max(row["sem_score"] for row in hits) < 0.35
        and not any(r["title_match"] for r in hits)
    ):
        status = "Weak topic match"
    sources = {}
    for row in hits:
        paper = card(row, topic)
        if paper["id"] in sources:
            evidence = sources[paper["id"]]["evidence"]
            known = {(e["page"], e["quote"]) for e in evidence}
            evidence.extend(
                e for e in paper["evidence"] if (e["page"], e["quote"]) not in known
            )
        elif len(sources) < request.limit:
            sources[paper["id"]] = paper
    return {
        "status": status if hits else "No matching sources",
        "sources": list(sources.values()),
    }


@app.post("/api/analysis/{key}")
def analysis(key: str):
    try:
        return analyze(key)
    except KeyError as error:
        raise HTTPException(
            404, "This source selection has expired. Run the search again."
        ) from error


class Citation(BaseModel):
    source: str = Field(pattern=r"^[0-9a-f]{20}$")
    passage_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    offset: int = Field(ge=0)
    quote: str = Field(min_length=1, max_length=1600)
    page: int | None = Field(default=None, ge=1)


@app.post("/api/verify")
def verify(citation: Citation):
    for row in library().metadata:
        if source_id(row) != citation.source:
            continue
        if citation.page != (row.get("page") if row.get("type") == "pdf" else None):
            continue
        text = row["text"]
        if hashlib.sha256(text.encode()).hexdigest() == citation.passage_sha256:
            return {
                "verified": text[
                    citation.offset : citation.offset + len(citation.quote)
                ]
                == citation.quote
            }
    return {"verified": False}


@app.get("/api/pdfs/{digest}")
def pdf(digest: str):
    if len(digest) == 64 and all(c in "0123456789abcdef" for c in digest):
        root = (ROOT / "docs").resolve()
        for row in library().metadata:
            if row.get("file_sha256") == digest and row.get("type") == "pdf":
                path = (root / Path(row["source"]).name).resolve()
                if (
                    path.parent == root
                    and path.is_file()
                    and hashlib.sha256(path.read_bytes()).hexdigest() == digest
                ):
                    return FileResponse(path, media_type="application/pdf")
                break
    raise HTTPException(404, "The indexed PDF version is unavailable")


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="workspace")
