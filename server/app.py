"""NeuroRoute public demo API (FastAPI).

Runs the real router in cloud mode: calculator tool, local qwen3:0.6b + nomic-embed-text (Ollama), and the
Groq tiers (gpt-oss-20b / gpt-oss-120b). The 4B/8B local fallback ladder and image/audio inputs are not
hosted, so a query that needs them returns 503.

    uvicorn server.app:app --port 7860
"""
from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from neuroroute.router import NeuroRoute

MAX_CHARS = 1000
PER_MINUTE = int(os.environ.get("RATE_PER_MINUTE", "6"))     # per client IP
PER_DAY = int(os.environ.get("RATE_PER_DAY", "60"))          # per client IP
GLOBAL_PER_DAY = int(os.environ.get("RATE_GLOBAL_PER_DAY", "600"))   # all visitors: protects the Groq free quota

app = FastAPI(title="NeuroRoute API", docs_url="/api/docs", openapi_url="/api/openapi.json")
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("ALLOWED_ORIGINS", "*").split(","),
                   allow_methods=["GET", "POST"], allow_headers=["content-type"])

_router: NeuroRoute | None = None
_router_lock = threading.Lock()
_busy = threading.Semaphore(2)                  # the host has 2 vCPUs; the 0.6B model runs on them


def router() -> NeuroRoute:
    global _router
    with _router_lock:
        if _router is None:
            _router = NeuroRoute(allow_cloud=True, learned=True)
        return _router


class RateLimiter:
    """Sliding one-minute and one-day windows per client, plus a global daily cap."""

    def __init__(self, per_minute: int, per_day: int, global_per_day: int):
        self.per_minute, self.per_day, self.global_per_day = per_minute, per_day, global_per_day
        self.hits: dict[str, deque] = defaultdict(deque)
        self.all: deque = deque()
        self.lock = threading.Lock()

    def check(self, client: str, now: float | None = None) -> str | None:
        """None if allowed (and records the hit), else the reason it is refused."""
        now = time.time() if now is None else now
        with self.lock:
            h = self.hits[client]
            while h and now - h[0] > 86400:
                h.popleft()
            while self.all and now - self.all[0] > 86400:
                self.all.popleft()
            if len(self.all) >= self.global_per_day:
                return "the demo's daily query budget is used up; try again tomorrow"
            if len(h) >= self.per_day:
                return f"limit of {self.per_day} queries per day reached"
            if sum(1 for t in h if now - t < 60) >= self.per_minute:
                return f"limit of {self.per_minute} queries per minute reached"
            h.append(now)
            self.all.append(now)
            return None


limiter = RateLimiter(PER_MINUTE, PER_DAY, GLOBAL_PER_DAY)


def client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")      # hosts put the visitor's IP first behind their proxy
    return fwd.split(",")[0].strip() or (request.client.host if request.client else "unknown")


class RouteRequest(BaseModel):
    query: str = Field(min_length=1, max_length=MAX_CHARS)


@app.get("/api/health")
def health():
    return {"ok": True, "groq_key": bool(os.environ.get("GROQ_API_KEY")), "router_loaded": _router is not None}


@app.post("/api/route")
def route(req: RouteRequest, request: Request):
    query = req.query.strip()
    if not query:
        raise HTTPException(422, "empty query")
    if reason := limiter.check(client_ip(request)):
        raise HTTPException(429, reason)
    nr = router()
    with _busy:
        try:
            tr = nr.answer(query, tag="api")
        except httpx.HTTPError:
            raise HTTPException(503, "The cloud tiers are unavailable right now and this server only hosts the "
                                     "0.6B local model, so it cannot fall back. Try again later.") from None
    est = nr.estimator.estimate(tr.query)
    out = tr.to_dict()
    out["estimate"] = {"task_type": est.task_type, "difficulty": round(est.difficulty, 3), "risk": est.risk,
                       "needs_retrieval": est.needs_retrieval, "start_tier": est.start_tier}
    return out
