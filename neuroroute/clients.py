"""Unified model client: one call() for Ollama and OpenAI-compatible API tiers (Groq), with caching,
rate limiting, cost (real + shadow) accounting and per-call telemetry."""
from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass, field

import httpx

from .infra import ROOT, BudgetExceeded, CallLog, RateLimiter, Store, load_config, price


@dataclass
class CallResult:
    tier: str
    model: str
    text: str
    reasoning: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    cached_in: int = 0
    latency_s: float = 0.0          # latency of the original (uncached) call
    cost_usd: float = 0.0           # real cost for API tiers, shadow cost for local tiers
    real_cost: bool = False
    from_cache: bool = False
    truncated: bool = False         # hit max tokens (e.g. thinking ran out of budget)
    extra: dict = field(default_factory=dict)


def _first_token_prob(logprobs: list | None) -> float | None:
    """Probability of the first non-blank generated token (e.g. the option letter of an MCQ answer)."""
    for tok in logprobs or []:
        if tok.get("token", "").strip():
            return math.exp(tok["logprob"])
    return None


class LLM:
    def __init__(self, config: dict | None = None):
        self.cfg = config or load_config()
        paths = self.cfg["paths"]
        self.store = Store(ROOT / paths["cache_db"])
        self.limiter = RateLimiter(self.store, self.cfg["providers"])
        self.log = CallLog(ROOT / paths["calls_log"])
        self.http = httpx.Client(timeout=None)

    # ------------------------------------------------------------------ public
    def call(self, tier: str, messages: list[dict], think: bool = False,
             max_tokens: int | None = None, use_cache: bool = True, tag: str = "",
             logprobs: bool = False) -> CallResult:
        """logprobs=True (Ollama only): extra["answer_prob"] = probability of the first answer token."""
        t = dict(self.cfg["tiers"][tier])
        think = think and t.get("supports_think", False)
        if think and t.get("think_model"):
            t["model"] = t["think_model"]
        lim = self.cfg["limits"]
        # max_tokens = answer budget; reasoning budget is added on top when thinking
        # tiers that always reason (reasoning_effort) get the reasoning budget even with think off
        reasons = think or "reasoning_effort" in t
        max_tokens = (max_tokens or lim["answer_max_tokens"]) + (t.get("think_max_tokens", lim["think_max_tokens"]) if reasons else 0)
        key_src = {"model": t["model"], "messages": messages, "think": think, "max_tokens": max_tokens,
                   "sampling": self.cfg.get("sampling", {})}
        if logprobs:                        # only added when set, so existing cache keys stay valid
            key_src["logprobs"] = True
        key = Store.key(key_src)

        if use_cache and (hit := self.store.get(key)):
            res = CallResult(**hit)
            res.from_cache, res.tier = True, tier
            res.cost_usd = price(t, res.tokens_in, res.tokens_out, res.cached_in)   # current prices, not cached ones
        else:
            self.limiter.acquire(t["provider"])
            fn = self._ollama if t["provider"] == "ollama" else self._openai
            res = fn(tier, t, messages, think, max_tokens, logprobs)
            res.cost_usd = price(t, res.tokens_in, res.tokens_out, res.cached_in)
            res.real_cost = t["provider"] != "ollama" and not self.cfg["providers"][t["provider"]].get("free")
            self.store.record(t["provider"], res.cost_usd if res.real_cost else 0.0)
            self.store.put(key, asdict(res))

        self.log.write({"tag": tag, "think": think, **{k: v for k, v in asdict(res).items()
                                                       if k not in ("text", "reasoning")}})
        return res

    def embed(self, texts: list[str]) -> list[list[float]]:
        base = self.cfg["providers"]["ollama"]["base_url"]
        r = self.http.post(f"{base}/api/embed", json={"model": self.cfg["embedding"]["model"], "input": texts})
        r.raise_for_status()
        return r.json()["embeddings"]

    def spend_summary(self) -> dict:
        return {p: dict(zip(("calls_today", "spend_today", "spend_total"), self.store.usage(p)))
                for p in self.cfg["providers"]}

    # ------------------------------------------------------------------ backends
    def _ollama(self, tier, t, messages, think, max_tokens, logprobs=False) -> CallResult:
        base = self.cfg["providers"]["ollama"]["base_url"]
        body = {"model": t["model"], "messages": messages, "stream": False,
                "options": {"num_predict": max_tokens, "num_gpu": t.get("num_gpu", 99), **self.cfg.get("sampling", {})}}
        if t.get("supports_think"):
            body["think"] = think
        if logprobs:
            body["logprobs"] = True
        t0 = time.perf_counter()
        r = self.http.post(f"{base}/api/chat", json=body,
                           timeout=self.cfg["providers"]["ollama"].get("timeout_s", 600))
        r.raise_for_status()
        d = r.json()
        msg = d.get("message", {})
        return CallResult(
            tier=tier, model=t["model"], text=msg.get("content", "").strip(),
            reasoning=msg.get("thinking", "") or "",
            tokens_in=d.get("prompt_eval_count", 0), tokens_out=d.get("eval_count", 0),
            latency_s=time.perf_counter() - t0, truncated=d.get("done_reason") == "length",
            extra={"load_s": d.get("load_duration", 0) / 1e9, "answer_prob": _first_token_prob(d.get("logprobs"))},
        )

    def _openai(self, tier, t, messages, think, max_tokens, logprobs=False) -> CallResult:
        """OpenAI-compatible chat completions (Groq). Retries 429/5xx, honouring retry-after."""
        p = self.cfg["providers"][t["provider"]]
        key = os.environ.get(p["api_key_env"])
        if not key:
            raise BudgetExceeded(f"{p['api_key_env']} not set (put it in .env)")
        sampling = dict(self.cfg.get("sampling", {}))
        if not p.get("supports_seed", True):
            sampling.pop("seed", None)
        body = {"model": t["model"], "messages": messages, "max_tokens": max_tokens, **sampling}
        if effort := t.get("reasoning_effort"):
            body["reasoning_effort"] = effort[bool(think)]
        t0 = time.perf_counter()
        for attempt in range(8):            # per-minute token limits: back off up to ~1 min per try
            r = self.http.post(f"{p['base_url']}/chat/completions", json=body, timeout=p.get("timeout_s", 120),
                               headers={"Authorization": f"Bearer {key}"})
            if r.status_code != 429 and r.status_code < 500:
                break
            time.sleep(min(60.0, max(2.0 ** attempt, float(r.headers.get("retry-after", 0)))))
        r.raise_for_status()
        d = r.json()
        choice, usage = d["choices"][0], d.get("usage", {})
        msg = choice["message"]
        return CallResult(
            tier=tier, model=t["model"], text=(msg.get("content") or "").strip(),
            reasoning=msg.get("reasoning") or msg.get("reasoning_content") or "",
            tokens_in=usage.get("prompt_tokens", 0), tokens_out=usage.get("completion_tokens", 0),
            cached_in=(usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
            latency_s=time.perf_counter() - t0, truncated=choice.get("finish_reason") == "length",
        )
