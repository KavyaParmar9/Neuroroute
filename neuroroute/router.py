"""NeuroRoute: estimate -> plan -> execute -> confidence check -> escalate / stop."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from .clients import LLM, CallResult
from .complexity import TIER_LADDER, HeuristicEstimator, LearnedEstimator
from .confidence import VERIFY_PROMPT, combine, heuristic_confidence, parse_verdict
from .infra import BudgetExceeded
from .planner import Plan, plan_for
from .retrieval import Retriever
from .tools import calculator, extract_expression

SYSTEM = {
    "math": "Solve the problem step by step briefly. End with a final line: Answer: <number>",
    "mcq": "Answer the multiple-choice question. Reply with the letter of the correct option only.",
    "rag": "Answer using the provided context. Reply with a short answer phrase only.",
    "chat": "You are a friendly assistant. Reply briefly.",
}
DEFAULT_SYSTEM = "Answer accurately and concisely."

# Answer-token budget per task type. Measured: qwen3:4b-instruct averaged 180 tokens/answer and 10% of
# answers hit the old flat 512 cap, triggering costly escalations; short-answer tasks need far fewer.
ANSWER_TOKENS = {"mcq": 32, "rag": 64, "chat": 64, "general": 256, "code": 512, "math": 768}


@dataclass
class Step:
    kind: str                 # tool | retrieve | generate | verify
    tier: str = ""
    latency_s: float = 0.0
    cost_usd: float = 0.0
    confidence: float | None = None
    detail: str = ""


@dataclass
class Trace:
    query: str
    task_type: str
    plan: dict
    steps: list[Step] = field(default_factory=list)
    answer: str = ""
    confidence: float = 0.0
    final_tier: str = ""
    stop_reason: str = ""

    @property
    def latency_s(self) -> float:
        return sum(s.latency_s for s in self.steps)

    @property
    def cost_usd(self) -> float:
        return sum(s.cost_usd for s in self.steps)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(latency_s=self.latency_s, cost_usd=self.cost_usd)
        return d


class NeuroRoute:
    def __init__(self, llm: LLM | None = None, learned: bool = True, allow_cloud: bool = True):
        self.llm = llm or LLM()
        self.estimator = LearnedEstimator() if learned else HeuristicEstimator()
        self.retriever = Retriever(self.llm)
        self.allow_cloud = allow_cloud
        rcfg = getattr(self.llm, "cfg", {}).get("retrieval", {})
        self.probe_threshold = rcfg.get("probe_threshold", 0.69)
        self.rag_min_tier = rcfg.get("min_tier", "L")

    def answer(self, query: str, context: str | None = None, plan: Plan | None = None,
               task_type: str | None = None, tag: str = "") -> Trace:
        est = self.estimator.estimate(query, has_context=bool(context))
        if task_type:                       # benchmark knows the task type; router still decides compute
            est.task_type = task_type
        plan = plan or plan_for(est, self.allow_cloud)
        tr = Trace(query, est.task_type, asdict(plan))

        # 1) tool path
        if plan.tool == "calculator" and (expr := extract_expression(query)):
            t0 = time.perf_counter()
            try:
                tr.answer = calculator(expr)
                tr.steps.append(Step("tool", latency_s=time.perf_counter() - t0, confidence=0.99, detail=expr))
                tr.confidence, tr.final_tier, tr.stop_reason = 0.99, "tool", "tool answered"
                return tr
            except (ValueError, ZeroDivisionError, SyntaxError) as e:
                tr.steps.append(Step("tool", detail=f"failed: {e}"))

        # 2) retrieval: forced by the plan, or decided by a cheap probe (~70 ms) when the router is in charge
        probe = plan.label == "router" and not plan.retrieve and est.task_type not in ("arithmetic", "chat", "math")
        if (plan.retrieve or probe) and not context:
            t0 = time.perf_counter()
            hits = self.retriever.search(query, k=3)
            top = hits[0][0] if hits else 0.0
            use = plan.retrieve or top >= self.probe_threshold
            if use and hits:
                context = "\n\n".join(doc for _, doc in hits)
                plan.retrieve = True
                tr.plan["retrieve"] = True
                if est.task_type == "general":
                    est.task_type = tr.task_type = "rag"
                # reading a passage needs a capable reader: 0.6B misread retrieved passages (70% vs 90% on 8B)
                if plan.label == "router" and TIER_LADDER.index(plan.tier) < TIER_LADDER.index(self.rag_min_tier):
                    plan.tier = tr.plan["tier"] = self.rag_min_tier
                    if TIER_LADDER.index(plan.max_tier) < TIER_LADDER.index(plan.tier):
                        plan.max_tier = tr.plan["max_tier"] = plan.tier
            tr.steps.append(Step("retrieve", latency_s=time.perf_counter() - t0,
                                 detail=(f"top score {top:.2f} -> {'used' if use else 'skipped'}"
                                         if hits else "empty index")))

        user = f"Context:\n{context}\n\nQuestion: {query}" if (context and plan.retrieve) else query
        messages = [{"role": "system", "content": SYSTEM.get(est.task_type, DEFAULT_SYSTEM)},
                    {"role": "user", "content": user}]

        # 3) generate -> check -> escalate
        ladder, think = plan.ladder(), plan.think
        for i, tier in enumerate(ladder):
            try:
                res = self.llm.call(tier, messages, think=think, tag=tag,
                                    max_tokens=ANSWER_TOKENS.get(est.task_type, 256))
            except BudgetExceeded as e:
                tr.stop_reason = f"budget: {e}"
                break
            conf = heuristic_confidence(est.task_type, res.text, res.truncated, tier)
            tr.steps.append(self._step("generate", res, conf))
            tr.answer, tr.final_tier = res.text, tier

            if plan.verify:
                conf = self._verify(query, res.text, conf, tr, tag)
            tr.confidence = conf

            if conf >= plan.confidence_threshold:
                tr.stop_reason = "confident"
                break
            if i == len(ladder) - 1:
                tr.stop_reason = "reached max tier"
                break
            if tr.latency_s >= plan.budget_s or tr.cost_usd >= plan.budget_usd:
                tr.stop_reason = "budget exhausted"
                break
            # escalate: next tier; switch reasoning on for math/high-risk once we leave the small tiers
            think = think or (est.task_type == "math" or est.risk) and TIER_LADDER.index(ladder[i + 1]) >= 2
        return tr

    def _verify(self, query: str, answer: str, conf: float, tr: Trace, tag: str) -> float:
        prompt = VERIFY_PROMPT.format(question=query, answer=answer)
        try:
            v = self.llm.call("V", [{"role": "user", "content": prompt}], max_tokens=40, tag=tag)
        except BudgetExceeded:
            return conf
        p = parse_verdict(v.text)
        combined = combine(conf, p)
        tr.steps.append(self._step("verify", v, combined, detail=v.text[:80]))
        return combined

    @staticmethod
    def _step(kind: str, r: CallResult, conf: float, detail: str = "") -> Step:
        detail = detail or (r.model + (" (cached)" if r.from_cache else "") + (" [truncated]" if r.truncated else ""))
        return Step(kind, r.tier, r.latency_s, r.cost_usd, conf, detail)
