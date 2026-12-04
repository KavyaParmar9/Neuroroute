"""NeuroRoute: estimate -> plan -> execute -> confidence check -> escalate / stop."""
from __future__ import annotations

import base64
import math
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx

from .asr import ASR
from .clients import LLM, CallResult
from .complexity import TIER_LADDER, VISION_LADDER, HeuristicEstimator, LearnedEstimator
from .confidence import VERIFY_PROMPT, combine, heuristic_confidence, parse_verdict
from .infra import BudgetExceeded
from .planner import CLOUD_TIERS, Plan, plan_for
from .retrieval import Retriever
from .tools import calculator, extract_expression

SYSTEM = {
    "math": "Solve the problem step by step briefly. End with a final line: Answer: <number>",
    "mcq": "Answer the multiple-choice question. Reply with the letter of the correct option only.",
    # exact span: on SQuAD train (gold passage) it lifted gpt-oss-120b 34 -> 44/49, gpt-oss-20b 32 -> 43,
    # qwen3:8b 36 -> 42, gemini-3.5-flash-lite 39 -> 40; gpt-oss paraphrased with the old "short phrase" prompt
    "rag": "Answer using the provided context. Reply with the shortest exact phrase copied from the context that "
           "answers the question, nothing else.",
    "chat": "You are a friendly assistant. Reply briefly.",
    "vision": "Answer the multiple-choice question. Reply with the letter of the correct option only.",
}
DEFAULT_SYSTEM = "Answer accurately and concisely."

# Answer-token budget per task type. Measured: qwen3:4b-instruct averaged 180 tokens/answer and 10% of
# answers hit the old flat 512 cap, triggering costly escalations; short-answer tasks need far fewer.
AGREEMENT_CONFIDENCE = 0.9


def answer_key(task_type: str, text: str) -> str | None:
    """Normalized final answer used to detect agreement between models."""
    if task_type in ("math", "arithmetic"):
        m = re.search(r"answer\s*[:=]\s*\$?\s*(-?[\d,]*\.?\d+)", text, re.IGNORECASE)
        nums = [m.group(1)] if m else re.findall(r"-?[\d,]*\.?\d+", text)
        if not nums:
            return None
        try:
            v = float(nums[-1].replace(",", ""))
        except ValueError:
            return None
        return str(int(v)) if v.is_integer() else str(round(v, 6))
    if task_type in ("mcq", "vision"):
        m = re.search(r"\b([A-D])\b" if task_type == "mcq" else r"\b([A-E])\b", text.strip())
        return m.group(1) if m else None
    t = " ".join(text.lower().split())
    return t if 0 < len(t) <= 80 else None      # only short answers are comparable


ANSWER_TOKENS = {"mcq": 32, "vision": 32, "rag": 64, "chat": 64, "general": 256, "code": 512, "math": 768}


@dataclass
class Step:
    kind: str                 # transcribe | tool | retrieve | generate | verify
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
    def __init__(self, llm: LLM | None = None, learned: bool = True, allow_cloud: bool = True,
                 asr=None, asr_big=None):
        self.llm = llm or LLM()
        acfg = getattr(self.llm, "cfg", {}).get("asr", {})
        self.asr = asr or ASR(acfg.get("model", "base"))
        # transcription escalates to a larger whisper when the small one is unsure (avg log-prob below the bar)
        big = acfg.get("escalate_model")
        self.asr_big = asr_big or (ASR(big) if big else None)
        self.asr_threshold = acfg.get("escalate_below", -math.inf)
        self.estimator = LearnedEstimator(embed=self.llm.embed) if learned else HeuristicEstimator()
        self.retriever = Retriever(self.llm)
        self.allow_cloud = allow_cloud
        rcfg = getattr(self.llm, "cfg", {}).get("retrieval", {})
        self.probe_threshold = rcfg.get("probe_threshold", 0.69)
        self.rag_min_tier = rcfg.get("min_tier", "L")
        self.rag_min_tier_cloud = rcfg.get("cloud_min_tier", "XXL")

    def answer(self, query: str, context: str | None = None, plan: Plan | None = None,
               task_type: str | None = None, tag: str = "", image: str | None = None,
               audio: str | None = None) -> Trace:
        """image / audio: file paths. Audio is transcribed first; an image routes to the vision ladder."""
        pre: list[Step] = []
        if audio:
            text, secs, lp = self.asr.transcribe(audio)
            pre.append(Step("transcribe", "asr", latency_s=secs, confidence=math.exp(lp),
                            detail=f"whisper-{self.asr.model_name}: {text[:80]}"))
            if self.asr_big and lp < self.asr_threshold:
                text, secs, lp = self.asr_big.transcribe(audio)
                pre.append(Step("transcribe", "asr", latency_s=secs, confidence=math.exp(lp),
                                detail=f"whisper-{self.asr_big.model_name} (escalated): {text[:80]}"))
            query = f"{query} {text}".strip()
        est = self.estimator.estimate(query, has_context=bool(context), has_image=bool(image))
        if task_type:                       # benchmark knows the task type; router still decides compute
            est.task_type = task_type
        plan = plan or plan_for(est, self.allow_cloud)
        tr = Trace(query, est.task_type, asdict(plan), steps=pre)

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
        probe = (plan.label == "router" and not plan.retrieve and not image
                 and est.task_type not in ("arithmetic", "chat", "math"))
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
                reader = self.rag_min_tier_cloud if plan.tier in CLOUD_TIERS else self.rag_min_tier
                if plan.label == "router" and TIER_LADDER.index(plan.tier) < TIER_LADDER.index(reader):
                    plan.tier = tr.plan["tier"] = reader
                    if TIER_LADDER.index(plan.max_tier) < TIER_LADDER.index(plan.tier):
                        plan.max_tier = tr.plan["max_tier"] = plan.tier
            tr.steps.append(Step("retrieve", latency_s=time.perf_counter() - t0,
                                 detail=(f"top score {top:.2f} -> {'used' if use else 'skipped'}"
                                         if hits else "empty index")))

        user = f"Context:\n{context}\n\nQuestion: {query}" if (context and plan.retrieve) else query
        messages = [{"role": "system", "content": SYSTEM.get(est.task_type, DEFAULT_SYSTEM)},
                    {"role": "user", "content": user}]
        # the image goes only to vision tiers; a text tier on the same item is the text-only baseline
        img_b64 = base64.b64encode(Path(image).read_bytes()).decode() if image else None

        # 3) generate -> check -> escalate. Reasoning is its own escalation step (L -> L+think), because
        #    on this hardware 8B+think costs ~10x 8B without it and is rarely needed.
        steps = self._escalation_steps(plan, est)
        seen: dict[str, str] = {}               # normalized answer -> tier that produced it
        down: set[str] = set()                  # cloud providers that failed during this query
        for i, (tier, think) in enumerate(steps):
            vision = tier in VISION_LADDER
            msgs = messages if not (vision and img_b64) else [messages[0], {**messages[1], "images": [img_b64]}]
            try:
                res = self.llm.call(tier, msgs, think=think, tag=tag, logprobs=vision,
                                    max_tokens=ANSWER_TOKENS.get(est.task_type, 256))
            except (BudgetExceeded, httpx.HTTPError) as e:
                if tier not in CLOUD_TIERS or plan.label != "router":
                    if isinstance(e, httpx.HTTPError):
                        raise
                    tr.stop_reason = f"budget: {e}"
                    break
                # this provider is off / out of quota / unreachable: try the tier's backup on another provider
                # (config `backup`), then the local ladder. The loop's iterator sees the replaced steps.
                cfg_tiers = getattr(self.llm, "cfg", {}).get("tiers", {})
                down.add(cfg_tiers.get(tier, {}).get("provider", tier))
                backup = cfg_tiers.get(tier, {}).get("backup")
                if backup and cfg_tiers[backup]["provider"] not in down:
                    tr.steps.append(Step("generate", tier, detail=f"cloud unavailable ({type(e).__name__}) -> {backup}"))
                    steps[i + 1:] = [(backup, think)]
                    continue
                tr.steps.append(Step("generate", tier, detail=f"cloud unavailable ({type(e).__name__}) -> local"))
                local = plan_for(est, allow_cloud=False)
                if plan.retrieve and TIER_LADDER.index(local.tier) < TIER_LADDER.index(self.rag_min_tier):
                    local.tier = local.max_tier = self.rag_min_tier
                local.retrieve, plan = plan.retrieve, local
                tr.plan["fallback"] = asdict(local)
                steps[i + 1:] = self._escalation_steps(local, est)
                continue
            conf = heuristic_confidence(est.task_type, res.text, res.truncated, tier, res.extra.get("answer_prob"))
            key = None if res.truncated else answer_key(est.task_type, res.text)
            agreed = key is not None and key in seen
            if agreed:                          # two different models reached the same answer
                conf = max(conf, AGREEMENT_CONFIDENCE)
            step = self._step("generate", res, conf)
            if think:
                step.detail += " +think"
            if agreed:
                step.detail += f" (agrees with {seen[key]})"
            tr.steps.append(step)
            tr.answer, tr.final_tier = res.text, tier
            if key is not None:
                seen.setdefault(key, tier)

            if plan.verify:
                conf = self._verify(query, res.text, conf, tr, tag)
            tr.confidence = conf

            if conf >= plan.confidence_threshold:
                tr.stop_reason = "agreement" if agreed else "confident"
                break
            if i == len(steps) - 1:
                tr.stop_reason = "reached max tier"
                break
            if tr.latency_s >= plan.budget_s or tr.cost_usd >= plan.budget_usd:
                tr.stop_reason = "budget exhausted"
                break

        # The exact-span reading prompt makes a reader return nothing when the passages lack the answer (seen when
        # retrieval was forced by a lookup cue with a weak best passage). Ask the same model once without them.
        if plan.label == "router" and context and plan.retrieve and tr.final_tier and not tr.answer.strip():
            plain = [{"role": "system", "content": DEFAULT_SYSTEM}, {"role": "user", "content": query}]
            try:
                res = self.llm.call(tr.final_tier, plain, tag=tag, max_tokens=ANSWER_TOKENS["general"])
            except (BudgetExceeded, httpx.HTTPError):
                return tr
            conf = heuristic_confidence("general", res.text, res.truncated, tr.final_tier)
            tr.steps.append(self._step("generate", res, conf, detail="no answer in the passages -> answered without them"))
            tr.answer, tr.confidence, tr.stop_reason = res.text, conf, "answered without passages"
        return tr

    @staticmethod
    def _escalation_steps(plan: Plan, est) -> list[tuple[str, bool]]:
        """(tier, think) sequence. Math/high-risk add a reasoning step on L, and reason on cloud tiers."""
        wants_reasoning = est.task_type == "math" or est.risk
        steps: list[tuple[str, bool]] = []
        for j, tier in enumerate(plan.ladder()):
            if j == 0:
                steps.append((tier, plan.think))
                if tier == "L" and wants_reasoning and not plan.think:
                    steps.append(("L", True))
            elif tier == "L" and wants_reasoning:
                steps += [("L", False), ("L", True)]
            else:
                steps.append((tier, wants_reasoning and tier in CLOUD_TIERS))
        return steps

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
