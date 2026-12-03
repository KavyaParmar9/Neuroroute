"""Turns a complexity estimate into an execution plan (the per-query computation graph)."""
from __future__ import annotations

from dataclasses import dataclass, field

from .complexity import TIER_LADDER, VISION_LADDER, Estimate

CLOUD_TIERS = ("XL", "G", "XXL")
# Quality-first start tiers when the cloud is allowed. Measured Dec 2 (docs/progress.md): on this laptop the
# Groq tiers answer as fast as the local ones and far more accurately (train MCQ: 120B 92% vs local 4B 64%;
# train math: 20B 94.5% vs local 8B 91.5% at 2 s vs 17.5 s). The local ladder is the offline fallback.
# Dec 3, train math: gemini-3.5-flash-lite 97% vs gpt-oss-20b 94.5% / gpt-oss-120b 94% at the same latency.
CLOUD_START = {"mcq": "XXL", "math": "G"}   # high-risk -> XXL too; everything else -> XL


@dataclass
class Plan:
    tool: str | None = None           # "calculator" or None
    retrieve: bool = False
    tier: str = "S"
    think: bool = False
    verify: bool = False
    max_tier: str = "XL"              # escalation ceiling
    budget_s: float = 60.0            # latency budget for the whole query
    budget_usd: float = 0.002         # cost budget (shadow + real)
    confidence_threshold: float = 0.7
    label: str = "router"
    notes: list[str] = field(default_factory=list)

    def ladder(self) -> list[str]:
        ladder = VISION_LADDER if self.tier in VISION_LADDER else TIER_LADDER
        i, j = ladder.index(self.tier), ladder.index(self.max_tier)
        return ladder[i:j + 1]


def plan_for(est: Estimate, allow_cloud: bool = True) -> Plan:
    p = Plan(tier=est.start_tier, retrieve=est.needs_retrieval)
    if not allow_cloud:
        p.max_tier = "L"
    if est.task_type == "arithmetic":
        p.tool, p.notes = "calculator", ["pure arithmetic -> calculator, no model"]
        return p
    if est.task_type == "vision":
        # measured (ScienceQA validation): image encoding dominates, so 2B is only ~3 s faster than 4B;
        # a 2B -> 4B ladder lost to 4B alone (87.5% / 14.8 s vs 92.5% / 15.9 s)
        p.tier, p.max_tier = "VL", "VL"
        p.notes.append("image input -> vision model")
        return p
    if est.task_type == "chat":
        p.max_tier, p.budget_s = "S", 5
        p.notes.append("small talk -> smallest model, no escalation")
        return p
    if allow_cloud:
        p.tier, p.max_tier = ("XXL" if est.risk else CLOUD_START.get(est.task_type, "XL")), "XXL"
        p.notes.append(f"quality-first -> cloud {p.tier}")
        if est.risk:
            p.confidence_threshold, p.budget_usd = 0.85, 0.02
            p.notes.append("high-risk -> strongest model, higher confidence bar")
        if p.retrieve:
            p.notes.append("knowledge lookup -> retrieval")
        return p
    if est.difficulty < 0.25 and not est.risk:
        p.confidence_threshold = 0.5   # short factual queries: accept the small model's answer
    if est.task_type == "math":
        p.think = est.difficulty >= 0.6
        p.budget_s = 180
        p.notes.append("multi-step math -> reasoning" if p.think else "math -> no-think first")
    if est.task_type in ("code", "mcq"):
        # measured: qwen3:0.6b is ~50% on MMLU, near chance for 4 options -> start at M
        p.tier = max(p.tier, "M", key=TIER_LADDER.index)
    if est.risk:
        p.verify, p.confidence_threshold, p.budget_usd = True, 0.85, 0.02
        p.notes.append("high-risk -> verifier + higher confidence bar")
    if p.retrieve:
        p.notes.append("knowledge lookup -> retrieval")
    return p


def fixed_plan(tier: str, think: bool = False, retrieve: bool = False, verify: bool = False) -> Plan:
    """Baselines: one fixed pipeline for every query, no escalation."""
    name = f"fixed:{tier}" + ("+think" if think else "") + ("+rag" if retrieve else "") + ("+verify" if verify else "")
    return Plan(tier=tier, think=think, retrieve=retrieve, verify=verify, max_tier=tier,
                budget_s=1e9, budget_usd=1e9, confidence_threshold=0.0, label=name)
