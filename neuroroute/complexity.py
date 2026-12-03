"""Complexity estimator: query -> features -> (task type, difficulty, risk, needs_retrieval).

v0 is a transparent heuristic. `LearnedEstimator` refines it with models trained by
scripts/train_estimator.py: an embedding risk classifier and a tier classifier labelled with
the *cheapest tier that answered correctly*.
"""
from __future__ import annotations

import pickle
import re
from dataclasses import dataclass, field

from .infra import ROOT
from .tools import extract_expression

TIER_LADDER = ["S", "M", "L", "XL", "G", "XXL"]   # G = Gemini (second cloud provider)
VISION_LADDER = ["VS", "VL"]           # image inputs: small -> large vision-language model

RISK_WORDS = re.compile(r"\b(dose|dosage|mg|medic\w*|drug\w*|pill\w*|symptom\w*|diagnos\w*|pregnan\w*|overdose|"
                        r"blood|donor|transfusion|body temperature|fever|vaccin\w*|poison\w*|toxic|bleach|ammonia|"
                        r"aspirin|ibuprofen|paracetamol|acetaminophen|antibiotic\w*|"
                        r"legal|lawsuit|contract|minor|liab\w*|tax\w*|invest\w*|loan|mortgage|suicid\w*|emergency)\b",
                        re.IGNORECASE)
MATH_WORDS = re.compile(r"\b(how many|how much|total|percent|average|each|per|remaining|left|profit|"
                        r"cost|times|twice|half|sum|difference|ratio)\b", re.IGNORECASE)
LOOKUP_WORDS = re.compile(r"\b(according to|in the passage|based on|which (company|year|country)|"
                          r"who (was|is|founded|wrote)|when (did|was))\b", re.IGNORECASE)
CODE_WORDS = re.compile(r"(```|\bdef |\bfunction\b|\bclass\b|\bpython\b|\bjavascript\b|\bsql\b|\bregex\b)", re.IGNORECASE)
MCQ = re.compile(r"(^|\n)\s*\(?[A-D][).:]\s", re.MULTILINE)
CHAT = re.compile(r"^\s*(hi|hello|hey|thanks|thank you|good (morning|night)|how are you)\b", re.IGNORECASE)


@dataclass
class Estimate:
    task_type: str            # arithmetic | chat | mcq | math | rag | code | general
    difficulty: float         # 0 (trivial) .. 1 (hard)
    risk: bool
    needs_retrieval: bool
    start_tier: str
    features: dict = field(default_factory=dict)


def features(q: str, has_context: bool = False) -> dict:
    numbers = re.findall(r"\d+(?:\.\d+)?", q)
    return {
        "n_chars": len(q),
        "n_words": len(q.split()),
        "n_numbers": len(numbers),
        "n_sentences": max(1, len(re.findall(r"[.!?](\s|$)", q))),
        "math_words": len(MATH_WORDS.findall(q)),
        "lookup_words": len(LOOKUP_WORDS.findall(q)),
        "risk_words": len(RISK_WORDS.findall(q)),
        "code": int(bool(CODE_WORDS.search(q))),
        "mcq": int(bool(MCQ.search(q))),
        "chat": int(bool(CHAT.search(q))),
        "pure_arith": int(extract_expression(q) is not None),
        "has_context": int(has_context),
    }


class HeuristicEstimator:
    def estimate(self, q: str, has_context: bool = False, has_image: bool = False) -> Estimate:
        f = features(q, has_context)
        risk = f["risk_words"] > 0
        if has_image:
            return Estimate("vision", 0.5, False, False, "VS", f)
        if f["pure_arith"]:
            return Estimate("arithmetic", 0.0, False, False, "S", f)
        if f["chat"] and f["n_words"] < 12:
            return Estimate("chat", 0.05, False, False, "S", f)
        if f["code"]:
            t = "code"
        elif f["mcq"]:
            t = "mcq"
        elif f["n_numbers"] >= 2 and f["math_words"] >= 1:
            t = "math"
        elif f["lookup_words"] or f["has_context"]:
            t = "rag"
        else:
            t = "general"
        # difficulty: length + number density + multi-step cues, squashed to 0..1
        d = (min(f["n_words"], 200) / 200 * 0.4 + min(f["n_numbers"], 8) / 8 * 0.3
             + min(f["n_sentences"], 6) / 6 * 0.3)
        if t == "math":
            d = max(d, 0.5)
        start = "S" if d < 0.25 else "M" if d < 0.6 else "L"
        if risk:
            start = "L"
        return Estimate(t, round(d, 3), risk, t == "rag", start, f)


EMBED_PREFIX = "classification: "   # nomic-embed-text task prefix


class LearnedEstimator(HeuristicEstimator):
    """Heuristic estimate, refined by trained models (scripts/train_estimator.py) on the query embedding:
    a risk classifier (adds risk the keyword list misses) and a tier classifier predicting the cheapest
    sufficient tier. Falls back to heuristics when a model is missing."""

    PATH = ROOT / "data" / "estimator.pkl"

    def __init__(self, embed=None):
        self.models = pickle.loads(self.PATH.read_bytes()) if self.PATH.exists() else {}
        self.embed = embed   # texts -> vectors

    def estimate(self, q: str, has_context: bool = False, has_image: bool = False) -> Estimate:
        est = super().estimate(q, has_context, has_image)
        tier, risk = self.models.get("tier"), self.models.get("risk")
        if est.task_type in ("arithmetic", "chat", "vision") or not self.embed or (tier is None and risk is None):
            return est
        x = self.embed([EMBED_PREFIX + q])
        if tier is not None:
            est.start_tier = str(tier.predict(x)[0])
        if risk is not None and not est.risk:
            est.risk = bool(risk.predict_proba(x)[0, 1] >= self.models["risk_threshold"])
        if est.risk and TIER_LADDER.index(est.start_tier) < TIER_LADDER.index("L"):
            est.start_tier = "L"
        return est
