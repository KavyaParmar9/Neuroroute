"""Confidence estimation for a single answer. Cheap signals first, verifier model optional.

Day 4/5: calibrate the combined score against benchmark correctness (reliability diagram, ECE).
"""
from __future__ import annotations

import re

HEDGES = re.compile(r"\b(i('m| am) not sure|i don'?t know|cannot determine|unclear|might be|possibly|"
                    r"as an ai|i cannot)\b", re.IGNORECASE)


def format_ok(task_type: str, answer: str) -> bool:
    if not answer.strip():
        return False
    if task_type == "mcq":
        return bool(re.search(r"\b[A-D]\b", answer))
    if task_type == "vision":                   # ScienceQA: 2-5 options
        return bool(re.search(r"\b[A-E]\b", answer))
    if task_type in ("math", "arithmetic"):
        return bool(re.search(r"-?\d", answer))
    return True


def heuristic_confidence(task_type: str, answer: str, truncated: bool, tier: str,
                         answer_prob: float | None = None) -> float:
    """Tier prior, or the model's own probability for its answer token when available (answer_prob)."""
    score = answer_prob if answer_prob is not None else {"S": 0.55, "M": 0.7, "L": 0.8, "XL": 0.88, "G": 0.9, "XXL": 0.92}.get(tier, 0.6)
    if not format_ok(task_type, answer):
        score -= 0.4
    if truncated:
        score -= 0.3
    if HEDGES.search(answer):
        score -= 0.2
    return max(0.0, min(1.0, score))


VERIFY_PROMPT = """You are a strict grader. Decide whether the proposed answer to the question is correct.
Question:
{question}

Proposed answer:
{answer}

Reply with exactly one line: VERDICT: CORRECT or VERDICT: INCORRECT, then CONFIDENCE: <0-10>."""


def parse_verdict(text: str) -> float | None:
    """Map verifier output to P(correct). None if unparseable."""
    v = re.search(r"VERDICT:\s*(CORRECT|INCORRECT)", text, re.IGNORECASE)
    c = re.search(r"CONFIDENCE:\s*(\d+(?:\.\d+)?)", text, re.IGNORECASE)
    if not v:
        return None
    conf = min(10.0, float(c.group(1))) / 10 if c else 0.7
    return 0.5 + conf / 2 if v.group(1).upper() == "CORRECT" else 0.5 - conf / 2


def combine(heuristic: float, verifier: float | None) -> float:
    return heuristic if verifier is None else 0.4 * heuristic + 0.6 * verifier
