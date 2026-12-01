"""Answer extraction + grading per task type."""
from __future__ import annotations

import re
import string


def _norm(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation) - {"-", "."})
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _last_number(text: str) -> str | None:
    m = re.search(r"answer\s*[:=]\s*\$?\s*(-?[\d,]*\.?\d+)", text, re.IGNORECASE)
    nums = [m.group(1)] if m else re.findall(r"-?[\d,]*\.?\d+", text)
    if not nums:
        return None
    n = nums[-1].replace(",", "")
    try:
        f = float(n)
        return str(int(f)) if f.is_integer() else str(f)
    except ValueError:
        return None


def is_correct(item: dict, answer: str) -> bool | None:
    """None = ungradable (e.g. small talk with no gold)."""
    gold = item.get("gold")
    if not gold:
        return None
    t = item["type"]
    if t in ("arithmetic", "math"):
        pred = _last_number(answer)
        try:
            return pred is not None and abs(float(pred) - float(gold[0])) < 1e-6
        except ValueError:
            return False
    if t == "mcq":
        m = re.search(r"\b([A-D])\b", answer.strip())
        return bool(m) and m.group(1) == gold[0]
    pred = _norm(answer)
    return any(_norm(g) in pred for g in gold)
