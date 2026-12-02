"""Answer extraction + grading per task type."""
from __future__ import annotations

import re
import string

# typographic characters some models emit (gpt-oss: non-breaking hyphen, narrow no-break space) -> ASCII
_TYPO = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
                       "\u00a0": " ", "\u202f": " ", "\u2009": " ", "\u2018": "'", "\u2019": "'",
                       "\u201c": '"', "\u201d": '"'})


def _norm(s: str) -> str:
    s = s.translate(_TYPO).lower()
    s = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", s)        # "ancestor-veneration" == "ancestor veneration"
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
    if t == "vision":                                      # ScienceQA: 2-5 options
        m = re.search(r"\b([A-E])\b", answer.strip())
        return bool(m) and m.group(1) == gold[0]
    pred = _norm(answer)
    if {_norm(g) for g in gold} <= {"yes", "no"}:          # yes/no: the first yes/no word is the verdict
        m = re.search(r"\b(yes|no)\b", pred)
        return bool(m) and m.group(1) in {_norm(g) for g in gold}
    for g in map(_norm, gold):
        # short golds ("18", "c", "pacific") must match a whole word, not a substring ("18" in "180")
        if (re.search(rf"(?<![\w.]){re.escape(g)}(?![\w])", pred) if len(g) <= 4 else g in pred):
            return True
    return False
