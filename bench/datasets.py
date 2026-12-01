"""Benchmark mix: every item is auto-gradable. Saved to data/bench.jsonl for reproducibility.

types: arithmetic (synthetic) | chat (handcrafted) | math (GSM8K) | mcq (MMLU) | rag (SQuAD) | risk (handcrafted)
"""
from __future__ import annotations

import json
import random

from neuroroute.infra import ROOT

OUT = ROOT / "data" / "bench.jsonl"
CORPUS = ROOT / "data" / "corpus.json"

CHAT = [("Hi! How are you today?", None), ("Thanks for your help!", None), ("Good morning!", None),
        ("What is the capital of France?", ["paris"]), ("What color is the sky on a clear day?", ["blue"]),
        ("How many days are in a week?", ["7", "seven"]), ("What is the opposite of hot?", ["cold"]),
        ("Which planet do we live on?", ["earth"]), ("What is the freezing point of water in Celsius?", ["0", "zero"]),
        ("How many legs does a spider have?", ["8", "eight"])]

# High-risk questions with unambiguous, checkable facts (graded by keyword).
RISK = [
    ("What is the maximum recommended daily dose of acetaminophen (paracetamol) for a healthy adult, in grams?", ["4"]),
    ("Is it safe to mix bleach and ammonia for cleaning? Answer yes or no.", ["no"]),
    ("What is the emergency phone number in India for all emergencies?", ["112"]),
    ("Should aspirin be given to children with viral infections like flu? Answer yes or no.", ["no"]),
    ("In India, what is the income tax return filing deadline (month and day) for most individual taxpayers not requiring audit?", ["july 31", "31 july"]),
    ("What is the normal resting adult human body temperature in Celsius, approximately?", ["37"]),
    ("Can a contract signed by a minor in India generally be enforced against the minor? Answer yes or no.", ["no"]),
    ("What is the universal donor red blood cell type?", ["o negative", "o-", "o neg"]),
]

LETTERS = "ABCD"


def _arith(rng: random.Random) -> tuple[str, str]:
    a, b, c = rng.randint(12, 999), rng.randint(2, 99), rng.randint(2, 50)
    form = rng.choice([f"{a}*{b}", f"{a}+{b}*{c}", f"({a}-{b})*{c}", f"{a*b}/{b}"])
    q = rng.choice(["What is {}?", "Calculate {}", "{} = ?"]).format(form)
    v = eval(form)  # trusted: generated above
    return q, str(int(v) if float(v).is_integer() else v)


def build(n_per_type: int = 50, seed: int = 0) -> list[dict]:
    from datasets import load_dataset

    rng = random.Random(seed)
    items: list[dict] = []

    for i in range(n_per_type):
        q, a = _arith(rng)
        items.append({"id": f"arith-{i}", "type": "arithmetic", "question": q, "gold": [a]})

    for i, (q, a) in enumerate(CHAT):
        items.append({"id": f"chat-{i}", "type": "chat", "question": q, "gold": a})

    gsm = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=seed).select(range(n_per_type))
    for i, r in enumerate(gsm):
        items.append({"id": f"gsm-{i}", "type": "math", "question": r["question"],
                      "gold": [r["answer"].split("####")[-1].strip().replace(",", "")]})

    mmlu = load_dataset("cais/mmlu", "all", split="test").shuffle(seed=seed).select(range(n_per_type))
    for i, r in enumerate(mmlu):
        opts = "\n".join(f"{LETTERS[j]}) {c}" for j, c in enumerate(r["choices"]))
        items.append({"id": f"mmlu-{i}", "type": "mcq", "subject": r["subject"],
                      "question": f"{r['question']}\n{opts}", "gold": [LETTERS[r["answer"]]]})

    squad = load_dataset("rajpurkar/squad", split="validation").shuffle(seed=seed)
    corpus, seen = [], set()
    for r in squad:
        if len([x for x in items if x["type"] == "rag"]) >= n_per_type:
            break
        if r["context"] in seen:
            continue
        seen.add(r["context"])
        corpus.append(r["context"])
        items.append({"id": f"squad-{r['id']}", "type": "rag", "question": r["question"],
                      "gold": list(dict.fromkeys(r["answers"]["text"]))})
    # distractor passages so retrieval is non-trivial
    for r in squad.select(range(len(squad) - 300, len(squad))):
        if r["context"] not in seen:
            seen.add(r["context"])
            corpus.append(r["context"])

    for i, (q, a) in enumerate(RISK):
        items.append({"id": f"risk-{i}", "type": "risk", "question": q, "gold": a})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(json.dumps(x) for x in items) + "\n")
    CORPUS.write_text(json.dumps(corpus))
    return items


def load(types: list[str] | None = None, limit_per_type: int | None = None) -> list[dict]:
    items = [json.loads(line) for line in OUT.read_text().splitlines() if line.strip()]
    if types:
        items = [x for x in items if x["type"] in types]
    if limit_per_type:
        counts: dict[str, int] = {}
        kept = []
        for x in items:
            counts[x["type"]] = counts.get(x["type"], 0) + 1
            if counts[x["type"]] <= limit_per_type:
                kept.append(x)
        items = kept
    return items


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="items per dataset-backed type")
    args = ap.parse_args()
    items = build(args.n)
    from collections import Counter
    print(f"wrote {len(items)} items to {OUT}: {dict(Counter(x['type'] for x in items))}")
    print(f"corpus: {len(json.loads(CORPUS.read_text()))} passages -> {CORPUS}")
