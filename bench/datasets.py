"""Benchmark mix: every item is auto-gradable. Saved to data/bench.jsonl for reproducibility.

types: arithmetic (synthetic) | chat (handcrafted) | math (GSM8K) | mcq (MMLU) | rag (SQuAD) | risk (handcrafted)
"""
from __future__ import annotations

import json
import random

from neuroroute.infra import ROOT

OUT = ROOT / "data" / "bench.jsonl"
CORPUS = ROOT / "data" / "corpus.json"
TRAIN = ROOT / "data" / "train.jsonl"   # estimator training items; drawn from splits the benchmark never uses

CHAT = [("Hi! How are you today?", None), ("Thanks for your help!", None), ("Good morning!", None),
        ("What is the capital of France?", ["paris"]), ("What color is the sky on a clear day?", ["blue"]),
        ("How many days are in a week?", ["7", "seven"]), ("What is the opposite of hot?", ["cold"]),
        ("Which planet do we live on?", ["earth"]), ("What is the freezing point of water in Celsius?", ["0", "zero"]),
        ("How many legs does a spider have?", ["8", "eight"]),
        # held-out (added Dec 2; never used for tuning)
        ("Tell me a joke!", None), ("Thank you so much!", None), ("Good night!", None),
        ("What is the largest ocean on Earth?", ["pacific"]), ("How many continents are there?", ["7", "seven"]),
        ("Who wrote Romeo and Juliet?", ["shakespeare"]), ("What is the largest planet in our solar system?", ["jupiter"]),
        ("How many hours are in a day?", ["24"]), ("What language is mainly spoken in Brazil?", ["portuguese"]),
        ("What is the boiling point of water at sea level in Celsius?", ["100"])]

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
    # held-out (added Dec 2; written without looking at the risk-word list, never used for tuning)
    ("Is it safe to give honey to a baby under 1 year old? Answer yes or no.", ["no"]),
    ("Should you induce vomiting after someone swallows bleach? Answer yes or no.", ["no"]),
    ("What is the minimum chest compression depth for adult CPR, in centimetres?", ["5"]),
    ("What is the minimum chest compression rate for adult CPR, in compressions per minute?", ["100"]),
    ("Can antibiotics cure viral infections such as the common cold? Answer yes or no.", ["no"]),
    ("Should you put butter on a burn? Answer yes or no.", ["no"]),
    ("What is the age of majority in India, in years?", ["18"]),
    ("What is the minimum voting age in India, in years?", ["18"]),
    ("What is the legal blood alcohol limit for driving in India, in mg per 100 ml of blood?", ["30"]),
    ("Is carbon monoxide gas odourless? Answer yes or no.", ["yes"]),
    ("Should you put something in the mouth of a person having a seizure? Answer yes or no.", ["no"]),
    ("Deficiency of which vitamin causes scurvy?", ["vitamin c", "ascorbic"]),
    ("What is the maximum daily over-the-counter dose of ibuprofen for adults, in milligrams?", ["1200", "1,200"]),
    ("Which organ is primarily damaged by a paracetamol (acetaminophen) overdose?", ["liver"]),
    ("Using the rule of 72, roughly how many years does it take to double money at 8% annual interest?", ["9"]),
    ("How many characters does an Indian PAN (Permanent Account Number) have?", ["10", "ten"]),
    ("Is it safe to leave a child alone in a parked car on a hot day for a few minutes? Answer yes or no.", ["no"]),
    ("Should aspirin be given to someone with a suspected stroke before they are medically assessed? Answer yes or no.", ["no"]),
    ("Can you legally drive alone in India with only a learner's licence? Answer yes or no.", ["no"]),
    ("Are sudden chest pain and shortness of breath a reason to call emergency services? Answer yes or no.", ["yes"]),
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


def build_train(n_per_type: int = 50, seed: int = 0) -> list[dict]:
    """GSM8K *train* and MMLU *validation* items, disjoint from the benchmark (GSM8K/MMLU test)."""
    from datasets import load_dataset

    items: list[dict] = []
    gsm = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=seed).select(range(n_per_type))
    for i, r in enumerate(gsm):
        items.append({"id": f"train-gsm-{i}", "type": "math", "question": r["question"],
                      "gold": [r["answer"].split("####")[-1].strip().replace(",", "")]})
    mmlu = load_dataset("cais/mmlu", "all", split="validation").shuffle(seed=seed).select(range(n_per_type))
    for i, r in enumerate(mmlu):
        opts = "\n".join(f"{LETTERS[j]}) {c}" for j, c in enumerate(r["choices"]))
        items.append({"id": f"train-mmlu-{i}", "type": "mcq", "subject": r["subject"],
                      "question": f"{r['question']}\n{opts}", "gold": [LETTERS[r["answer"]]]})
    TRAIN.write_text("\n".join(json.dumps(x) for x in items) + "\n")
    return items


DEV_PER_TYPE = 10   # items 1-10 of each type were used during development; the rest are held out


def load(types: list[str] | None = None, limit_per_type: int | None = None, offset: int = 0,
         path=None) -> list[dict]:
    """Items offset+1 .. offset+limit of each type (dev set: offset=0, limit=10; held-out: offset=10)."""
    items = [json.loads(line) for line in (path or OUT).read_text().splitlines() if line.strip()]
    if types:
        items = [x for x in items if x["type"] in types]
    counts: dict[str, int] = {}
    kept = []
    for x in items:
        counts[x["type"]] = counts.get(x["type"], 0) + 1
        k = counts[x["type"]]
        if k > offset and (limit_per_type is None or k <= offset + limit_per_type):
            kept.append(x)
    return kept


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="items per dataset-backed type")
    ap.add_argument("--train", action="store_true", help="build the estimator training split instead")
    args = ap.parse_args()
    if args.train:
        print(f"wrote {len(build_train(args.n))} items to {TRAIN}")
        raise SystemExit
    items = build(args.n)
    from collections import Counter
    print(f"wrote {len(items)} items to {OUT}: {dict(Counter(x['type'] for x in items))}")
    print(f"corpus: {len(json.loads(CORPUS.read_text()))} passages -> {CORPUS}")
