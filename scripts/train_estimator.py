"""Train the learned estimator -> data/estimator.pkl.

risk: logistic regression on nomic embeddings. Labels come from MMLU subjects (medicine / law / finance = risky)
      on MMLU validation+dev, plus GSM8K-train and SQuAD-train questions as non-risky. No benchmark item is used.
tier: logistic regression on nomic embeddings, label = cheapest of S/M/L that answered correctly
      (fixed:S/M/L runs on the dev split and the train split). Saved only if its cross-validated accuracy
      beats always predicting the most common tier by MIN_GAIN; otherwise the heuristic start tier is kept.

  python -m scripts.train_estimator
"""
from __future__ import annotations

import json
import pickle

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

from bench.datasets import DEV_PER_TYPE, TRAIN, load
from bench.run import runs_dir
from neuroroute.clients import LLM
from neuroroute.complexity import EMBED_PREFIX, LearnedEstimator

RISK_SUBJECTS = {"clinical_knowledge", "college_medicine", "professional_medicine", "medical_genetics", "anatomy",
                 "nutrition", "virology", "human_aging", "professional_law", "international_law", "jurisprudence",
                 "professional_accounting"}
TIERS = ["S", "M", "L"]
MIN_GAIN = 0.05


def risk_data(n_neg_other: int = 400) -> tuple[list[str], np.ndarray]:
    from datasets import load_dataset

    texts, y = [], []
    for split in ("validation", "dev"):
        for r in load_dataset("cais/mmlu", "all", split=split):
            texts.append(r["question"])
            y.append(int(r["subject"] in RISK_SUBJECTS))
    for name, cfg, col in (("openai/gsm8k", "main", "question"), ("rajpurkar/squad", None, "question")):
        d = load_dataset(name, cfg, split="train").shuffle(seed=0).select(range(n_neg_other))
        texts += d[col]
        y += [0] * n_neg_other
    return texts, np.array(y)


def embed(llm: LLM, texts: list[str], batch: int = 64) -> np.ndarray:
    out = []
    for i in range(0, len(texts), batch):
        out += llm.embed([EMBED_PREFIX + t for t in texts[i:i + batch]])
    return np.asarray(out, dtype=np.float32)


def train_risk(llm: LLM) -> LogisticRegression:
    texts, y = risk_data()
    X = embed(llm, texts)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    p = cross_val_predict(clf, X, y, cv=5, method="predict_proba")[:, 1]
    pred = p >= 0.5
    print(f"risk  train n={len(y)} (risky {y.sum()})  5-fold CV: recall {pred[y == 1].mean():.2f}, "
          f"false-positive rate {pred[y == 0].mean():.2f}")
    return clf.fit(X, y)


def tier_data() -> tuple[list[str], np.ndarray] | None:
    sets = [("dev", load(["math", "mcq"], DEV_PER_TYPE)), ("train", load(path=TRAIN))]
    texts, y = [], []
    for split, items in sets:
        res = {}
        for t in TIERS:
            p = runs_dir(split) / f"fixed_{t}.jsonl"
            if not p.exists():
                return None
            res[t] = {r["id"]: r["correct"] for r in map(json.loads, p.read_text().splitlines())}
        for x in items:
            if not all(x["id"] in res[t] for t in TIERS):
                return None
            texts.append(x["question"])
            y.append(next((t for t in TIERS if res[t][x["id"]]), "L"))   # none correct -> strongest local tier
    return texts, np.array(y)


def train_tier(llm: LLM) -> LogisticRegression | None:
    data = tier_data()
    if data is None:
        print("tier  skipped: run fixed:S/M/L on --split train first (make train-runs)")
        return None
    texts, y = data
    X = embed(llm, texts)
    clf = LogisticRegression(C=0.5, max_iter=2000)
    acc = (cross_val_predict(clf, X, y, cv=5) == y).mean()
    labels, counts = np.unique(y, return_counts=True)
    majority = counts.max() / len(y)
    print(f"tier  train n={len(y)} labels {dict(zip(labels.tolist(), counts.tolist()))}  "
          f"5-fold CV accuracy {acc:.2f} (majority class {majority:.2f})")
    if acc < majority + MIN_GAIN:
        print(f"tier  not saved: does not beat the majority class by {MIN_GAIN:.2f}; heuristic start tier kept")
        return None
    return clf.fit(X, y)


if __name__ == "__main__":
    llm = LLM()
    model = {"risk": train_risk(llm), "risk_threshold": 0.5, "tier": train_tier(llm)}
    LearnedEstimator.PATH.write_bytes(pickle.dumps(model))
    print(f"saved -> {LearnedEstimator.PATH}")
