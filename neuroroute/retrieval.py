"""Minimal dense retrieval over a local corpus using nomic-embed-text via Ollama."""
from __future__ import annotations

import json

import numpy as np

from .infra import ROOT

INDEX = ROOT / "data" / "index.npz"


class Retriever:
    def __init__(self, llm):
        self.llm = llm
        self.docs: list[str] = []
        self.vecs: np.ndarray | None = None
        if INDEX.exists():
            z = np.load(INDEX, allow_pickle=False)
            self.vecs = z["vecs"]
            self.docs = json.loads(str(z["docs"]))

    def build(self, docs: list[str], batch: int = 32) -> None:
        docs = list(dict.fromkeys(d.strip() for d in docs if d.strip()))  # dedupe, keep order
        vecs = []
        for i in range(0, len(docs), batch):
            vecs.extend(self.llm.embed([f"search_document: {d}" for d in docs[i:i + batch]]))
        self.docs = docs
        self.vecs = self._norm(np.asarray(vecs, dtype=np.float32))
        INDEX.parent.mkdir(parents=True, exist_ok=True)
        np.savez(INDEX, vecs=self.vecs, docs=json.dumps(docs))

    def search(self, query: str, k: int = 3) -> list[tuple[float, str]]:
        if self.vecs is None or not len(self.docs):
            return []
        q = self._norm(np.asarray(self.llm.embed([f"search_query: {query}"]), dtype=np.float32))[0]
        scores = self.vecs @ q
        top = np.argsort(-scores)[:k]
        return [(float(scores[i]), self.docs[i]) for i in top]

    @staticmethod
    def _norm(v: np.ndarray) -> np.ndarray:
        return v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-9)
