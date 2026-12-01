"""Embed the benchmark corpus (SQuAD passages + distractors) into data/index.npz."""
import json
import time

from bench.datasets import CORPUS
from neuroroute.clients import LLM
from neuroroute.retrieval import Retriever

docs = json.loads(CORPUS.read_text())
t0 = time.time()
Retriever(LLM()).build(docs)
print(f"indexed {len(docs)} passages in {time.time() - t0:.0f}s")
