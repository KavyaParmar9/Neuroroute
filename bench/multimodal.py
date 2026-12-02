"""Multimodal benchmark (all items held out; nothing here was used for tuning).

vision : ScienceQA questions that come with an image (diagram, map, chart, photo). The question, hint and options
         stay as text, so a text-only model can sometimes answer without the image: the text-only baseline
         (fixed:L) measures how much the image actually adds.
         -> data/bench_mm.jsonl (test split) and data/mm_dev.jsonl (validation split, for design choices)
spoken : the held-out arithmetic, small-talk, high-risk and GSM8K questions read aloud by espeak-ng (robotic
         voice). The router must transcribe them first; compare with the same questions typed. Arithmetic is
         read with operator words ("times"); the 10 bracketed expressions are left out because spoken
         without brackets they mean something else. Dev items (1-10 per type) are synthesized the same way into
         data/mm_dev.jsonl for choosing the speech-recognition model.

  python -m bench.multimodal --n 40
"""
from __future__ import annotations

import json
import subprocess

from bench.datasets import DEV_PER_TYPE, load
from neuroroute.infra import ROOT

MM = ROOT / "data" / "bench_mm.jsonl"
MM_DEV = ROOT / "data" / "mm_dev.jsonl"
MEDIA = ROOT / "data" / "mm"
LETTERS = "ABCDE"
SPOKEN_OPS = {"*": " times ", "/": " divided by ", "+": " plus ", "-": " minus "}


def _scienceqa(split: str, n: int, seed: int = 0) -> list[dict]:
    from datasets import load_dataset

    d = load_dataset("derek-thomas/ScienceQA", split=split).filter(lambda r: r["image"] is not None)
    d = d.shuffle(seed=seed).select(range(n))
    (MEDIA / "images").mkdir(parents=True, exist_ok=True)
    items = []
    for i, r in enumerate(d):
        iid = f"sqa-{split}-{i}"
        path = MEDIA / "images" / f"{iid}.png"
        r["image"].save(path)
        opts = "\n".join(f"{LETTERS[j]}) {c}" for j, c in enumerate(r["choices"]))
        q = (f"Context: {r['hint']}\n\n" if r["hint"] else "") + f"{r['question']}\n{opts}"
        items.append({"id": iid, "type": "vision", "subject": r["subject"], "question": q,
                      "image": str(path.relative_to(ROOT)), "gold": [LETTERS[r["answer"]]]})
    return items


def _spoken(dev: bool = False) -> list[dict]:
    (MEDIA / "audio").mkdir(parents=True, exist_ok=True)
    items = []
    types = ["arithmetic", "chat", "risk", "math"]
    for x in load(types, DEV_PER_TYPE) if dev else load(types, offset=DEV_PER_TYPE):
        text = x["question"]
        if x["type"] == "arithmetic":
            if "(" in text:
                continue
            text = "".join(SPOKEN_OPS.get(ch, ch) for ch in text).replace("= ?", "")
        path = MEDIA / "audio" / f"{x['id']}.wav"
        subprocess.run(["espeak-ng", "-v", "en-us", "-s", "160", "-w", str(path), text], check=True)
        items.append({"id": f"spoken-{x['id']}", "type": "spoken", "task": x["type"], "question": "",
                      "text": x["question"], "audio": str(path.relative_to(ROOT)), "gold": x["gold"]})
    return items


def build(n: int = 40) -> None:
    MM_DEV.write_text("\n".join(json.dumps(x) for x in _scienceqa("validation", n) + _spoken(dev=True)) + "\n")
    items = _scienceqa("test", n) + _spoken()
    MM.write_text("\n".join(json.dumps(x) for x in items) + "\n")


if __name__ == "__main__":
    import argparse
    from collections import Counter

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="ScienceQA image questions per split")
    build(ap.parse_args().n)
    for p in (MM, MM_DEV):
        rows = [json.loads(line) for line in p.read_text().splitlines()]
        print(f"{p.name}: {dict(Counter(x['type'] for x in rows))}")
