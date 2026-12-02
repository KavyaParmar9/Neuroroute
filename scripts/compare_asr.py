"""Compare whisper models on the spoken *dev* items (data/mm_dev.jsonl): word error rate, how many of the
numbers survive transcription, speed, and whether whisper's own confidence flags the bad transcripts.

  python -m scripts.compare_asr base small large-v3-turbo
"""
from __future__ import annotations

import json
import re
import sys

import numpy as np

from bench.multimodal import MM_DEV
from neuroroute.asr import ASR
from neuroroute.infra import ROOT

SMALL_NUMBERS = {w: str(i) for i, w in enumerate(
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
     "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"])}
SPOKEN_OPS = {"*": "times", "/": "divided by", "+": "plus", "-": "minus"}


def words(text: str) -> list[str]:
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.lower())
    text = "".join(f" {SPOKEN_OPS[c]} " if c in SPOKEN_OPS else c for c in text)
    text = re.sub(r"[^\w.\s]|(?<!\d)\.|\.(?!\d)", " ", text)
    return [SMALL_NUMBERS.get(w, w) for w in text.split()]


def wer(ref: list[str], hyp: list[str]) -> float:
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[-1] / max(1, len(ref))


def _nums(s: str) -> list[float]:
    return [float(n) for n in re.findall(r"\d+(?:\.\d+)?", " ".join(words(s)))]


def numbers_ok(ref: str, hyp: str) -> bool:
    return _nums(ref) == _nums(hyp)


if __name__ == "__main__":
    items = [x for x in map(json.loads, MM_DEV.read_text().splitlines()) if x["type"] == "spoken"]
    rows = {}
    for name in sys.argv[1:] or ["base", "small", "large-v3-turbo"]:
        asr = ASR(name)
        asr.transcribe(str(ROOT / items[0]["audio"]))                     # load the model outside the timing
        out = []
        for x in items:
            text, secs, lp = asr.transcribe(str(ROOT / x["audio"]))
            out.append({"id": x["id"], "wer": wer(words(x["text"]), words(text)), "nums": numbers_ok(x["text"], text),
                        "secs": secs, "logprob": lp, "text": text})
        rows[name] = out
        print(f"{name:15} WER {np.mean([r['wer'] for r in out]):.3f}  numbers intact {np.mean([r['nums'] for r in out]):.2f}"
              f"  clips with WER>0.2: {sum(r['wer'] > 0.2 for r in out):2}/{len(out)}  mean {np.mean([r['secs'] for r in out]):.2f} s")
    if "base" in rows:   # does base's own confidence identify its bad transcripts?
        b = rows["base"]
        print("\nbase: logprob threshold -> clips escalated | bad clips (WER>0.2) caught")
        bad = [r["wer"] > 0.2 for r in b]
        for t in (-0.2, -0.3, -0.4, -0.5, -0.6, -0.8):
            esc = [r["logprob"] < t for r in b]
            caught = sum(e and w for e, w in zip(esc, bad))
            print(f"  {t:5}: {sum(esc):2}/{len(b)} escalated | {caught}/{sum(bad)} bad caught")
    (ROOT / "data" / "asr_compare.json").write_text(json.dumps(rows, indent=1))
