"""Export benchmark results and the build log for the website -> web/src/data/.

    python -m scripts.export_site_data --runs data/runs
(--runs: the data/runs folder of the checkout that holds the saved benchmark runs)
"""
import argparse
import itertools
import json
import statistics
from collections import defaultdict
from pathlib import Path

from neuroroute.infra import ROOT

NAMES = {
    "fixed:S": "Fixed 0.6B", "fixed:M": "Fixed 4B", "fixed:L": "Fixed 8B",
    "fixed:L+rag": "Fixed 8B + retrieval", "fixed:L+think": "Fixed 8B + reasoning",
    "router+local": "NeuroRoute, local only (heuristic)", "router:learned+local": "NeuroRoute, local only",
    "router:learned": "NeuroRoute, cloud allowed", "fixed:XL": "Fixed gpt-oss-20b (cloud)",
    "fixed:XXL": "Fixed gpt-oss-120b (cloud)", "fixed:VS": "Fixed qwen3-vl 2B", "fixed:VL": "Fixed qwen3-vl 4B",
}
GROUP = {"router:learned": "cloud", "router:learned+local": "local", "router+local": "local",
         "fixed:XL": "fixed-cloud", "fixed:XXL": "fixed-cloud"}


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize(rows: list[dict]) -> dict:
    graded = [r for r in rows if r["correct"] is not None]
    lat = [r["latency_s"] for r in graded]             # graded rows only, as in bench.run.summary
    return {"n": len(graded), "accuracy": sum(r["correct"] for r in graded) / len(graded),
            "mean_latency_s": statistics.fmean(lat), "median_latency_s": statistics.median(lat),
            "cost_per_1k_usd": 1000 * statistics.fmean(r["cost_usd"] for r in graded)}


def per_key(rows, key) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[key(r)].append(r)
    return {k: summarize(v) for k, v in sorted(by.items()) if any(x["correct"] is not None for x in v)}


def calibration(rows: list[dict]) -> dict:
    model = [r for r in rows if r["correct"] is not None and r["final_tier"] != "tool"]
    edges = [0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0001]
    bins, ece = [], 0.0
    for lo, hi in itertools.pairwise(edges):
        b = [r for r in model if lo <= r["confidence"] < hi]
        if b:
            conf, acc = statistics.fmean(r["confidence"] for r in b), statistics.fmean(r["correct"] for r in b)
            ece += len(b) / len(model) * abs(acc - conf)
            bins.append({"lo": lo, "hi": min(hi, 1.0), "n": len(b), "confidence": conf, "accuracy": acc})
    pos = [r["confidence"] for r in model if r["correct"]]
    neg = [r["confidence"] for r in model if not r["correct"]]
    auroc = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))
    return {"n": len(model), "ece": ece, "auroc": auroc, "bins": bins}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT / "data" / "runs")
    ap.add_argument("--progress", type=Path, default=ROOT / "docs" / "progress.md")
    a = ap.parse_args()
    held = {p.stem: load(p) for p in sorted((a.runs / "heldout").glob("*.jsonl"))}
    mm = {p.stem: load(p) for p in sorted((a.runs / "mm").glob("*.jsonl"))}
    out = {"heldout": [], "multimodal": {}, "calibration": {}}
    for rows in held.values():
        system = rows[0]["system"]
        if system not in NAMES:
            continue
        out["heldout"].append({"system": system, "name": NAMES[system], "group": GROUP.get(system, "fixed"),
                               **summarize(rows), "by_type": per_key(rows, lambda r: r["type"])})
    for rows in mm.values():
        system = rows[0]["system"]
        if system not in NAMES:
            continue
        images = [r for r in rows if r["type"] != "spoken"]
        spoken = [r for r in rows if r["type"] == "spoken"]
        out["multimodal"][system] = {"name": NAMES[system],
                                     "images": summarize(images) if images else None,
                                     "spoken": summarize(spoken) if spoken else None,
                                     "spoken_by_task": per_key(spoken, lambda r: r["id"].split("-")[1]) if spoken else {}}
    for key in ("router:learned+local", "router:learned"):
        rows = next((r for r in held.values() if r[0]["system"] == key), None)
        if rows:
            out["calibration"][key] = {"name": NAMES[key], **calibration(rows)}
    dest = ROOT / "web" / "src" / "data" / "results.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    (dest.parent / "progress.md").write_text(a.progress.read_text())
    print(f"wrote {dest} and progress.md: {len(out['heldout'])} held-out systems, {len(out['multimodal'])} multimodal")


if __name__ == "__main__":
    main()
