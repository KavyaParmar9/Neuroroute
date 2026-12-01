"""Run the router or a fixed baseline over the benchmark and summarise accuracy / latency / cost.

Examples:
  python -m bench.run --system router --per-type 10
  python -m bench.run --system fixed:S
  python -m bench.run --system fixed:L+think --per-type 15        # slow baseline: use a subset
  python -m bench.run --system fixed:L+rag
  python -m bench.run --summary                                   # table over all saved runs
  python -m bench.run --split heldout --system router             # held-out set (items 11+ of each type)
  python -m bench.run --split heldout --summary
  python -m bench.run --split heldout --system router:learned     # router with the trained estimator
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from bench.datasets import DEV_PER_TYPE, TRAIN, load
from bench.grade import is_correct
from neuroroute.infra import ROOT
from neuroroute.planner import fixed_plan
from neuroroute.router import NeuroRoute

RUNS = ROOT / "data" / "runs"
TASK_TYPE = {"arithmetic": "arithmetic", "chat": "chat", "math": "math", "mcq": "mcq", "rag": "rag", "risk": None}


def parse_system(s: str):
    if s in ("router", "router:learned"):
        return None
    tier, *mods = s.removeprefix("fixed:").split("+")
    return fixed_plan(tier, think="think" in mods, retrieve="rag" in mods, verify="verify" in mods)


def runs_dir(split: str):
    return RUNS if split == "dev" else RUNS / split


def run(system: str, per_type: int | None, types: list[str] | None, allow_cloud: bool,
        split: str = "dev") -> pd.DataFrame:
    nr = NeuroRoute(allow_cloud=allow_cloud, learned=system == "router:learned")
    if split == "dev":
        items = load(types, per_type or DEV_PER_TYPE)
    elif split == "train":
        items = load(types, per_type, path=TRAIN)
    else:
        items = load(types, per_type, offset=DEV_PER_TYPE)
    out_dir = runs_dir(split)
    out_path = out_dir / f"{system.replace(':', '_').replace('+', '-')}.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out_path.read_text().splitlines()} if out_path.exists() else set()
    t_start = time.time()
    with open(out_path, "a") as f:
        for k, item in enumerate(items, 1):
            if item["id"] in done:
                continue
            plan = parse_system(system)
            tr = nr.answer(item["question"], plan=plan, task_type=TASK_TYPE[item["type"]], tag=system)
            row = {"id": item["id"], "type": item["type"], "system": system, "correct": is_correct(item, tr.answer),
                   "latency_s": tr.latency_s, "cost_usd": tr.cost_usd, "confidence": tr.confidence,
                   "final_tier": tr.final_tier, "n_steps": len(tr.steps), "stop": tr.stop_reason,
                   "answer": tr.answer}
            f.write(json.dumps(row) + "\n")
            f.flush()
            mark = {True: "✓", False: "✗", None: "·"}[row["correct"]]
            print(f"[{k}/{len(items)}] {mark} {item['type']:<10} {tr.final_tier:<5} {tr.latency_s:6.1f}s "
                  f"${tr.cost_usd:.6f}  {item['id']}", flush=True)
    print(f"done in {(time.time() - t_start) / 60:.1f} min -> {out_path}")
    return summary(split)


def summary(split: str = "dev") -> pd.DataFrame:
    rows = [json.loads(l) for p in runs_dir(split).glob("*.jsonl") for l in p.read_text().splitlines() if l.strip()]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    g = df[df["correct"].notna()].groupby("system")
    s = pd.DataFrame({
        "n": g.size(),
        "accuracy": g["correct"].mean().round(3),
        "mean_latency_s": g["latency_s"].mean().round(2),
        "p50_latency_s": g["latency_s"].median().round(2),
        "cost_per_1k_queries_usd": (g["cost_usd"].mean() * 1000).round(4),
    }).sort_values("cost_per_1k_queries_usd")
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="router", help="router | router:learned | fixed:S | fixed:M | fixed:L+think | fixed:L+rag | fixed:XL ...")
    ap.add_argument("--per-type", type=int, default=None, help="limit items per task type")
    ap.add_argument("--types", nargs="*", default=None)
    ap.add_argument("--no-cloud", action="store_true", help="router may not escalate to DeepSeek")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--split", default="dev", choices=["dev", "heldout", "train"],
                    help="dev = items 1-10 per type (used while tuning); heldout = items 11+ (never tuned on); "
                         "train = estimator training items (data/train.jsonl)")
    a = ap.parse_args()
    pd.set_option("display.width", 160)
    print((summary(a.split) if a.summary else run(a.system, a.per_type, a.types, not a.no_cloud, a.split)).to_string())
