"""Re-apply the current grader to saved runs (non-math types only: stored math answers may be truncated)."""
import glob
import json
from pathlib import Path

from bench.grade import is_correct
from neuroroute.infra import ROOT

items = {json.loads(line)["id"]: json.loads(line) for line in (ROOT / "data" / "bench.jsonl").read_text().splitlines()}
for path in sorted(glob.glob(str(ROOT / "data" / "runs" / "**" / "*.jsonl"), recursive=True)):
    rows, changed = [json.loads(line) for line in Path(path).read_text().splitlines()], 0
    for r in rows:
        if r["type"] in ("math", "arithmetic") or r["id"] not in items:   # other datasets (train, multimodal)
            continue
        new = is_correct(items[r["id"]], r["answer"])
        if new != r["correct"]:
            print(f"  {path.split('/')[-1]:<22} {r['id']:<34} {r['correct']} -> {new}  | {r['answer'][:60]!r}")
            r["correct"], changed = new, changed + 1
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"{path.split('/')[-1]}: {changed} regraded")
