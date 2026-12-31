"""How often each kind of claim makes FCI's rules clash (Section 4.5).

A clash is a rule asking to change a mark that is already set. Counts each audit run's clashes beyond
those of the correct-background run on the same graph.
Run from the repository root, after experiments/assumption_audit.py: python experiments/clash_check.py
Reads results/assume_{oracle,data}_part*.jsonl, writes results/clash_check.json.
"""
import glob, json
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
out = {}
for mode in ("oracle", "data"):
    rows = [json.loads(l) for f in sorted(glob.glob(str(ROOT / "results" / f"assume_{mode}_part*.jsonl"))) for l in open(f)]
    base = {r["graph"]: r["conflicts"] for r in rows if r["kind"] == "baseline"}
    extra = defaultdict(list)
    for r in rows:
        if r["kind"] != "baseline":
            extra[r["kind"]].append(r["conflicts"] - base[r["graph"]])
    out[mode] = {k: {"runs": len(v), "runs_with_extra_clashes": sum(x > 0 for x in v), "extra_clashes": sum(v)} for k, v in extra.items()}
(ROOT / "results" / "clash_check.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
