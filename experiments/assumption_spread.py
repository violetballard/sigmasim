"""How often does a wrong assertion put errors on edges it did not touch? (Table 1)

Run from the repository root, after experiments/assumption_audit.py in oracle mode:
    python experiments/assumption_spread.py
A wrong assertion is an error by construction, so the share of damaged graphs
mixes the error put in with the errors it causes. This separates them: a run
counts as spread if it has a wrong mark on any edge that the assertion did not
set. Writes results/assumption_spread.json.
"""
import glob, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
rows = [json.loads(l) for f in sorted(glob.glob(str(ROOT / "results" / "assume_oracle_part*.jsonl"))) for l in open(f)]


def count(part):
    spread = sum(r["wrong_spread"] > 0 for r in part)
    return {"runs": len(part), "runs_with_spread": spread, "percent": round(100 * spread / len(part), 1),
            "wrong_on_asserted_edges": sum(r["wrong_asserted"] for r in part),
            "wrong_on_other_edges": sum(r["wrong_spread"] for r in part)}


out = {}
for kind in ("direction_right", "direction_reversed", "feedback_denied", "selection_wrong", "context_endogenous"):
    part = [r for r in rows if r["kind"] == kind]
    out[kind] = count(part)
    if kind == "context_endogenous":
        out[kind]["without_selection"] = count([r for r in part if r["selection"] == "none"])
        out[kind]["with_selection"] = count([r for r in part if r["selection"] != "none"])
(ROOT / "results" / "assumption_spread.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
