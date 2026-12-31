"""Fisher-z vs RCoT on the same strongly nonlinear data (sin links, strong edges).

Run from the repository root: python experiments/data_rcot.py PART NPARTS
Writes results/rcot_partPART.jsonl.
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sigmasim.finite import DataCell, run_data

part, nparts = int(sys.argv[1]), int(sys.argv[2])
jobs = []
for cycles, sel in (("none", "none"), ("none", "random2"), ("c2", "none"), ("c2", "on_cycle"), ("c3", "none")):
    for test in ("fisherz", "rcot"):
        for k in range(40):
            jobs.append((DataCell(7, cycles, 0, sel, 2.0, "sin", 10000, test=test, strength=(0.7, 0.95)), k))
with open(ROOT / "results" / f"rcot_part{part}.jsonl", "w") as out:
    for cell, k in jobs[part::nparts]:
        out.write(json.dumps(run_data(cell, k)) + "\n"); out.flush()
