"""The assumption audit (RQ6): one correct or one wrong assertion, on exact answers and on data.

Run from the repository root: python experiments/assumption_audit.py MODE PART NPARTS
MODE is "oracle" (exact sigma-separation answers) or "data" (tanh links,
Fisher-z at alpha = 0.01, 10,000 rows). Writes results/assume_MODE_partPART.jsonl,
one line per run, with "graph" tying each run to its baseline.
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from sigmasim.assumptions import jci_world, audit_graph
from sigmasim.generate import design_cells
from sigmasim.jci import jci_sample
from sigmasim.scm import random_scm, FisherZ

mode, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
K = 40 if mode == "oracle" else 10
jobs = []
for k in range(K):
    for ci, (c, s) in enumerate(design_cells()):
        for feed in (False, True):
            if feed and c == "none":
                continue
            jobs.append((k, ci, c, s, feed))
with open(ROOT / "results" / f"assume_{mode}_part{part}.jsonl", "w") as out:
    for k, ci, c, s, feed in jobs[part::nparts]:
        g = jci_world(np.random.default_rng([61, k, ci]), np.random.default_rng([62, k, ci]), 7, c, s, feed_context=feed)
        test = None
        if mode == "data":
            scm = random_scm(g, np.random.default_rng([63, k, ci]), kind="tanh")
            x = jci_sample(scm, 10000, np.random.default_rng([64, k, ci]))
            test = FisherZ(x, g.observed, alpha=0.01)
        rows = audit_graph(g, np.random.default_rng([65, k, ci]), test=test)
        gid = f"{k}|{c}|{s}|{int(feed)}"
        for r in rows:
            out.write(json.dumps({"graph": gid, "cycles": c, "selection": s, "fed": feed, **r}) + "\n")
        out.flush()
