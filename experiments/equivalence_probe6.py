"""Completeness probe on six-node graphs, split across worker processes.

Run from the repository root: python experiments/equivalence_probe6.py PART NPARTS
Writes results/equivalence_n6_partPART.jsonl, one line per graph, resuming if the file exists.
"""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from sigmasim import Oracle, fci, random_graph, sigma_mag
from sigmasim.equivalence import completeness, equivalence_class, invariant_marks, realized_members
from sigmasim.generate import design_cells

part, nparts = int(sys.argv[1]), int(sys.argv[2])
jobs = [(k, c, s, L) for k in range(12) for c, s in design_cells() for L in (0, 1)][part::nparts]
out_path = ROOT / "results" / f"equivalence_n6_part{part}.jsonl"
done = set()
if out_path.exists():
    for line in out_path.open():
        r = json.loads(line)
        done.add((r["k"], r["cycles"], r["selection"], r["L"]))
with out_path.open("a") as out:
    for k, c, s, L in jobs:
        if (k, c, s, L) in done:
            continue
        g = random_graph(np.random.default_rng([12, k, L]), 6, c, L, s, degree=2.0)
        o = Oracle(g)
        h = sigma_mag(g, o)
        t = time.time()
        mem = equivalence_class(h, o, max_edges=11, max_leaves=300000)
        rec = {"cycles": c, "selection": s, "L": L, "k": k, "edges": len(h.edges())}
        if mem is None:
            rec["skipped"] = True
        else:
            pag = fci(g.observed, o)
            real = realized_members(mem, list(range(len(g.observed))), o)
            rec.update(truth_in_class=any((m == h.amat).all() for m in mem), class_upper=len(mem), class_lower=len(real))
            rec.update({"upper_" + a: b for a, b in completeness(pag, invariant_marks(mem)).items()})
            if real:
                rec.update({"lower_" + a: b for a, b in completeness(pag, invariant_marks(real)).items()})
        rec["sec"] = round(time.time() - t, 2)
        out.write(json.dumps(rec) + "\n")
        out.flush()
print(part, "done", flush=True)
