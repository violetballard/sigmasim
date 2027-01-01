"""Why do loops leave more circles? The same graph before and after its loops close. (Section 4.1)

Run from the repository root:
    python experiments/loop_collider_pairs.py
Takes 40 graphs from each seven-variable design cell that has a loop and no
selection, removes the edge that closes each planted loop, and compares the two
versions on exact answers: unshielded triples and unshielded colliders in the
true sigma-MAG, and the share of FCI's marks left as circles. Writes
results/loop_collider_pairs.json.
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from sigmasim.fci import fci
from sigmasim.generate import random_graph
from sigmasim.graph import Graph
from sigmasim.oracle import Oracle
from sigmasim.pag import ARROW, CIRCLE, NONE
from sigmasim.sigma_mag import sigma_mag
from sigmasim.study import grid


def describe(g):
    """Unshielded triples and colliders in the sigma-MAG, then marks and circles in FCI's output."""
    oracle = Oracle(g)
    m = sigma_mag(g, oracle).amat
    triples = colliders = 0
    for b in range(len(m)):
        near = [v for v in range(len(m)) if v != b and m[v, b] != NONE]
        for i, x in enumerate(near):
            for y in near[i + 1:]:
                if m[x, y] == NONE:
                    triples += 1
                    colliders += m[x, b] == ARROW and m[y, b] == ARROW
    ends = [mark for _, _, p, q in fci(g.observed, oracle).edges() for mark in (p, q)]
    return triples, int(colliders), len(ends), sum(e == CIRCLE for e in ends)


open_, closed = [], []
for cell in grid(n_obs=(7,)):
    if cell.cycles == "none" or cell.selection != "none":
        continue
    for k in range(40):
        g = random_graph(cell.rng(k), cell.n_obs, cell.cycles, cell.n_latent, cell.selection, cell.degree)
        closing = {(loop[-1], loop[0]) for loop in g.meta["planted"]}
        before = Graph(list(g.roles), set(g.directed) - closing, set(g.bidirected), None, dict(g.meta))
        assert not before.cycles()
        open_.append(describe(before))
        closed.append(describe(g))
a, b = np.array(open_), np.array(closed)
share = lambda s: 100 * s[:, 3] / np.maximum(s[:, 2], 1)
change, rise = b[:, 1] - a[:, 1], share(b) - share(a)
total = lambda s: {"unshielded_triples": round(s[:, 0].mean(), 2), "colliders": round(s[:, 1].mean(), 2),
                   "circle_percent": round(100 * s[:, 3].sum() / s[:, 2].sum(), 1)}
out = {"pairs": len(a), "before": total(a), "after": total(b),
       "by_collider_change": {n: {"graphs": int(w.sum()), "mean_rise_in_circle_share": round(float(rise[w].mean()), 1)}
                              for n, w in (("fewer", change < 0), ("same", change == 0), ("more", change > 0))}}
(ROOT / "results" / "loop_collider_pairs.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
