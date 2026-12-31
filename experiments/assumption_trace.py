"""Where the reversed direction's extra marks come from (Section 4.5).

Repeats the direction runs of the assumption audit on exact answers (same seeds as
assumption_audit.py) and compares each mark with the correct-background run of the same graph.
Run from the repository root: python experiments/assumption_trace.py
Writes results/assume_trace.json. Takes about two minutes.
"""
import json, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from sigmasim import assumptions as A
from sigmasim.generate import design_cells
from sigmasim.pag import ARROW, CIRCLE, NONE, TAIL

runs, plain_fci = [], A.fci


def keep(nodes, test, **kw):
    p = plain_fci(nodes, test, **kw)
    runs.append((p, dict(kw["background"])))
    return p


A.fci = keep
state = lambda m, truth: "open" if m == CIRCLE else "right" if m == truth else "wrong"
out = {k: {"asserted": Counter(), "other": Counter()} for k in ("direction_right", "direction_reversed")}
graphs, open_marks, open_tails = 0, 0, 0
for k in range(40):
    for ci, (c, s) in enumerate(design_cells()):
        g = A.jci_world(np.random.default_rng([61, k, ci]), np.random.default_rng([62, k, ci]), 7, c, s)
        runs.clear()
        kinds = [r["kind"] for r in A.audit_graph(g, np.random.default_rng([65, k, ci]))]
        if "direction_right" not in kinds:
            continue
        graphs += 1
        got = dict(zip(kinds, runs))
        base, bg0 = got["baseline"]
        pos = {v: i for i, v in enumerate(base.nodes)}
        anc = {v: g.ancestors({v} | set(g.selection)) for v in base.nodes}
        pairs = [(a, b) for a in base.nodes for b in base.nodes if a != b and base.amat[pos[a], pos[b]] != NONE]
        truth = {(a, b): TAIL if b in anc[a] else ARROW for a, b in pairs}
        for q in pairs:
            if base.amat[pos[q[0]], pos[q[1]]] == CIRCLE:
                open_marks += 1
                open_tails += truth[q] == TAIL
        for kind, res in out.items():
            p, bg = got[kind]
            edge = {frozenset(q) for q in bg if bg0.get(q) != bg[q]}
            for q in pairs:
                i, j = pos[q[0]], pos[q[1]]
                before, after = state(base.amat[i, j], truth[q]), state(p.amat[i, j], truth[q])
                if before != after:
                    res["asserted" if frozenset(q) in edge else "other"][f"{before} to {after}"] += 1
summary = {"graphs": graphs, "open_marks": open_marks, "open_marks_that_are_tails": open_tails, **out}
(ROOT / "results" / "assume_trace.json").write_text(json.dumps(summary, indent=1))
