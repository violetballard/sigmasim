"""FCI-JCI variants on exact (sigma-oracle) answers: which background marks stay true under selection.

Run from the repository root: python experiments/jci_oracle.py
Writes results/jci_oracle_summary.json (one row per corner and variant).
"""
import sys, json, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from sigmasim import random_graph, Oracle, fci, check
from sigmasim.jci import add_contexts, jci_background
from sigmasim.generate import design_cells
from sigmasim.pag import TAIL, ARROW

agg = collections.defaultdict(collections.Counter)
for k in range(20):
    for c, s in design_cells():
        g = add_contexts(random_graph(np.random.default_rng([31, k]), 7, c, 0, s, 2.0), np.random.default_rng([32, k]))
        o = Oracle(g); ctx = set(g.meta["contexts"]); sysv = g.meta["system"]
        sel_anc = g.ancestors(set(g.selection)) if g.selection else set()
        corner = ("loops" if c != "none" else "no loops") + " + " + ("selection" if s != "none" else "no selection")
        variants = {"FCI": ({}, []), "JCI123": jci_background(sorted(ctx), sysv, "123"),
                    "JCI12": jci_background(sorted(ctx), sysv, "12"),
                    "aware": jci_background(sorted(ctx), sysv, "12", not_selection_ancestors=set(sysv) - sel_anc)}
        for name, (bg, fx) in variants.items():
            p = fci(g.observed, o, background=bg, fixed_adjacent=fx); r = check(p, g, o)
            a = agg[(corner, name)]; a["graphs"] += 1; a["conflicts"] += p.meta["conflicts"]
            for x, y, mx, my in p.edges():
                for v, m in ((x, mx), (y, my)):
                    if m in (TAIL, ARROW):
                        a[("ctx" if v in ctx else "sys") + "_oriented"] += 1
            for v in r.violations:
                if v.kind in ("false_tail", "false_arrow"):
                    a[("ctx" if v.b in ctx else "sys") + "_wrong"] += 1
                else:
                    a[v.kind] += 1
rows = [{"corner": corner, "variant": name, **a} for (corner, name), a in sorted(agg.items())]
json.dump(rows, open(ROOT / "results" / "jci_oracle_summary.json", "w"), indent=1)
