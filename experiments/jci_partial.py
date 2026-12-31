"""Selection-aware FCI-JCI when the analyst's knowledge of the selection mechanism is partial or wrong.

Exact answers, graphs with loops and selection. For each graph the analyst asserts
JCI1's arrowhead for a set of system variables believed not to drive selection:
  true      - exactly the variables that are not selection ancestors
  half      - a random half of those (partial knowledge, still correct)
  one_wrong - the true set plus one selection ancestor (one mistaken belief)
  none      - no JCI1 arrowheads, JCI2 tails only
Run from the repository root: python experiments/jci_partial.py
Writes results/jci_partial_summary.json.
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
        if c == "none" or s == "none":
            continue
        g = add_contexts(random_graph(np.random.default_rng([31, k]), 7, c, 0, s, 2.0), np.random.default_rng([32, k]))
        o = Oracle(g); ctx = sorted(g.meta["contexts"]); sysv = g.meta["system"]
        anc = g.ancestors(set(g.selection)) & set(sysv)
        free = sorted(set(sysv) - anc)
        rng = np.random.default_rng([33, k, len(free)])
        beliefs = {"true": set(free), "none": set(),
                   "half": set(rng.choice(free, len(free) // 2, replace=False).tolist()) if free else set()}
        if anc:
            beliefs["one_wrong"] = set(free) | {int(rng.choice(sorted(anc)))}
        for name, belief in beliefs.items():
            bg, fx = jci_background(ctx, sysv, "12", not_selection_ancestors=belief)
            p = fci(g.observed, o, background=bg, fixed_adjacent=fx); r = check(p, g, o)
            a = agg[name]; a["graphs"] += 1; a["conflicts"] += p.meta["conflicts"]
            a["graphs_with_error"] += int(any(v.kind in ("false_tail", "false_arrow") for v in r.violations))
            for x, y, mx, my in p.edges():
                for v, m in ((x, mx), (y, my)):
                    if m in (TAIL, ARROW) and v not in ctx:
                        a["sys_oriented"] += 1
            for v in r.violations:
                if v.kind in ("false_tail", "false_arrow") and v.b not in ctx:
                    a["sys_wrong"] += 1
rows = [{"belief": k, **v} for k, v in agg.items()]
json.dump(rows, open(ROOT / "results" / "jci_partial_summary.json", "w"), indent=1)
for r in rows:
    print(r)
