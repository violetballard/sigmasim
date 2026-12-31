"""Does a true assertion about a loop ever do harm? (Section 4.5)

For each graph with a loop, one sigma-MAG edge inside a loop is asserted correctly, with a tail at
both ends, and FCI is run on exact answers with that assertion added. Two settings:
  contexts  the audit's graphs (two contexts, selection-aware background)
  plain     the same generator with no contexts and no other background
Each is run without the assertion (base) and with it (loop), and both again without rule R6 (*_no_r6).
Run from the repository root: python experiments/loop_assertion.py PART NPARTS
Writes results/loop_assertion_partPART.jsonl, one line per run.
"""
import importlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from sigmasim.assumptions import jci_world
from sigmasim.check import check
from sigmasim.generate import design_cells, random_graph
from sigmasim.jci import jci_background
from sigmasim.oracle import Oracle
from sigmasim.pag import CIRCLE, TAIL
from sigmasim.sigma_mag import sigma_mag

part, nparts = int(sys.argv[1]), int(sys.argv[2])
F = importlib.import_module("sigmasim.fci")  # the module; the package exports a function of the same name
r6 = F._r6
jobs = [(k, ci, c, s, w) for k in range(40) for ci, (c, s) in enumerate(design_cells()) if c != "none" for w in ("contexts", "plain")]
with open(ROOT / "results" / f"loop_assertion_part{part}.jsonl", "w") as out:
    for k, ci, c, s, world in jobs[part::nparts]:
        rng = np.random.default_rng([61, k, ci])
        if world == "contexts":
            g = jci_world(rng, np.random.default_rng([62, k, ci]), 7, c, s)
            system = set(g.meta["system"])
            drives = g.ancestors(set(g.selection)) if g.selection else set()
            bg, fx = jci_background(list(g.meta["contexts"]), list(g.meta["system"]), "12", not_selection_ancestors=system - drives)
        else:
            g = random_graph(rng, 7, c, 0, s, 2.0)
            system, bg, fx = set(g.observed), {}, []
        o = Oracle(g)
        label = g.scc()
        links = [(a, b) for a, b, ma, mb in sigma_mag(g, o).edges()
                 if ma == TAIL and mb == TAIL and a in system and b in system and label[a] == label[b]]
        if not links:
            continue
        a, b = links[int(np.random.default_rng([66, k, ci]).integers(len(links)))]
        told = {**bg, (a, b): TAIL, (b, a): TAIL}
        off = lambda st: False
        for run, background, rule in (("base", bg, r6), ("loop", told, r6), ("base_no_r6", bg, off), ("loop_no_r6", told, off)):
            F._r6 = rule
            p = F.fci(g.observed, o, background=background, fixed_adjacent=fx)
            rep = check(p, g, o)
            decided = sum(m != CIRCLE for e in p.edges() for m in e[2:])
            out.write(json.dumps({"graph": f"{k}|{c}|{s}", "world": world, "cycles": c, "selection": s, "run": run,
                                  "decided": decided, "wrong": len(rep.violations), "conflicts": p.meta["conflicts"]}) + "\n")
        F._r6 = r6
        out.flush()
