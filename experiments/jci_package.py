"""FCI-JCI in the package on data, with and without selection-aware background.

Run from the repository root: python experiments/jci_package.py PART NPARTS
Uses the same graphs and seeds as the pcalg JCI run (results/jci_graphs.json is
not needed; graphs are rebuilt from seeds). Writes results/jci_pkg_partPART.jsonl.
"""
import sys, json, collections, zlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from sigmasim import random_graph, Oracle, fci, check
from sigmasim.jci import add_contexts, jci_background, jci_sample
from sigmasim.scm import random_scm, FisherZ
from sigmasim.pag import TAIL, ARROW

part, nparts = int(sys.argv[1]), int(sys.argv[2])
jobs = [(c, s, kind, n, k) for c, s in (("none", "none"), ("none", "random2"), ("c3", "none"), ("c3", "downstream"))
        for kind in ("tanh",) for n in (2000, 10000) for k in range(40)]
with open(ROOT / "results" / f"jci_pkg_part{part}.jsonl", "w") as out:
    for c, s, kind, n, k in jobs[part::nparts]:
        g = add_contexts(random_graph(np.random.default_rng([41, k, zlib.crc32(f"{c}|{s}".encode())]), 7, c, 0, s, 2.0),
                         np.random.default_rng([42, k]))
        scm = random_scm(g, np.random.default_rng([43, k]), kind=kind)
        x = jci_sample(scm, n, np.random.default_rng([44, k, n]))
        ctx = sorted(g.meta["contexts"]); sysv = g.meta["system"]
        sel_anc = g.ancestors(set(g.selection)) if g.selection else set()
        o = Oracle(g)
        variants = {"FCI": ({}, []), "JCI123": jci_background(ctx, sysv, "123"),
                    "aware": jci_background(ctx, sysv, "12", not_selection_ancestors=set(sysv) - sel_anc)}
        for name, (bg, fx) in variants.items():
            p = fci(g.observed, FisherZ(x, g.observed, alpha=0.01), background=bg, fixed_adjacent=fx)
            r = check(p, g, o)
            a = collections.Counter()
            for e in p.edges():
                for v, m in ((e[0], e[2]), (e[1], e[3])):
                    if m in (TAIL, ARROW):
                        a[("ctx" if v in ctx else "sys") + "_oriented"] += 1
            for v in r.violations:
                if v.kind in ("false_tail", "false_arrow"):
                    a[("ctx" if v.b in ctx else "sys") + "_wrong"] += 1
                else:
                    a[v.kind] += 1
            out.write(json.dumps({"cycles": c, "selection": s, "kind": kind, "n": n, "k": k, "variant": name,
                                  "conflicts": p.meta["conflicts"], **a}) + "\n"); out.flush()
