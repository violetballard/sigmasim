"""Where do FCI's errors on data come from? (Section 4.2)

Run from the repository root:
    python experiments/data_error_sources.py [WORKERS]
Rebuilds the 1,200 graphs of the main data study (seven variables, no loop, one
3-cycle, or two cycles sharing a node; with and without selection; zero or one
latent; tanh and linear links) and runs FCI on each one five ways:

* exact answers by sigma-separation, and exact answers by d-separation;
* Fisher-z at 10,000 rows (the published runs) and at 100,000 rows;
* RCoT at 10,000 rows, on the first 20 tanh graphs of each cell.

It also asks Fisher-z every conditional-independence question about each graph
and sorts the answers by what the two separations say. Writes
results/data_error_sources.jsonl (one line per graph) and
results/data_error_sources_summary.json.
"""
import json, sys, zlib
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from sigmasim.check import check, true_adjacencies
from sigmasim.citests import RCoT
from sigmasim.fci import fci
from sigmasim.finite import DataCell
from sigmasim.generate import random_graph
from sigmasim.oracle import Oracle
from sigmasim.scm import FisherZ, random_scm, sample

SEED, ROWS, MORE_ROWS, RCOT_GRAPHS = 20261221, 10000, 100000, 20


def cells():
    for kind in ("tanh", "linear"):
        for cycles in ("none", "c3", "two_shared"):
            for latent in (0, 1):
                for selection in SELECTIONS:
                    yield DataCell(7, cycles, latent, selection, 2.0, kind, ROWS)


def published():
    """The main study's cells and its Fisher-z results at 10,000 rows, keyed by cell and graph number."""
    out = {}
    for f in sorted((ROOT / "results").glob("finite_part*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if r["study"] == "rq4" and r["n"] == ROWS:
                out[(r["cell"], r["k"])] = r
    return out


def run(job):
    cell, k = job
    g_seed = zlib.crc32(cell.graph_key().encode())
    g = random_graph(np.random.default_rng([SEED, g_seed, k, 0]), cell.n_obs, cell.cycles, cell.n_latent,
                     cell.selection, cell.degree)
    scm = random_scm(g, np.random.default_rng([SEED, g_seed, k, 1]), kind=cell.kind)
    draw = lambda n: sample(scm, n, np.random.default_rng([SEED, g_seed, k, 2, n]))
    sigma, d = Oracle(g), Oracle(g, "d")
    small, large = draw(ROWS), draw(MORE_ROWS)
    tests = {"sigma": sigma, "d": d, "fisherz": FisherZ(small, g.observed), "fisherz_more": FisherZ(large, g.observed)}
    if cell.kind == "tanh" and k < RCOT_GRAPHS:
        tests["rcot"] = RCoT(small, g.observed, alpha=cell.alpha, seed=k)
    adjacent = {"sigma": true_adjacencies(sigma), "d": true_adjacencies(d)}
    out = {"cell": cell.key, "k": k, "kind": cell.kind, "loops": cell.cycles != "none",
           "selection": cell.selection != "none", "runs": {}, "answers": {}}
    for name, test in tests.items():
        pag = fci(g.observed, test)
        rep = check(pag, g, sigma)
        found = {frozenset((a, b)) for a, b, _, _ in pag.edges()}
        out["runs"][name] = {"oriented": rep.tails + rep.arrows,
                             "wrong": rep.count("false_tail") + rep.count("false_arrow"),
                             "sigma_only": len(adjacent["sigma"] - adjacent["d"]),
                             "sigma_only_found": len((adjacent["sigma"] - adjacent["d"]) & found),
                             "missing_vs_d": len(adjacent["d"] - found), "extra_vs_d": len(found - adjacent["d"])}
    for x, y in combinations(g.observed, 2):
        rest = [v for v in g.observed if v not in (x, y)]
        for size in range(len(rest) + 1):
            for z in combinations(rest, size):
                group = {(True, True): "both_independent", (False, True): "sigma_only", (False, False): "both_dependent",
                         (True, False): "d_only"}[(sigma(x, y, z), d(x, y, z))]
                a = out["answers"].setdefault(group, {"asked": 0, "fisherz": 0, "fisherz_more": 0})
                a["asked"] += 1
                a["fisherz"] += not tests["fisherz"](x, y, z)
                a["fisherz_more"] += not tests["fisherz_more"](x, y, z)
    return out


PUBLISHED = published()
SELECTIONS = sorted({r["selection"] for r in PUBLISHED.values()})

if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    jobs = [(c, k) for c in cells() for k in range(50) if (c.key, k) in PUBLISHED]
    assert len(jobs) == len(PUBLISHED) == 1200, (len(jobs), len(PUBLISHED))
    with Pool(workers) as pool, open(ROOT / "results" / "data_error_sources.jsonl", "w") as f:
        rows = []
        for r in pool.imap(run, jobs, chunksize=4):
            old = PUBLISHED[(r["cell"], r["k"])]
            new = r["runs"]["fisherz"]
            assert (new["oriented"], new["wrong"]) == (old["tails"] + old["arrows"], old["false_tail"] + old["false_arrow"])
            rows.append(r)
            f.write(json.dumps(r) + "\n")
    summary = []
    for kind in ("tanh", "linear"):
        for loops in (False, True):
            for sel in (False, True):
                part = [r for r in rows if (r["kind"], r["loops"], r["selection"]) == (kind, loops, sel)]
                s = {"kind": kind, "loops": loops, "selection": sel, "graphs": len(part), "runs": {}, "answers": {}}
                paired = [r for r in part if "rcot" in r["runs"]]
                for name, group in [(n, part) for n in ("sigma", "d", "fisherz", "fisherz_more")] + (
                        [("rcot", paired), ("fisherz_same_graphs", paired)] if paired else []):
                    runs = [r["runs"]["fisherz" if name == "fisherz_same_graphs" else name] for r in group]
                    t = {key: sum(x[key] for x in runs) for key in runs[0]}
                    s["runs"][name] = {"graphs": len(runs), "wrong_per_1000": round(1000 * t["wrong"] / max(t["oriented"], 1)), **t}
                for group in ("both_independent", "sigma_only", "both_dependent", "d_only"):
                    a = [r["answers"][group] for r in part if group in r["answers"]]
                    if a:
                        n = sum(x["asked"] for x in a)
                        s["answers"][group] = {"asked": n, **{t: round(100 * sum(x[t] for x in a) / n, 1) for t in ("fisherz", "fisherz_more")}}
                summary.append(s)
    (ROOT / "results" / "data_error_sources_summary.json").write_text(json.dumps(summary, indent=1))
