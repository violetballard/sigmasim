"""Export oracle answers for outside reference runs, and compare their output.

The package never calls R or Java. Instead it writes, for each graph, every
independence answer its oracle gives over the observed nodes (selection always
conditioned on), so pcalg or Tetrad can run FCI on exactly the same answers.
``compare`` then lines up their adjacency matrix with the package's PAG.

Keys are ``"x,y|z1,z2"`` over observed positions 0..p-1, with x < y and z
sorted, which is what ``experiments/run_pcalg.R`` looks up.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

from .graph import Graph
from .oracle import Oracle
from .pag import PAG


def answer_table(graph: Graph, oracle: Oracle | None = None) -> dict[str, int]:
    oracle = oracle or Oracle(graph)
    obs = graph.observed
    p = len(obs)
    out = {}
    for x, y in combinations(range(p), 2):
        rest = [k for k in range(p) if k not in (x, y)]
        for d in range(len(rest) + 1):
            for s in combinations(rest, d):
                key = f"{x},{y}|{','.join(map(str, s))}"
                out[key] = int(oracle(obs[x], obs[y], [obs[k] for k in s]))
    return out


def export_world(graph: Graph, tag: str) -> dict:
    return {"tag": tag, "p": len(graph.observed), "graph": graph.to_dict(), "t": answer_table(graph)}


def compare(pag: PAG, amat_other) -> dict:
    """Mark-by-mark agreement between the package's PAG and another tool's matrix."""
    a = np.asarray(pag.amat, dtype=int)
    b = np.asarray(amat_other, dtype=int)
    if a.shape != b.shape:
        raise ValueError("matrices differ in shape")
    off = ~np.eye(a.shape[0], dtype=bool)
    adj_a, adj_b = (a != 0) & off, (b != 0) & off
    both = adj_a & adj_b
    return {
        "same": bool((a == b).all()),
        "adjacency_diff": int((adj_a != adj_b).sum() // 2),
        "mark_diff": int(((a != b) & both).sum()),
        "marks": int(both.sum()),
    }
