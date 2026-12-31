"""The assumption audit (RQ6): what one background assertion does to FCI when the truth is known.

A researcher brings assertions to discovery from documents, design and the
record of how the data were collected. Each one becomes background marks for
``fci``. This module builds one correct or one wrong assertion of each kind
from a graph's sigma-MAG, adds it to an otherwise correct background, and scores
the result against the generating graph.

Kinds of assertion (each a pair of marks on one edge, or a context's marks):

* ``direction_right``: a -> b on an edge whose sigma-MAG mark is a -> b and that
  FCI left at least partly open.
* ``direction_reversed``: the same edge asserted b -> a.
* ``feedback_denied``: a -> b asserted on an undirected sigma-MAG edge whose ends
  share a cycle, so the truth is mutual ancestry (a loop read as one-way).
* ``selection_wrong``: one variable that drives selection is believed not to,
  so JCI1's arrowhead is asserted at it on every context edge.
* ``context_endogenous``: a context that a system variable feeds (as school
  composition responds to reputation) is treated as outside the system and
  given the usual context marks.

The correct background is the selection-aware JCI background
(``jci.jci_background`` with the true set of variables that do not drive
selection). For ``context_endogenous`` the correct background treats the fed
context as a system variable and asserts nothing about it.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .check import check
from .fci import fci
from .graph import Graph
from .jci import add_contexts, jci_background
from .oracle import Oracle
from .pag import ARROW, CIRCLE, NONE, TAIL, PAG
from .sigma_mag import sigma_mag

KINDS = ("direction_right", "direction_reversed", "feedback_denied", "selection_wrong", "context_endogenous")


def _pos(p: PAG) -> dict[int, int]:
    return {v: k for k, v in enumerate(p.nodes)}


def _mark(p: PAG, a: int, b: int) -> int:
    """Mark at b on the edge a - b (node ids)."""
    pos = _pos(p)
    return int(p.amat[pos[a], pos[b]])


def _skeleton_dist(h: PAG, sources: set[int]) -> dict[int, int]:
    pos = _pos(h)
    dist = {s: 0 for s in sources}
    todo = deque(sources)
    while todo:
        u = todo.popleft()
        for v in h.nodes:
            if v not in dist and h.amat[pos[u], pos[v]] != NONE:
                dist[v] = dist[u] + 1
                todo.append(v)
    return dist


def score(pag: PAG, g: Graph, oracle: Oracle, contexts: set[int], near: set[int], h: PAG,
          asserted: set[frozenset] = frozenset()) -> dict:
    """Wrong and oriented marks, split by system and context.

    Wrong marks on an asserted edge count as ``wrong_asserted``; the rest are
    ``wrong_spread``, with their distance in the sigma-MAG skeleton from ``near``.
    """
    rep = check(pag, g, oracle)
    out = {"sys_oriented": 0, "ctx_oriented": 0, "sys_wrong": 0, "ctx_wrong": 0, "adj_errors": 0,
           "conflicts": pag.meta["conflicts"], "wrong_asserted": 0, "wrong_spread": 0, "wrong_dist": []}
    for a, b, ma, mb in pag.edges():
        for v, m in ((a, ma), (b, mb)):
            if m in (TAIL, ARROW):
                out[("ctx" if v in contexts else "sys") + "_oriented"] += 1
    dist = _skeleton_dist(h, near) if near else {}
    for v in rep.violations:
        if v.kind in ("false_tail", "false_arrow"):
            out[("ctx" if v.b in contexts else "sys") + "_wrong"] += 1
            if frozenset((v.a, v.b)) in asserted:
                out["wrong_asserted"] += 1
            else:
                out["wrong_spread"] += 1
                out["wrong_dist"].append(min(dist.get(v.a, 99), dist.get(v.b, 99)))
        else:
            out["adj_errors"] += 1
    return out


def jci_world(rng_graph: np.random.Generator, rng_ctx: np.random.Generator, n_obs: int, cycles: str,
              selection: str, feed_context: bool = False) -> Graph:
    """A generated graph with two contexts. With ``feed_context``, a system variable
    (a loop member when there is a loop) becomes a parent of the first context."""
    from .generate import random_graph
    g = add_contexts(random_graph(rng_graph, n_obs, cycles, 0, selection, 2.0), rng_ctx)
    if feed_context:
        c = g.meta["contexts"][0]
        targets = {b for a, b in g.directed if a == c}
        in_loop = sorted({v for comp in g.cycles() for v in comp} & set(g.meta["system"]) - targets)
        pool = in_loop or sorted(set(g.meta["system"]) - targets)
        x = int(rng_ctx.choice(pool))
        out = Graph(list(g.roles), set(g.directed) | {(x, c)}, set(g.bidirected), None, dict(g.meta))
        out.meta["fed_by"] = x
        return out
    return g


def audit_graph(g: Graph, rng: np.random.Generator, test=None) -> list[dict]:
    """Every assertion kind that applies to g, each run once. Returns one row per run.

    With ``test`` (a CI test over node ids) FCI runs on data; scoring and the
    choice of assertions still use the true graph.
    """
    o = Oracle(g)
    t = test or o
    h = sigma_mag(g, o)
    contexts = list(g.meta["contexts"])
    system = list(g.meta["system"])
    sel_anc_all = g.ancestors(set(g.selection)) if g.selection else set()
    sel_anc = sel_anc_all & set(system)
    free = set(system) - sel_anc
    fed = g.meta.get("fed_by")
    rows = []

    if fed is not None:
        c = contexts[0]
        others = contexts[1:]
        bg_true, fx = jci_background(others, system + [c], "12",
                                     not_selection_ancestors=free | ({c} - sel_anc_all))
        base = fci(g.observed, t, background=bg_true, fixed_adjacent=fx)
        rows.append({"kind": "baseline", **score(base, g, o, set(contexts), set(), h)})
        bg_wrong, fx2 = jci_background(contexts, system, "12", not_selection_ancestors=free)
        p = fci(g.observed, t, background=bg_wrong, fixed_adjacent=fx2)
        asserted = {frozenset(k) for k in bg_wrong if c in k}
        rows.append({"kind": "context_endogenous", **score(p, g, o, set(contexts), {c}, h, asserted)})
        return rows

    bg_true, fx = jci_background(contexts, system, "12", not_selection_ancestors=free)
    base = fci(g.observed, t, background=bg_true, fixed_adjacent=fx)
    rows.append({"kind": "baseline", **score(base, g, o, set(contexts), set(), h)})

    def run(kind: str, extra: dict, near: set[int]) -> None:
        bg = dict(bg_true)
        bg.update(extra)
        p = fci(g.observed, t, background=bg, fixed_adjacent=fx)
        rows.append({"kind": kind, **score(p, g, o, set(contexts), near, h, {frozenset(k) for k in extra})})

    sysset = set(system)
    edges = [(a, b, ma, mb) for a, b, ma, mb in h.edges() if a in sysset and b in sysset]
    # directed sigma-MAG edges x -> y that the baseline left at least partly open
    directed = []
    for a, b, ma, mb in edges:
        for x, y, mx, my in ((a, b, ma, mb), (b, a, mb, ma)):
            if mx == TAIL and my == ARROW and CIRCLE in (_mark(base, y, x), _mark(base, x, y)):
                directed.append((x, y))
    if directed:
        x, y = directed[int(rng.integers(len(directed)))]
        run("direction_right", {(x, y): ARROW, (y, x): TAIL}, {x, y})
        run("direction_reversed", {(y, x): ARROW, (x, y): TAIL}, {x, y})
    label = g.scc()
    loop_edges = [(a, b) for a, b, ma, mb in edges if ma == TAIL and mb == TAIL and label[a] == label[b]]
    if loop_edges:
        a, b = loop_edges[int(rng.integers(len(loop_edges)))]
        if rng.random() < 0.5:
            a, b = b, a
        run("feedback_denied", {(a, b): ARROW, (b, a): TAIL}, {a, b})
    if sel_anc:
        z = int(rng.choice(sorted(sel_anc)))
        extra = {(c, z): ARROW for c in contexts}
        run("selection_wrong", extra, {z})
    return rows
