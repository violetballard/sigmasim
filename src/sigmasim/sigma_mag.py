"""The sigma-MAG that represents a graph given its selection set.

Yao and Mooij (2025), Definition 5: a sigma-MAG H over the observed nodes
represents a graph G given S when

* two nodes are adjacent in H exactly when G has a sigma-inducing path between
  them given S;
* an arrowhead at a on an edge with b means a is not an ancestor of b or S in G;
* a tail at a means a is an ancestor of b or S in G.

Their Theorem 2 makes m-separation in H equal sigma-separation in G given
Z and S. Together with maximality, that means two observed nodes are adjacent
in H exactly when no set of other observed nodes sigma-separates them given S.
This module builds H that way, from the oracle, and the marks from ancestry.
``validate`` then checks the result against the theory: Definition 4's
conditions and Theorem 2 on every query.

H is stored as a ``PAG`` with no circles, so the same code reads and checks it.
Undirected edges (tails at both ends) arise from cycles or from selection.
"""
from __future__ import annotations

from collections import deque
from itertools import combinations

import numpy as np

from .check import true_adjacencies
from .graph import Graph
from .oracle import Oracle
from .pag import ARROW, NONE, PAG, TAIL


def sigma_mag(graph: Graph, oracle: Oracle | None = None) -> PAG:
    """Build the sigma-MAG of ``graph`` over its observed nodes, given its selection nodes."""
    oracle = oracle or Oracle(graph)
    nodes = graph.observed
    idx = {v: k for k, v in enumerate(nodes)}
    sel = set(graph.selection)
    amat = np.zeros((len(nodes), len(nodes)), dtype=np.int8)
    for e in true_adjacencies(oracle):
        a, b = sorted(e)
        for x, y in ((a, b), (b, a)):  # mark at y on the edge x - y
            amat[idx[x], idx[y]] = TAIL if y in graph.ancestors({x} | sel) else ARROW
    return PAG(list(nodes), amat, meta={"kind": "sigma_mag"})


# m-separation --------------------------------------------------------------------
def _directed(h: PAG, i: int, j: int) -> bool:
    return h.amat[i, j] == ARROW and h.amat[j, i] == TAIL


def ancestors_in(h: PAG, targets: set[int]) -> set[int]:
    """Positions with a directed path (a -> ... -> t) into the target positions."""
    seen = set(targets)
    todo = list(seen)
    while todo:
        t = todo.pop()
        for a in range(h.p):
            if a not in seen and _directed(h, a, t):
                seen.add(a)
                todo.append(a)
    return seen


def m_separated(h: PAG, x: int, y: int, z=()) -> bool:
    """m-separation in a sigma-MAG (Yao and Mooij, 2025, Definition 6), by node id.

    A walk is open when no non-collider is in Z, every collider is in Anc(Z),
    and it has no subwalk a *-> b -- c or a -- b <-* c. The last condition is
    what sets sigma-MAGs apart from MAGs: an arrowhead into an undirected edge
    blocks, as a collider would inside a cycle.
    """
    if np.any(h.amat == 1):
        raise ValueError("m-separation needs a graph without circle marks")
    xi, yi = h.index(x), h.index(y)
    zi = {h.index(v) for v in z}
    if xi == yi or xi in zi or yi in zi:
        raise ValueError("x, y and z must be disjoint")
    anc_z = ancestors_in(h, zi)
    start = (xi, None, False)
    seen = {start}
    queue = deque([start])  # (position, mark at it on the arriving edge, arrived on an undirected edge)
    while queue:
        v, mark_in, came_undirected = queue.popleft()
        if v == yi:
            return False
        for w in range(h.p):
            if h.amat[v, w] == NONE:
                continue
            mark_out = h.amat[w, v]  # mark at v on the edge v - w
            leaves_undirected = mark_out == TAIL and h.amat[v, w] == TAIL
            if mark_in is not None:
                collider = mark_in == ARROW and mark_out == ARROW
                if collider and v not in anc_z:
                    continue
                if not collider and v in zi:
                    continue
                if (mark_in == ARROW and leaves_undirected) or (came_undirected and mark_out == ARROW):
                    continue
            state = (w, int(h.amat[v, w]), bool(leaves_undirected))
            if state not in seen:
                seen.add(state)
                queue.append(state)
    return True


# validation ------------------------------------------------------------------------
def validate(h: PAG, oracle: Oracle, max_queries: int | None = None, rng=None) -> dict:
    """Check H against Definition 4 and against the oracle (Theorem 2).

    Returns counts of each kind of failure; all zeros means H passed.
    """
    p = h.p
    adj = lambda i, j: h.amat[i, j] != NONE  # noqa: E731
    out = {"ancestral": 0, "sigma_complete": 0, "same_type": 0, "arrow_clique": 0, "m_vs_sigma": 0, "queries": 0}

    # Definition 4: no anterior path a --* ... --* b together with an edge a <-* b.
    # An anterior step u --* v has a tail at u.
    for a in range(p):
        reach = set()
        todo = [a]
        while todo:
            u = todo.pop()
            for v in range(p):
                if adj(u, v) and h.amat[v, u] == TAIL and v not in reach and v != a:
                    reach.add(v)
                    todo.append(v)
        for b in reach:
            if adj(a, b) and h.amat[b, a] == ARROW:
                out["ancestral"] += 1

    # Definition 4: a *-> b -- c needs a and c adjacent.
    for b in range(p):
        for a in range(p):
            if not (adj(a, b) and h.amat[a, b] == ARROW):
                continue
            for c in range(p):
                if c != a and adj(b, c) and h.amat[b, c] == TAIL and h.amat[c, b] == TAIL:
                    if not adj(a, c):
                        out["sigma_complete"] += 1
                    elif h.amat[c, a] != h.amat[b, a] or h.amat[a, c] != h.amat[a, b]:
                        out["same_type"] += 1  # Lemma 1

    # An arrowhead at b: b's undirected neighbours are joined by undirected edges.
    for b in range(p):
        if not any(adj(a, b) and h.amat[a, b] == ARROW for a in range(p)):
            continue
        und = [c for c in range(p) if adj(b, c) and h.amat[b, c] == TAIL and h.amat[c, b] == TAIL]
        for c, d in combinations(und, 2):
            if not (adj(c, d) and h.amat[c, d] == TAIL and h.amat[d, c] == TAIL):
                out["arrow_clique"] += 1

    # Theorem 2: m-separation in H equals the oracle on every query.
    queries = []
    nodes = h.nodes
    for x, y in combinations(nodes, 2):
        rest = [v for v in nodes if v not in (x, y)]
        for k in range(len(rest) + 1):
            for s in combinations(rest, k):
                queries.append((x, y, s))
    if max_queries is not None and len(queries) > max_queries:
        rng = rng or np.random.default_rng(0)
        pick = rng.choice(len(queries), max_queries, replace=False)
        queries = [queries[i] for i in sorted(pick)]
    for x, y, s in queries:
        out["queries"] += 1
        if m_separated(h, x, y, s) != oracle(x, y, s):
            out["m_vs_sigma"] += 1
    return out


def missed_colliders(pag: PAG, h: PAG) -> int:
    """Unshielded colliders of H that the PAG leaves unoriented.

    Markov-equivalent sigma-MAGs share their unshielded colliders (Yao and Mooij,
    2025, Theorem 3), so a complete method must orient every one of them. Counted
    only where the PAG has the same two adjacencies.
    """
    missed = 0
    for b in range(h.p):
        for a, c in combinations(range(h.p), 2):
            if a == b or c == b:
                continue
            if h.amat[a, b] == ARROW and h.amat[c, b] == ARROW and h.amat[a, c] == NONE:
                pa, pb, pc = (pag.index(h.nodes[k]) for k in (a, b, c))
                if pag.amat[pa, pb] != NONE and pag.amat[pc, pb] != NONE:
                    if not (pag.amat[pa, pb] == ARROW and pag.amat[pc, pb] == ARROW):
                        missed += 1
    return missed
