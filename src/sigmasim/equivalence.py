"""Markov equivalence classes of small sigma-MAGs, by brute force.

Used to measure FCI's completeness, not only its soundness. A mark is
invariant when every sigma-MAG Markov equivalent to the true one has it; a
complete method orients every invariant mark and leaves the rest as circles.

Markov-equivalent maximal graphs share their adjacencies, so the search keeps
the true skeleton and tries each of the four edge types on every edge:
a -> b, a <- b, a <-> b and a -- b. A candidate joins the class when it meets
Definition 4's ancestral and sigma-complete conditions and gives exactly the
same m-separations as the oracle on every query (which also makes it maximal,
since every non-adjacent pair is then separated).

The search grows as 4 to the number of edges, so it is meant for graphs of
about five observed nodes; ``max_edges`` guards it.
"""
from __future__ import annotations

from itertools import combinations, product

import numpy as np

from .oracle import Oracle
from .pag import ARROW, CIRCLE, NONE, PAG, TAIL
from .sigma_mag import m_separated

EDGE_TYPES = ((TAIL, ARROW), (ARROW, TAIL), (ARROW, ARROW), (TAIL, TAIL))  # (mark at a, mark at b)


def _complete_neighborhood(adj: np.ndarray, i: int) -> bool:
    nb = np.flatnonzero(adj[i])
    return all(adj[a, b] for a, b in combinations(nb, 2))


def _definition4_ok(amat: np.ndarray) -> bool:
    p = amat.shape[0]
    adj = amat != NONE
    # sigma-complete (Definition 4): a *-> b -- c needs a and c adjacent, and
    # (Lemma 1) the a - c edge then has the same type as the a - b edge.
    # One more necessary condition, from Definition 5: an arrowhead at b means
    # b is not an ancestor of S, so every undirected edge at b must come from a
    # cycle, and b's undirected neighbours must be joined to each other by
    # undirected edges too (they share b's strongly connected component).
    for b in range(p):
        und = [c for c in range(p) if adj[b, c] and amat[b, c] == TAIL and amat[c, b] == TAIL]
        if not und:
            continue
        into_b = [a for a in range(p) if adj[a, b] and amat[a, b] == ARROW]
        if not into_b:
            continue
        for c, d in combinations(und, 2):
            if not (adj[c, d] and amat[c, d] == TAIL and amat[d, c] == TAIL):
                return False
        for a in into_b:
            for c in und:
                if c == a:
                    continue
                if not adj[a, c]:
                    return False
                if amat[c, a] != amat[b, a] or amat[a, c] != amat[a, b]:
                    return False
    # ancestral: no anterior path a --* ... --* b together with a <-* b
    for a in range(p):
        reach, todo = set(), [a]
        while todo:
            u = todo.pop()
            for v in range(p):
                if adj[u, v] and amat[v, u] == TAIL and v != a and v not in reach:
                    reach.add(v)
                    todo.append(v)
        for b in reach:
            if adj[a, b] and amat[b, a] == ARROW:
                return False
    return True


def _unshielded_colliders(amat: np.ndarray) -> set[tuple[int, int, int]]:
    p = amat.shape[0]
    out = set()
    for b in range(p):
        for a, c in combinations(range(p), 2):
            if b in (a, c) or amat[a, c] != NONE:
                continue
            if amat[a, b] == ARROW and amat[c, b] == ARROW:
                out.add((a, b, c))
    return out


def equivalence_class(h: PAG, oracle: Oracle, max_edges: int = 9, max_leaves: int | None = None) -> list[np.ndarray] | None:
    """Every sigma-MAG over h's skeleton that is Markov equivalent to it.

    Returns None if the skeleton has more than ``max_edges`` edges, or if the
    search reaches more than ``max_leaves`` complete candidates.
    """
    edges = [(h.index(a), h.index(b)) for a, b, _, _ in h.edges()]
    if len(edges) > max_edges:
        return None
    target_colliders = _unshielded_colliders(h.amat)
    nodes = h.nodes
    queries = []
    for x, y in combinations(nodes, 2):
        rest = [v for v in nodes if v not in (x, y)]
        for k in range(len(rest) + 1):
            for s in combinations(rest, k):
                queries.append((x, y, s, oracle(x, y, s)))
    # unshielded triples, checked as soon as both of their edges have a type
    p = h.p
    adj = h.amat != NONE
    pos = {e: k for k, e in enumerate(edges)}
    pos.update({(j, i): k for (i, j), k in list(pos.items())})
    checks: dict[int, list[tuple[int, int, int, bool]]] = {}
    for b in range(p):
        for a, c in combinations(range(p), 2):
            if b in (a, c) or adj[a, c] or not (adj[a, b] and adj[c, b]):
                continue
            last = max(pos[(a, b)], pos[(c, b)])
            checks.setdefault(last, []).append((a, b, c, (a, b, c) in target_colliders))
    members = []
    amat = np.zeros_like(h.amat)
    leaves = [0]

    class _TooMany(Exception):
        pass

    def assign(k: int) -> None:
        if k == len(edges):
            leaves[0] += 1
            if max_leaves is not None and leaves[0] > max_leaves:
                raise _TooMany
            if not _definition4_ok(amat):
                return
            cand = PAG(list(nodes), amat.copy())
            if all(m_separated(cand, x, y, s) == truth for x, y, s, truth in queries):
                members.append(amat.copy())
            return
        i, j = edges[k]
        for t in range(4):
            amat[j, i], amat[i, j] = EDGE_TYPES[t]
            if all((amat[a, b] == ARROW and amat[c, b] == ARROW) == want for a, b, c, want in checks.get(k, ())):
                assign(k + 1)
        amat[i, j] = amat[j, i] = NONE

    try:
        assign(0)
    except _TooMany:
        return None
    return members


def realize(nodes: list[int], amat: np.ndarray):
    """A graph that the sigma-MAG ``amat`` represents, built as in Lemma 3.

    Directed and bidirected edges carry over (a bidirected edge through a new
    latent parent). An undirected edge becomes a 2-cycle when both endpoints
    have complete neighborhoods, and otherwise a new selection child of both.
    """
    from .graph import Graph

    p = len(nodes)
    adj = amat != NONE
    directed, latent, selection, n = set(), [], [], p
    for i, j in combinations(range(p), 2):
        if not adj[i, j]:
            continue
        mi, mj = amat[j, i], amat[i, j]
        if mi == TAIL and mj == ARROW:
            directed.add((i, j))
        elif mi == ARROW and mj == TAIL:
            directed.add((j, i))
        elif mi == ARROW and mj == ARROW:
            directed |= {(n, i), (n, j)}
            latent.append(n)
            n += 1
        elif _complete_neighborhood(adj, i) and _complete_neighborhood(adj, j):
            directed |= {(i, j), (j, i)}
        else:
            directed |= {(i, n), (j, n)}
            selection.append(n)
            n += 1
    return Graph.from_edges(n, directed, latent=latent, selection=selection)


def invariant_marks(members: list[np.ndarray]) -> np.ndarray:
    """Marks shared by every member; circles where members differ."""
    out = members[0].copy()
    for m in members[1:]:
        differ = (m != out) & (out != NONE)
        out[differ] = CIRCLE
    return out


def realized_members(members: list[np.ndarray], nodes: list[int], oracle: Oracle) -> list[np.ndarray]:
    """Members that ``realize`` turns into a graph with the same sigma-MAG and the same answers.

    Every realized member is certainly in the true class, so marks invariant
    over them bound the true invariant marks from above, while the unfiltered
    members bound them from below. A method that orients no mark varying over
    all members, and misses no mark invariant over the realized ones, is sound
    and complete for the true class.
    """
    from .sigma_mag import sigma_mag

    obs = list(oracle.observed)
    keep = []
    for m in members:
        g2 = realize(nodes, m)
        o2 = Oracle(g2)
        if not (sigma_mag(g2, o2).amat == m).all():
            continue
        same = True
        for x, y in combinations(range(len(nodes)), 2):
            rest = [k for k in range(len(nodes)) if k not in (x, y)]
            for d in range(len(rest) + 1):
                for s in combinations(rest, d):
                    if o2(x, y, s) != oracle(obs[x], obs[y], [obs[k] for k in s]):
                        same = False
                        break
                if not same:
                    break
            if not same:
                break
        if same:
            keep.append(m)
    return keep


def completeness(pag: PAG, invariant: np.ndarray) -> dict:
    """How many invariant marks FCI oriented, and whether it oriented any non-invariant ones."""
    a = np.asarray(pag.amat)
    edge = invariant != NONE
    inv = edge & (invariant != CIRCLE)
    oriented = edge & (a != CIRCLE) & (a != NONE)
    return {
        "invariant_marks": int(inv.sum()),
        "fci_oriented_invariant": int((inv & oriented & (a == invariant)).sum()),
        "fci_missed_invariant": int((inv & (a == CIRCLE)).sum()),
        "fci_oriented_variant": int((edge & (invariant == CIRCLE) & oriented).sum()),
        "fci_contradicts_invariant": int((inv & oriented & (a != invariant)).sum()),
    }


def _member_search(h: PAG, oracle: Oracle, fixed: dict[tuple[int, int], int], max_leaves: int | None):
    """Yield members of h's class whose mark at j on edge i-j equals ``fixed[(i, j)]``.

    Positions, not node ids. Raises ``LookupError`` if ``max_leaves`` complete
    candidates are tried without the search finishing.
    """
    edges = [(h.index(a), h.index(b)) for a, b, _, _ in h.edges()]
    target_colliders = _unshielded_colliders(h.amat)
    nodes = h.nodes
    queries = []
    for x, y in combinations(nodes, 2):
        rest = [v for v in nodes if v not in (x, y)]
        for k in range(len(rest) + 1):
            for s in combinations(rest, k):
                queries.append((x, y, s, oracle(x, y, s)))
    p = h.p
    adj = h.amat != NONE
    pos = {e: k for k, e in enumerate(edges)}
    pos.update({(j, i): k for (i, j), k in list(pos.items())})
    checks: dict[int, list[tuple[int, int, int, bool]]] = {}
    for b in range(p):
        for a, c in combinations(range(p), 2):
            if b in (a, c) or adj[a, c] or not (adj[a, b] and adj[c, b]):
                continue
            last = max(pos[(a, b)], pos[(c, b)])
            checks.setdefault(last, []).append((a, b, c, (a, b, c) in target_colliders))
    amat = np.zeros_like(h.amat)
    leaves = [0]

    def assign(k: int):
        if k == len(edges):
            leaves[0] += 1
            if max_leaves is not None and leaves[0] > max_leaves:
                raise LookupError("search cap reached")
            if _definition4_ok(amat):
                cand = PAG(list(nodes), amat.copy())
                if all(m_separated(cand, x, y, s) == truth for x, y, s, truth in queries):
                    yield amat.copy()
            return
        i, j = edges[k]
        for t in range(4):
            mi, mj = EDGE_TYPES[t]
            if fixed.get((j, i), mi) != mi or fixed.get((i, j), mj) != mj:
                continue
            amat[j, i], amat[i, j] = mi, mj
            if all((amat[a, b] == ARROW and amat[c, b] == ARROW) == want for a, b, c, want in checks.get(k, ())):
                yield from assign(k + 1)
        amat[i, j] = amat[j, i] = NONE

    yield from assign(0)


def mark_witnesses(h: PAG, oracle: Oracle, pag: PAG, max_leaves: int | None = 200000) -> dict:
    """Check FCI's marks one at a time, without listing the whole class.

    For each circle, look for a realized member with the mark the truth does not
    have: found means the mark really varies; exhausted means FCI missed an
    invariant mark. For each tail or arrowhead, look for a realized member with
    the opposite mark: found means FCI oriented a mark the data cannot settle;
    exhausted means the mark is invariant. A search that hits ``max_leaves``
    is counted as unknown.
    """
    out = {"circles_variable": 0, "circles_missed_invariant": 0, "circles_unknown": 0,
           "oriented_invariant": 0, "oriented_variant": 0, "oriented_unknown": 0}
    nodes = list(range(h.p))
    obs = list(oracle.observed)

    def realized_ok(m):
        return len(realized_members([m], nodes, oracle)) == 1

    for a, b, _, _ in pag.edges():
        for x, y in ((a, b), (b, a)):  # mark at y on the edge x - y
            i, j = h.index(x), h.index(y)
            fci_mark = int(pag.amat[pag.index(x), pag.index(y)])
            true_mark = int(h.amat[i, j])
            other = ARROW if true_mark == TAIL else TAIL
            try:
                found = any(realized_ok(m) for m in _member_search(h, oracle, {(i, j): other}, max_leaves))
            except LookupError:
                found = None
            if fci_mark == CIRCLE:
                key = {True: "circles_variable", False: "circles_missed_invariant", None: "circles_unknown"}[found]
            else:
                key = {True: "oriented_variant", False: "oriented_invariant", None: "oriented_unknown"}[found]
            out[key] += 1
    return out
