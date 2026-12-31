"""sigma-separation, d-separation and acyclification.

sigma-separation (Forre and Mooij, 2017) extends d-separation to graphs with
cycles. A walk between X and Y is sigma-blocked by Z when

* it has a collider that is not in Z, or
* it has a non-collider v in Z with a tail at v on the walk whose other end
  lies outside v's strongly connected component.

A non-collider in Z whose tails on the walk all point into its own component
does not block. In an acyclic graph every component is a single node, so
sigma-separation and d-separation agree there.

Both checks search over walks rather than paths, which is why a collider only
needs to be in Z (a walk can go down to Z and back up). The search visits each
(node, how-we-arrived) state once, so it runs in time linear in the edges.
"""
from __future__ import annotations

from collections import deque
from typing import Iterable

from .graph import Graph

HEAD = "head"
TAIL = "tail"


def _as_set(x: int | Iterable[int]) -> set[int]:
    return {x} if isinstance(x, int) else set(x)


def _reachable(g: Graph, xs: set[int], zs: set[int], sigma: bool) -> set[int]:
    """Nodes reachable from xs by a walk that Z does not block."""
    label = g.scc() if sigma else list(range(g.n))
    seen: set[tuple[int, str | None, bool]] = set()
    reached: set[int] = set()
    queue: deque[tuple[int, str | None, bool]] = deque()
    for x in xs:
        state = (x, None, True)
        seen.add(state)
        queue.append(state)
    while queue:
        v, mark_in, prev_same = queue.popleft()
        reached.add(v)
        steps = (
            [(w, TAIL, HEAD) for w in g.children(v)]
            + [(u, HEAD, TAIL) for u in g.parents(v)]
            + [(s, HEAD, HEAD) for s in g.spouses(v)]
        )
        for w, mark_out, mark_at_w in steps:
            if mark_in is not None:  # v is an inner node of the walk
                collider = mark_in == HEAD and mark_out == HEAD
                if collider:
                    if v not in zs:
                        continue
                elif v in zs:
                    if not sigma:
                        continue
                    if mark_in == TAIL and not prev_same:
                        continue
                    if mark_out == TAIL and label[w] != label[v]:
                        continue
            state = (w, mark_at_w, label[w] == label[v])
            if state not in seen:
                seen.add(state)
                queue.append(state)
    return reached


def _check(g: Graph, xs: set[int], ys: set[int], zs: set[int]) -> None:
    if xs & ys or xs & zs or ys & zs:
        raise ValueError("X, Y and Z must be disjoint")
    for v in xs | ys | zs:
        if not 0 <= v < g.n:
            raise ValueError(f"node {v} is out of range")


def sigma_separated(g: Graph, x, y, z=()) -> bool:
    """True when every walk between X and Y is sigma-blocked by Z."""
    xs, ys, zs = _as_set(x), _as_set(y), _as_set(z)
    _check(g, xs, ys, zs)
    return not (_reachable(g, xs, zs, sigma=True) & ys)


def d_separated(g: Graph, x, y, z=()) -> bool:
    """True when every walk between X and Y is d-blocked by Z."""
    xs, ys, zs = _as_set(x), _as_set(y), _as_set(z)
    _check(g, xs, ys, zs)
    return not (_reachable(g, xs, zs, sigma=False) & ys)


def acyclify(g: Graph) -> Graph:
    """The acyclification of g (Forre and Mooij, 2017).

    * i -> j when i is outside sc(j) and has a child in sc(j);
    * i <-> j when i and j share a component, or some node of sc(i) and some
      node of sc(j) share a bidirected edge in g.

    sigma-separation in g equals d-separation in its acyclification.
    """
    label = g.scc()
    comps: dict[int, set[int]] = {}
    for v, c in enumerate(label):
        comps.setdefault(c, set()).add(v)
    directed = set()
    for i in range(g.n):
        for j in range(g.n):
            if label[i] != label[j] and g.children(i) & comps[label[j]]:
                directed.add((i, j))
    linked = {frozenset((label[a], label[b])) for a, b in map(tuple, g.bidirected)}
    bidirected = set()
    for i in range(g.n):
        for j in range(i + 1, g.n):
            if label[i] == label[j] or frozenset((label[i], label[j])) in linked:
                bidirected.add(frozenset((i, j)))
    out = Graph(list(g.roles), directed, bidirected, g.names, dict(g.meta))
    if out.has_cycle():  # cannot happen; kept as a guard
        raise AssertionError("acyclification produced a cycle")
    return out
