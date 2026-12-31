"""FCI with Zhang's (2008) orientation rules.

The search takes any independence test with the signature
``test(x, y, z) -> bool`` (True means independent), over node ids. With an
``Oracle`` it runs on exact answers; with a statistical test it runs on data.

Steps

1. Skeleton by the order-independent ("stable") PC search.
2. Unshielded colliders from separating sets (R0).
3. Possible-D-SEP search, then every edge reset to o-o and R0 again.
4. Rules R1 to R4; R5 to R7 for selection bias (``selection_rules``);
   R8 to R10 for arrowhead and tail completeness (``complete_rules``),
   repeated until nothing changes.

Rules only ever turn a circle into an arrowhead or a tail. When a rule asks to
change a mark that is not a circle, the mark stays and the clash is counted in
``pag.meta["conflicts"]``. With an exact oracle on a graph the rules are sound
for, that count should stay zero.
"""
from __future__ import annotations

from itertools import combinations
from typing import Callable, Iterable

import numpy as np

from .pag import ARROW, CIRCLE, NONE, PAG, TAIL

Test = Callable[[int, int, Iterable[int]], bool]


class _State:
    def __init__(self, nodes: list[int], test: Test) -> None:
        self.nodes = nodes
        self.p = len(nodes)
        self.test = test
        self.amat = np.full((self.p, self.p), CIRCLE, dtype=np.int8)
        np.fill_diagonal(self.amat, NONE)
        self.sepset: dict[frozenset[int], frozenset[int]] = {}
        self.conflicts = 0
        self.fired: dict[str, int] = {}

    # basic helpers ------------------------------------------------------
    def adj(self, i: int, j: int) -> bool:
        return self.amat[i, j] != NONE

    def neighbors(self, i: int) -> list[int]:
        return [j for j in range(self.p) if self.amat[i, j] != NONE]

    def indep(self, i: int, j: int, s: Iterable[int]) -> bool:
        return self.test(self.nodes[i], self.nodes[j], [self.nodes[k] for k in s])

    def remove(self, i: int, j: int, s: Iterable[int]) -> None:
        self.amat[i, j] = self.amat[j, i] = NONE
        self.sepset[frozenset((i, j))] = frozenset(s)

    def set_mark(self, i: int, j: int, mark: int, rule: str) -> bool:
        """Set the mark at j on edge i-j. Returns True if it changed."""
        cur = self.amat[i, j]
        if cur == mark:
            return False
        if cur != CIRCLE:
            self.conflicts += 1
            return False
        self.amat[i, j] = mark
        self.fired[rule] = self.fired.get(rule, 0) + 1
        return True

    def directed(self, i: int, j: int) -> bool:
        """i -> j."""
        return self.amat[i, j] == ARROW and self.amat[j, i] == TAIL


# 1. skeleton -----------------------------------------------------------------
def _skeleton(st: _State, depth: int | None) -> None:
    d = 0
    while True:
        adj_now = [set(st.neighbors(i)) for i in range(st.p)]
        if all(len(a) - 1 < d for a in adj_now):
            break
        if depth is not None and d > depth:
            break
        for i in range(st.p):
            for j in sorted(adj_now[i]):
                if not st.adj(i, j):
                    continue
                cands = sorted(adj_now[i] - {j})
                if len(cands) < d:
                    continue
                for s in combinations(cands, d):
                    if st.indep(i, j, s):
                        st.remove(i, j, s)
                        break
        d += 1


# 2. colliders ----------------------------------------------------------------
def _orient_colliders(st: _State) -> None:
    for k in range(st.p):
        nb = st.neighbors(k)
        for i, j in combinations(nb, 2):
            if st.adj(i, j):
                continue
            sep = st.sepset.get(frozenset((i, j)))
            if sep is not None and k not in sep:
                st.set_mark(i, k, ARROW, "R0")
                st.set_mark(j, k, ARROW, "R0")


# 3. Possible-D-SEP -------------------------------------------------------------
def _collider(st: _State, a: int, b: int, c: int) -> bool:
    return st.amat[a, b] == ARROW and st.amat[c, b] == ARROW


def possible_d_sep(st: _State, x: int) -> set[int]:
    """Nodes reachable from x by a path whose inner triples are colliders or triangles."""
    out: set[int] = set()
    seen: set[tuple[int, int]] = set()
    stack = [(x, b) for b in st.neighbors(x)]
    for e in stack:
        seen.add(e)
        out.add(e[1])
    while stack:
        a, b = stack.pop()
        for c in st.neighbors(b):
            if c == a or c == x or (b, c) in seen:
                continue
            if _collider(st, a, b, c) or st.adj(a, c):
                seen.add((b, c))
                out.add(c)
                stack.append((b, c))
    out.discard(x)
    return out


def _pdsep_stage(st: _State, max_size: int | None) -> None:
    pds = [possible_d_sep(st, i) for i in range(st.p)]
    for i in range(st.p):
        for j in range(i + 1, st.p):
            if not st.adj(i, j):
                continue
            done = False
            for a, b in ((i, j), (j, i)):
                cands = sorted(pds[a] - {a, b})
                top = len(cands) if max_size is None else min(max_size, len(cands))
                for d in range(top + 1):
                    for s in combinations(cands, d):
                        if st.indep(a, b, s):
                            st.remove(a, b, s)
                            done = True
                            break
                    if done:
                        break
                if done:
                    break


# 4. rules ------------------------------------------------------------------------
def _r1(st: _State) -> bool:
    ch = False
    for b in range(st.p):
        for a in range(st.p):
            if st.amat[a, b] != ARROW:
                continue
            for c in st.neighbors(b):
                if c == a or st.adj(a, c) or st.amat[c, b] != CIRCLE:
                    continue
                ch |= st.set_mark(c, b, TAIL, "R1")
                ch |= st.set_mark(b, c, ARROW, "R1")
    return ch


def _r2(st: _State) -> bool:
    ch = False
    for a in range(st.p):
        for c in st.neighbors(a):
            if st.amat[a, c] != CIRCLE:
                continue
            for b in st.neighbors(a):
                if b == c or not st.adj(b, c):
                    continue
                if (st.directed(a, b) and st.amat[b, c] == ARROW) or (
                    st.amat[a, b] == ARROW and st.directed(b, c)
                ):
                    ch |= st.set_mark(a, c, ARROW, "R2")
                    break
    return ch


def _r3(st: _State) -> bool:
    ch = False
    for b in range(st.p):
        nb = st.neighbors(b)
        for a, c in combinations(nb, 2):
            if st.adj(a, c) or st.amat[a, b] != ARROW or st.amat[c, b] != ARROW:
                continue
            for t in nb:
                if t in (a, c) or st.amat[t, b] != CIRCLE:
                    continue
                if st.amat[a, t] == CIRCLE and st.amat[c, t] == CIRCLE:
                    ch |= st.set_mark(t, b, ARROW, "R3")
    return ch


def _discriminating_theta(st: _State, a: int, b: int, c: int) -> int | None:
    """End node of a discriminating path <theta, ..., a, b, c> for b, if one exists."""
    # a must be a collider on the path (arrowhead at a from b) and a parent of c.
    if st.amat[b, a] != ARROW or not st.directed(a, c):
        return None
    stack = [(a, (b, a))]
    while stack:
        cur, path = stack.pop()
        for d in st.neighbors(cur):
            if d in path or d == c or st.amat[d, cur] != ARROW:
                continue
            if not st.adj(d, c):
                return d
            if st.directed(d, c) and st.amat[cur, d] == ARROW:
                stack.append((d, path + (d,)))
    return None


def _r4(st: _State) -> bool:
    ch = False
    for b in range(st.p):
        for c in st.neighbors(b):
            if st.amat[c, b] != CIRCLE:
                continue
            for a in st.neighbors(b):
                if a == c or not st.adj(a, c):
                    continue
                theta = _discriminating_theta(st, a, b, c)
                if theta is None:
                    continue
                sep = st.sepset.get(frozenset((theta, c)), frozenset())
                if b in sep:
                    ch |= st.set_mark(c, b, TAIL, "R4")
                    ch |= st.set_mark(b, c, ARROW, "R4")
                else:
                    ch |= st.set_mark(a, b, ARROW, "R4")
                    ch |= st.set_mark(c, b, ARROW, "R4")
                    ch |= st.set_mark(b, c, ARROW, "R4")
                break
    return ch


def _circle_edge(st: _State, i: int, j: int) -> bool:
    return st.amat[i, j] == CIRCLE and st.amat[j, i] == CIRCLE


def _uncovered_paths(st: _State, start: int, ok_step: Callable[[int, int], bool], limit: int = 100000):
    """Yield uncovered paths from start (as tuples) whose every edge passes ok_step."""
    stack = [(start,)]
    count = 0
    while stack:
        path = stack.pop()
        last = path[-1]
        for nxt in st.neighbors(last):
            if nxt in path or not ok_step(last, nxt):
                continue
            if len(path) >= 2 and st.adj(path[-2], nxt):
                continue  # covered triple
            new = path + (nxt,)
            count += 1
            if count > limit:
                raise RuntimeError("path enumeration limit reached")
            yield new
            stack.append(new)


def _r5(st: _State) -> bool:
    ch = False
    for a in range(st.p):
        for b in st.neighbors(a):
            if b < a or not _circle_edge(st, a, b):
                continue
            found = None
            for path in _uncovered_paths(st, a, lambda u, v: _circle_edge(st, u, v)):
                if len(path) < 4 or path[-1] != b:
                    continue
                g, t = path[1], path[-2]
                if not st.adj(a, t) and not st.adj(b, g):
                    found = path
                    break
            if found:
                ch |= st.set_mark(a, b, TAIL, "R5")
                ch |= st.set_mark(b, a, TAIL, "R5")
                for u, v in zip(found, found[1:]):
                    ch |= st.set_mark(u, v, TAIL, "R5")
                    ch |= st.set_mark(v, u, TAIL, "R5")
    return ch


def _r6(st: _State) -> bool:
    ch = False
    for b in range(st.p):
        for a in st.neighbors(b):
            if not (st.amat[a, b] == TAIL and st.amat[b, a] == TAIL):
                continue
            for c in st.neighbors(b):
                if c != a and st.amat[c, b] == CIRCLE:
                    ch |= st.set_mark(c, b, TAIL, "R6")
    return ch


def _r7(st: _State) -> bool:
    ch = False
    for b in range(st.p):
        for a in st.neighbors(b):
            if not (st.amat[b, a] == TAIL and st.amat[a, b] == CIRCLE):
                continue
            for c in st.neighbors(b):
                if c != a and not st.adj(a, c) and st.amat[c, b] == CIRCLE:
                    ch |= st.set_mark(c, b, TAIL, "R7")
    return ch


def _r8(st: _State) -> bool:
    ch = False
    for a in range(st.p):
        for c in st.neighbors(a):
            if not (st.amat[a, c] == ARROW and st.amat[c, a] == CIRCLE):
                continue
            for b in st.neighbors(a):
                if b == c or not st.directed(b, c):
                    continue
                if st.directed(a, b) or (st.amat[b, a] == TAIL and st.amat[a, b] == CIRCLE):
                    ch |= st.set_mark(c, a, TAIL, "R8")
                    break
    return ch


def _pd_step(st: _State, u: int, v: int) -> bool:
    """Edge u *-* v can sit on a potentially directed path from u to v."""
    return st.amat[v, u] != ARROW and st.amat[u, v] != TAIL


def _r9(st: _State) -> bool:
    ch = False
    for a in range(st.p):
        for c in st.neighbors(a):
            if not (st.amat[a, c] == ARROW and st.amat[c, a] == CIRCLE):
                continue
            for path in _uncovered_paths(st, a, lambda u, v: _pd_step(st, u, v)):
                if len(path) < 4 or path[-1] != c:
                    continue
                if not st.adj(path[1], c):
                    ch |= st.set_mark(c, a, TAIL, "R9")
                    break
    return ch


def _r10(st: _State) -> bool:
    ch = False
    for a in range(st.p):
        for c in st.neighbors(a):
            if not (st.amat[a, c] == ARROW and st.amat[c, a] == CIRCLE):
                continue
            parents = [b for b in st.neighbors(c) if b != a and st.directed(b, c)]
            if len(parents) < 2:
                continue
            # second node of every uncovered p.d. path from a, by end node
            seconds: dict[int, set[int]] = {}
            for path in _uncovered_paths(st, a, lambda u, v: _pd_step(st, u, v)):
                if c in path:
                    continue
                seconds.setdefault(path[-1], set()).add(path[1])
            done = False
            for b, t in combinations(parents, 2):
                for mu in seconds.get(b, ()):
                    for om in seconds.get(t, ()):
                        if mu != om and not st.adj(mu, om):
                            ch |= st.set_mark(c, a, TAIL, "R10")
                            done = True
                            break
                    if done:
                        break
                if done:
                    break
    return ch


def _apply_rules(st: _State, selection_rules: bool, complete_rules: bool) -> None:
    while True:
        changed = False
        while _r1(st) | _r2(st) | _r3(st) | _r4(st):
            changed = True
        if selection_rules:
            while _r5(st) | _r6(st) | _r7(st):
                changed = True
        if complete_rules:
            while _r8(st) | _r9(st) | _r10(st):
                changed = True
        if not changed:
            break


# entry point ---------------------------------------------------------------------
def fci(
    nodes: Iterable[int],
    test: Test,
    *,
    selection_rules: bool = True,
    complete_rules: bool = True,
    depth: int | None = None,
    max_pdsep: int | None = None,
    names: list[str] | None = None,
    background: dict[tuple[int, int], int] | None = None,
    fixed_adjacent: Iterable[tuple[int, int]] = (),
) -> PAG:
    """Run FCI over ``nodes`` with ``test``; return the PAG.

    ``background`` maps a node pair (a, b) to the mark at b on the edge a - b,
    set after the colliders and before the other rules wherever the edge is
    present (this is how FCI-JCI uses JCI's assumptions). ``fixed_adjacent``
    pairs are never tested for removal (JCI3 keeps contexts adjacent). Both use
    node ids, not positions.
    """
    nodes = list(nodes)
    st = _State(nodes, test)
    pos = {v: k for k, v in enumerate(nodes)}
    keep = {frozenset((pos[a], pos[b])) for a, b in fixed_adjacent}
    if keep:
        inner = st.indep
        st.indep = lambda i, j, s: False if frozenset((i, j)) in keep else inner(i, j, s)
    _skeleton(st, depth)
    _orient_colliders(st)
    _pdsep_stage(st, max_pdsep)
    for i in range(st.p):  # reset marks after Possible-D-SEP
        for j in range(st.p):
            if st.amat[i, j] != NONE:
                st.amat[i, j] = CIRCLE
    _orient_colliders(st)
    for (a, b), mark in (background or {}).items():
        i, j = pos[a], pos[b]
        if st.adj(i, j):
            st.set_mark(i, j, mark, "background")
    _apply_rules(st, selection_rules, complete_rules)
    sepset = {frozenset(nodes[k] for k in key): frozenset(nodes[k] for k in val) for key, val in st.sepset.items()}
    meta = {
        "conflicts": st.conflicts,
        "rules_fired": dict(st.fired),
        "selection_rules": selection_rules,
        "complete_rules": complete_rules,
        "background": len(background or {}),
    }
    return PAG(nodes, st.amat.copy(), sepset, names, meta)
