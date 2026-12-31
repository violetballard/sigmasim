"""Directed mixed graphs with node roles.

A graph holds directed edges (a -> b) and bidirected edges (a <-> b). Every node
has one role: observed, latent or selection. Selection nodes are always
conditioned on; latent nodes never appear in independence queries.

Cycles are allowed. Strongly connected components and ancestors are computed
on the directed edges only, as in Forre and Mooij (2017).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

OBSERVED = "observed"
LATENT = "latent"
SELECTION = "selection"
ROLES = (OBSERVED, LATENT, SELECTION)


@dataclass
class Graph:
    """A directed mixed graph over integer nodes 0..n-1."""

    roles: list[str]
    directed: set[tuple[int, int]] = field(default_factory=set)
    bidirected: set[frozenset[int]] = field(default_factory=set)
    names: list[str] | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        for r in self.roles:
            if r not in ROLES:
                raise ValueError(f"unknown role {r!r}")
        self.directed = set(self.directed)
        self.bidirected = {frozenset(e) for e in self.bidirected}
        for a, b in self.directed:
            self._check_nodes(a, b)
            if a == b:
                raise ValueError("self loops are not allowed")
        for e in self.bidirected:
            if len(e) != 2:
                raise ValueError("a bidirected edge needs two distinct nodes")
            self._check_nodes(*e)
        self._cache: dict = {}

    # construction -------------------------------------------------------
    @classmethod
    def from_edges(
        cls,
        n: int,
        directed: Iterable[tuple[int, int]] = (),
        bidirected: Iterable[tuple[int, int]] = (),
        latent: Iterable[int] = (),
        selection: Iterable[int] = (),
        names: list[str] | None = None,
    ) -> "Graph":
        roles = [OBSERVED] * n
        for v in latent:
            roles[v] = LATENT
        for v in selection:
            roles[v] = SELECTION
        return cls(roles, set(directed), {frozenset(e) for e in bidirected}, names)

    def copy(self) -> "Graph":
        return Graph(list(self.roles), set(self.directed), set(self.bidirected),
                     None if self.names is None else list(self.names), dict(self.meta))

    def _check_nodes(self, *vs: int) -> None:
        for v in vs:
            if not 0 <= v < self.n:
                raise ValueError(f"node {v} is out of range")

    # basic queries --------------------------------------------------------
    @property
    def n(self) -> int:
        return len(self.roles)

    def nodes(self, role: str | None = None) -> list[int]:
        return [v for v in range(self.n) if role is None or self.roles[v] == role]

    @property
    def observed(self) -> list[int]:
        return self.nodes(OBSERVED)

    @property
    def latent(self) -> list[int]:
        return self.nodes(LATENT)

    @property
    def selection(self) -> list[int]:
        return self.nodes(SELECTION)

    def name(self, v: int) -> str:
        return self.names[v] if self.names else str(v)

    def children(self, v: int) -> set[int]:
        return self._adjacency()[0][v]

    def parents(self, v: int) -> set[int]:
        return self._adjacency()[1][v]

    def spouses(self, v: int) -> set[int]:
        return self._adjacency()[2][v]

    def _adjacency(self):
        if "adj" not in self._cache:
            ch = [set() for _ in range(self.n)]
            pa = [set() for _ in range(self.n)]
            sp = [set() for _ in range(self.n)]
            for a, b in self.directed:
                ch[a].add(b)
                pa[b].add(a)
            for e in self.bidirected:
                a, b = tuple(e)
                sp[a].add(b)
                sp[b].add(a)
            self._cache["adj"] = (ch, pa, sp)
        return self._cache["adj"]

    # strongly connected components ---------------------------------------
    def scc(self) -> list[int]:
        """Component label for each node (Tarjan, iterative)."""
        if "scc" in self._cache:
            return self._cache["scc"]
        ch = self._adjacency()[0]
        index = [-1] * self.n
        low = [0] * self.n
        on_stack = [False] * self.n
        stack: list[int] = []
        label = [-1] * self.n
        counter = 0
        comp = 0
        for root in range(self.n):
            if index[root] != -1:
                continue
            work = [(root, iter(sorted(ch[root])))]
            index[root] = low[root] = counter
            counter += 1
            stack.append(root)
            on_stack[root] = True
            while work:
                v, it = work[-1]
                advanced = False
                for w in it:
                    if index[w] == -1:
                        index[w] = low[w] = counter
                        counter += 1
                        stack.append(w)
                        on_stack[w] = True
                        work.append((w, iter(sorted(ch[w]))))
                        advanced = True
                        break
                    if on_stack[w]:
                        low[v] = min(low[v], index[w])
                if advanced:
                    continue
                work.pop()
                if work:
                    u = work[-1][0]
                    low[u] = min(low[u], low[v])
                if low[v] == index[v]:
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        label[w] = comp
                        if w == v:
                            break
                    comp += 1
        self._cache["scc"] = label
        return label

    def components(self) -> list[frozenset[int]]:
        label = self.scc()
        groups: dict[int, set[int]] = {}
        for v, c in enumerate(label):
            groups.setdefault(c, set()).add(v)
        return [frozenset(g) for g in groups.values()]

    def sc(self, v: int) -> frozenset[int]:
        """The strongly connected component holding v."""
        label = self.scc()
        return frozenset(u for u in range(self.n) if label[u] == label[v])

    def cycles(self) -> list[frozenset[int]]:
        """Components with more than one node."""
        return [c for c in self.components() if len(c) > 1]

    def has_cycle(self) -> bool:
        return bool(self.cycles())

    # ancestry -------------------------------------------------------------
    def ancestors(self, nodes: Iterable[int]) -> set[int]:
        """Nodes with a directed path into the set, the set included."""
        pa = self._adjacency()[1]
        seen = set(nodes)
        todo = list(seen)
        while todo:
            v = todo.pop()
            for u in pa[v]:
                if u not in seen:
                    seen.add(u)
                    todo.append(u)
        return seen

    def descendants(self, nodes: Iterable[int]) -> set[int]:
        ch = self._adjacency()[0]
        seen = set(nodes)
        todo = list(seen)
        while todo:
            v = todo.pop()
            for w in ch[v]:
                if w not in seen:
                    seen.add(w)
                    todo.append(w)
        return seen

    def is_ancestor(self, a: int, targets: Iterable[int]) -> bool:
        return a in self.ancestors(targets)

    # serialization ----------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "roles": list(self.roles),
            "directed": sorted([list(e) for e in self.directed]),
            "bidirected": sorted([sorted(e) for e in self.bidirected]),
            "names": self.names,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Graph":
        return cls(list(d["roles"]), {tuple(e) for e in d["directed"]},
                   {frozenset(e) for e in d["bidirected"]}, d.get("names"), dict(d.get("meta", {})))
