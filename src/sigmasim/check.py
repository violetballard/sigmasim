"""Soundness checks of a PAG against the graph that generated the data.

A PAG mark makes an ancestral claim about the generating graph G, read relative
to the selection set S (Zhang, 2008; Yao and Mooij, 2025):

* tail at b on an edge with a: b is an ancestor of a or of S;
* arrowhead at b: b is an ancestor of neither a nor S;
* circle: no claim.

These are facts about G alone, so a mark can be checked without any theory of
what FCI should return. Adjacency is checked too: with exact answers, a and b
should be adjacent exactly when no set of other observed nodes separates them
given S.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

from .graph import Graph
from .oracle import Oracle
from .pag import ARROW, CIRCLE, PAG, TAIL


def true_adjacencies(oracle: Oracle) -> set[frozenset[int]]:
    """Pairs of observed nodes that no subset of the other observed nodes separates."""
    obs = oracle.observed
    out = set()
    for a, b in combinations(obs, 2):
        rest = [v for v in obs if v not in (a, b)]
        if not any(oracle(a, b, s) for k in range(len(rest) + 1) for s in combinations(rest, k)):
            out.add(frozenset((a, b)))
    return out


@dataclass
class Violation:
    kind: str  # "false_tail", "false_arrow", "missing_adjacency", "extra_adjacency"
    a: int
    b: int  # the mark sits at b
    detail: str = ""


@dataclass
class Report:
    marks: int = 0
    tails: int = 0
    arrows: int = 0
    circles: int = 0
    undirected: int = 0
    undirected_from_cycle: int = 0
    undirected_from_selection: int = 0
    edges: int = 0
    true_edges: int = 0
    violations: list[Violation] = field(default_factory=list)

    def count(self, kind: str) -> int:
        return sum(v.kind == kind for v in self.violations)

    @property
    def sound(self) -> bool:
        return not self.violations

    def summary(self) -> dict:
        return {
            "marks": self.marks,
            "tails": self.tails,
            "arrows": self.arrows,
            "circles": self.circles,
            "undirected": self.undirected,
            "undirected_from_cycle": self.undirected_from_cycle,
            "undirected_from_selection": self.undirected_from_selection,
            "edges": self.edges,
            "true_edges": self.true_edges,
            "false_tail": self.count("false_tail"),
            "false_arrow": self.count("false_arrow"),
            "missing_adjacency": self.count("missing_adjacency"),
            "extra_adjacency": self.count("extra_adjacency"),
        }


def check(pag: PAG, graph: Graph, oracle: Oracle | None = None) -> Report:
    """Check every mark and adjacency of ``pag`` against ``graph``."""
    oracle = oracle or Oracle(graph)
    sel = set(graph.selection)
    anc_s = {v: graph.ancestors({v} | sel) for v in pag.nodes}
    label = graph.scc()
    rep = Report()
    truth = true_adjacencies(oracle)
    rep.true_edges = len(truth)
    found = set()
    for a, b, mark_a, mark_b in pag.edges():
        found.add(frozenset((a, b)))
        rep.edges += 1
        for x, y, m in ((a, b, mark_b), (b, a, mark_a)):  # mark m sits at y
            rep.marks += 1
            if m == TAIL:
                rep.tails += 1
                if y not in anc_s[x]:
                    rep.violations.append(Violation("false_tail", x, y, "tail claims ancestor of other end or S"))
            elif m == ARROW:
                rep.arrows += 1
                if y in anc_s[x]:
                    rep.violations.append(Violation("false_arrow", x, y, "arrowhead claims not an ancestor"))
            elif m == CIRCLE:
                rep.circles += 1
        if mark_a == TAIL and mark_b == TAIL:
            rep.undirected += 1
            if label[a] == label[b]:
                rep.undirected_from_cycle += 1
            if a in graph.ancestors(sel) or b in graph.ancestors(sel):
                rep.undirected_from_selection += 1
    for e in truth - found:
        a, b = sorted(e)
        rep.violations.append(Violation("missing_adjacency", a, b))
    for e in found - truth:
        a, b = sorted(e)
        rep.violations.append(Violation("extra_adjacency", a, b))
    return rep
