"""Partial ancestral graphs.

Marks follow pcalg's convention: ``amat[i, j]`` is the mark at node j on the
edge between i and j.

* 0: no edge
* 1: circle
* 2: arrowhead
* 3: tail

So ``amat[i, j] == 2`` and ``amat[j, i] == 3`` reads i -> j.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

NONE, CIRCLE, ARROW, TAIL = 0, 1, 2, 3
_END = {CIRCLE: "o", ARROW: ">", TAIL: "-"}
_START = {CIRCLE: "o", ARROW: "<", TAIL: "-"}


@dataclass
class PAG:
    """A PAG over a list of graph node ids."""

    nodes: list[int]
    amat: np.ndarray
    sepset: dict[frozenset[int], frozenset[int]] = field(default_factory=dict)
    names: list[str] | None = None
    meta: dict = field(default_factory=dict)

    @property
    def p(self) -> int:
        return len(self.nodes)

    def index(self, node: int) -> int:
        return self.nodes.index(node)

    def adjacent(self, i: int, j: int) -> bool:
        """Adjacency by position, not node id."""
        return self.amat[i, j] != NONE

    def edges(self) -> list[tuple[int, int, int, int]]:
        """(node a, node b, mark at a, mark at b) for each edge, a < b by position."""
        out = []
        for i in range(self.p):
            for j in range(i + 1, self.p):
                if self.amat[i, j] != NONE:
                    out.append((self.nodes[i], self.nodes[j], int(self.amat[j, i]), int(self.amat[i, j])))
        return out

    def label(self, node: int) -> str:
        return self.names[self.index(node)] if self.names else f"X{node}"

    def edge_text(self, a: int, b: int) -> str:
        i, j = self.index(a), self.index(b)
        return f"{self.label(a)} {_START[int(self.amat[j, i])]}-{_END[int(self.amat[i, j])]} {self.label(b)}"

    def to_tetrad(self) -> str:
        """Tetrad's plain-text graph format."""
        lines = ["Graph Nodes:", ";".join(self.label(v) for v in self.nodes), "", "Graph Edges:"]
        for k, (a, b, _, _) in enumerate(self.edges(), 1):
            lines.append(f"{k}. {self.edge_text(a, b)}")
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict:
        return {
            "nodes": list(self.nodes),
            "amat": self.amat.astype(int).tolist(),
            "sepset": {",".join(map(str, sorted(k))): sorted(v) for k, v in self.sepset.items()},
            "names": self.names,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PAG":
        sep = {frozenset(int(x) for x in k.split(",")): frozenset(v) for k, v in d.get("sepset", {}).items()}
        return cls(list(d["nodes"]), np.array(d["amat"], dtype=np.int8), sep, d.get("names"), dict(d.get("meta", {})))

    def __str__(self) -> str:
        return "\n".join(self.edge_text(a, b) for a, b, _, _ in self.edges())
