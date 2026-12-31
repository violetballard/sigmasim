"""Exact independence oracles.

An oracle answers "is x independent of y given z" for observed nodes. It always
adds the selection nodes to the conditioning set, since a selected sample is
conditioned on S whether or not the analyst says so. Latent nodes never appear.

Any object with the same ``__call__(x, y, z) -> bool`` signature (True means
independent) can stand in for an oracle in ``fci``, including a statistical
test on data.
"""
from __future__ import annotations

from typing import Iterable

from .graph import Graph
from .separation import d_separated, sigma_separated


class Oracle:
    """Cached separation oracle over a graph's observed nodes."""

    def __init__(self, graph: Graph, kind: str = "sigma") -> None:
        if kind not in ("sigma", "d"):
            raise ValueError("kind must be 'sigma' or 'd'")
        self.graph = graph
        self.kind = kind
        self.observed = graph.observed
        self._obs = set(self.observed)
        self._sel = frozenset(graph.selection)
        self._sep = sigma_separated if kind == "sigma" else d_separated
        self._cache: dict[tuple[int, int, frozenset[int]], bool] = {}
        self.calls = 0

    def __call__(self, x: int, y: int, z: Iterable[int] = ()) -> bool:
        zs = frozenset(z)
        if x == y or x in zs or y in zs:
            raise ValueError("x, y and z must be disjoint")
        bad = ({x, y} | zs) - self._obs
        if bad:
            raise ValueError(f"oracle queries take observed nodes only, got {sorted(bad)}")
        key = (min(x, y), max(x, y), zs)
        if key not in self._cache:
            self.calls += 1
            self._cache[key] = self._sep(self.graph, x, y, zs | self._sel)
        return self._cache[key]
