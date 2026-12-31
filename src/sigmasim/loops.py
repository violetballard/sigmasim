"""How strong are the dependencies that only sigma-separation implies? (RQ5)

A loop v1 -> v2 -> ... -> vL -> v1 gets two outside parents: A -> v1 and
C -> v_m with m = L // 2 + 1 (v2 for a two-node loop). Given every loop node,
A and C are d-separated but sigma-connected. In a linear model they are then
independent; in a nonlinear one they depend on each other only through the
Jacobian of the loop, whose swing is set by the loop gain (the product of the
weights around it). So the chance that a test sees this dependency should
rise with loop gain and with the curvature of the link function, and fall when
one link is weak.

``loop_world`` builds the graph and SCM; ``probe`` samples it and tests A
against C given the loop with RCoT (and Fisher-z for contrast).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .citests import RCoT
from .graph import Graph
from .oracle import Oracle
from .scm import SCM, FisherZ, sample


@dataclass(frozen=True)
class LoopCell:
    length: int  # nodes in the loop, at least 2
    weight: float  # absolute weight of each loop edge
    kind: str  # "tanh" or "sin" (or "linear" as a control)
    n: int
    weak: float | None = None  # if set, one loop edge gets this weight instead
    outside: float = 1.0  # weight of A -> v1 and C -> v_m

    @property
    def gain(self) -> float:
        w = [self.weight] * self.length
        if self.weak is not None:
            w[-1] = self.weak
        return float(np.prod(w))


def loop_world(cell: LoopCell) -> tuple[Graph, SCM, int, int, list[int]]:
    L = cell.length
    loop = list(range(L))
    a, c = L, L + 1
    m = L // 2
    edges = [(loop[i], loop[(i + 1) % L]) for i in range(L)] + [(a, loop[0]), (c, loop[m])]
    g = Graph.from_edges(L + 2, edges)
    B = np.zeros((L + 2, L + 2))
    for i in range(L):
        B[loop[(i + 1) % L], loop[i]] = cell.weight
    if cell.weak is not None:
        B[loop[0], loop[L - 1]] = cell.weak  # the edge that closes the loop
    B[loop[0], a] = cell.outside
    B[loop[m], c] = cell.outside
    return g, SCM(g, B, cell.kind, meta={"gain": cell.gain}), a, c, loop


def probe(cell: LoopCell, reps: int, seed: int = 20261222, alpha: float = 0.01) -> dict:
    g, scm, a, c, loop = loop_world(cell)
    assert not Oracle(g, "sigma")(a, c, set(loop)) and Oracle(g, "d")(a, c, set(loop))
    rcot = fz = 0
    for r in range(reps):
        x = sample(scm, cell.n, np.random.default_rng([seed, cell.length, int(cell.weight * 1000),
                                                        int((cell.weak or 0) * 1000), cell.n, r,
                                                        ["linear", "tanh", "sin"].index(cell.kind)]))
        rcot += RCoT(x, g.observed, alpha=alpha, seed=r).pvalue(a, c, loop) < alpha
        fz += not FisherZ(x, g.observed, alpha=alpha)(a, c, set(loop))
    return {**asdict(cell), "gain": round(cell.gain, 4), "reps": reps,
            "rcot_detected": int(rcot), "fisherz_detected": int(fz)}
