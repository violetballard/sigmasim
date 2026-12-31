"""Finite-sample runs: data from an SCM, FCI with a statistical test, scored against the graph.

Scoring uses the same ancestral reading of marks as ``check``. Adjacency truth
comes from the sigma-separation oracle (the target for any simple SCM). Each
wrong mark is also tagged by whether either endpoint lies on a cycle, which is
where the weak-link question (RQ5) expects errors to gather.
"""
from __future__ import annotations

import time
import zlib
from dataclasses import asdict, dataclass

import numpy as np

from .check import check, true_adjacencies
from .citests import RCoT
from .fci import fci
from .generate import random_graph
from .oracle import Oracle
from .scm import FisherZ, loop_gain, random_scm, sample


@dataclass(frozen=True)
class DataCell:
    n_obs: int
    cycles: str
    n_latent: int
    selection: str
    degree: float
    kind: str  # "linear", "tanh" or "sin"
    n: int  # sample size
    weak_link: float | None = None
    alpha: float = 0.01
    keep: float = 0.5
    test: str = "fisherz"  # "fisherz" or "rcot"
    strength: tuple[float, float] = (0.4, 0.9)

    def _extra(self) -> str:
        # Defaults add nothing, so keys and seeds of earlier runs are unchanged.
        return "" if self.strength == (0.4, 0.9) else f"|s{self.strength[0]:g}-{self.strength[1]:g}"

    @property
    def key(self) -> str:
        w = "none" if self.weak_link is None else f"{self.weak_link:g}"
        t = "" if self.test == "fisherz" else f"|{self.test}"
        return (f"n{self.n_obs}|{self.cycles}|L{self.n_latent}|{self.selection}|d{self.degree:g}"
                f"|{self.kind}|N{self.n}|w{w}|a{self.alpha:g}|k{self.keep:g}{t}{self._extra()}")

    def graph_key(self) -> str:
        """Seeds the graph and weights from the structure alone, so sample sizes and tests share graphs."""
        w = "none" if self.weak_link is None else f"{self.weak_link:g}"
        return (f"n{self.n_obs}|{self.cycles}|L{self.n_latent}|{self.selection}|d{self.degree:g}"
                f"|{self.kind}|w{w}{self._extra()}")


def run_data(cell: DataCell, k: int, base_seed: int = 20261221) -> dict:
    gseed = zlib.crc32(cell.graph_key().encode())
    g = random_graph(np.random.default_rng([base_seed, gseed, k, 0]), cell.n_obs, cell.cycles,
                     cell.n_latent, cell.selection, cell.degree)
    scm = random_scm(g, np.random.default_rng([base_seed, gseed, k, 1]), kind=cell.kind,
                     weak_link=cell.weak_link, strength=cell.strength)
    x = sample(scm, cell.n, np.random.default_rng([base_seed, gseed, k, 2, cell.n]), keep=cell.keep)
    if cell.test == "rcot":
        test = RCoT(x, g.observed, alpha=cell.alpha, seed=k)
    else:
        test = FisherZ(x, g.observed, alpha=cell.alpha)
    t0 = time.perf_counter()
    pag = fci(g.observed, test)
    secs = time.perf_counter() - t0
    oracle = Oracle(g)
    rep = check(pag, g, oracle)
    found = {frozenset((a, b)) for a, b, _, _ in pag.edges()}
    adj_sigma = true_adjacencies(oracle)
    adj_d = true_adjacencies(Oracle(g, "d"))
    on_cycle = {v for c in g.cycles() for v in c}
    near = {"false_tail": 0, "false_arrow": 0}
    for v in rep.violations:
        if v.kind in near and (v.a in on_cycle or v.b in on_cycle):
            near[v.kind] += 1
    return {
        "cell": cell.key,
        **asdict(cell),
        "k": k,
        "fci_seconds": round(secs, 4),
        "tests": test.calls,
        "conflicts": pag.meta["conflicts"],
        "scale": scm.meta["scale"],
        "loop_gain": round(loop_gain(scm), 4),
        "sigma_only": len(adj_sigma - adj_d),
        "sigma_only_found": len((adj_sigma - adj_d) & found),
        **rep.summary(),
        "false_tail_near_loop": near["false_tail"],
        "false_arrow_near_loop": near["false_arrow"],
        "sound": rep.sound,
    }
