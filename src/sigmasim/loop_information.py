"""How much dependence do two outside parents of a loop have, given the loop?

``loops`` asks how often a test detects the dependence that only
sigma-separation implies. This module measures the dependence itself, so that
weak dependence and weak tests can be told apart.

Setup (one loop v1 -> ... -> vL -> v1 with additive noise, as in ``loops``):

    v_k = f(w_k v_{k-1} + [A if k = 1] + [C if k = m]) + e_k,   |f'| <= 1,

with A, C and the noise independent. Changing variables from the noise to the
loop multiplies the density by det(I - M) = 1 - prod_k w_k f'(s_k), where s_k is
the input to node k. Given the loop, s_1 depends only on A, s_m only on C, and
every other s_k is fixed, so

    p(a, c | v)  is proportional to  g(a) h(c) J(a, c),   J = 1 - kappa f'(s_1) f'(s_m),

with |kappa| at most the loop gain G = prod |w_k|. J is the only tie between A
and C. It is constant for linear links, and it stays within [1 - G, 1 + G], which
gives the bound

    I(A; C | loop) <= -log(1 - G^2)  nats

for any noise and outside-parent densities (``gain_bound``). The full
derivation is in docs/loop_gain_bound.md. ``dependence``
integrates the density to get the actual value, and ``lr_power`` simulates the
likelihood-ratio test that knows the model, which no analyst has.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import log, sqrt
from statistics import NormalDist

import numpy as np

from .loops import LoopCell, loop_world
from .scm import SCM, sample

_DERIVATIVE = {
    "tanh": lambda s: 1 / np.cosh(s) ** 2,
    "sin": np.cos,
    "linear": np.ones_like,
}
_LINK = {"tanh": np.tanh, "sin": np.sin, "linear": lambda s: s}


def gain_bound(gain: float) -> float:
    """Upper bound in nats on I(A; C | loop) for a single loop with gain below 1."""
    return -log(1 - gain * gain)


def approx_power(information: float, n: int, alpha: float = 0.01) -> float:
    """Approximate power of the model-knowing likelihood-ratio test at n rows.

    For weak dependence the log-likelihood ratio is close to normal with mean
    +n I or -n I and variance 2 n I.
    """
    normal = NormalDist()
    return normal.cdf(sqrt(2 * n * information) - normal.inv_cdf(1 - alpha))


@dataclass
class _Parts:
    """Conditional densities of A and C on a grid, for each row of loop values."""

    grid: np.ndarray
    inputs: np.ndarray  # loop input to each node, rows by nodes
    kappa: np.ndarray
    g: np.ndarray  # normalized g(a), rows by grid
    h: np.ndarray
    dg: np.ndarray  # f' at node 1 over the grid
    dh: np.ndarray


def _world(weights: list[float], kind: str, outside: float) -> tuple[SCM, int, int]:
    length = len(weights)
    _, scm, a, c, loop = loop_world(LoopCell(length, 0.5, kind, 1, outside=outside))
    for k, w in enumerate(weights):  # weights[k] is the link from node k to node k + 1
        scm.B[loop[(k + 1) % length], loop[k]] = w
    return scm, a, c


def _parts(v: np.ndarray, weights: list[float], kind: str, outside: float, points: int) -> _Parts:
    length = len(weights)
    m = length // 2
    f, d = _LINK[kind], _DERIVATIVE[kind]
    grid = np.linspace(-5.5, 5.5, points)
    inputs = np.stack([weights[(k - 1) % length] * v[:, (k - 1) % length] for k in range(length)], axis=1)
    kappa = np.full(len(v), float(np.prod(weights)))
    for k in range(length):
        if k not in (0, m):
            kappa = kappa * d(inputs[:, k])

    def side(node: int) -> tuple[np.ndarray, np.ndarray]:
        s = outside * grid[None] + inputs[:, [node]]
        p = np.exp(-grid[None] ** 2 / 2 - (v[:, [node]] - f(s)) ** 2 / 2)
        return p / p.sum(1, keepdims=True), d(s)

    g, dg = side(0)
    h, dh = side(m)
    return _Parts(grid, inputs, kappa, g, h, dg, dh)


def dependence(weights: list[float], kind: str, *, draws: int = 3000, seed: int = 1, outside: float = 1.0,
               points: int = 221) -> float:
    """I(A; C | loop) in nats, averaged over ``draws`` equilibrium values of the loop."""
    scm, _, _ = _world(weights, kind, outside)
    v = sample(scm, draws, np.random.default_rng(seed))[:, :len(weights)]
    q = _parts(v, weights, kind, outside, points)
    mg, mh = (q.g * q.dg).sum(1), (q.h * q.dh).sum(1)
    total = 0.0
    for r in range(draws):
        k = q.kappa[r]
        j = 1 - k * np.outer(q.dg[r], q.dh[r])
        z = 1 - k * mg[r] * mh[r]
        ratio = j * z / np.outer(1 - k * q.dg[r] * mh[r], 1 - k * q.dh[r] * mg[r])
        total += float((q.g[r][:, None] * q.h[r][None] * j * np.log(ratio)).sum() / z)
    return total / draws


def log_ratios(x: np.ndarray, weights: list[float], kind: str, outside: float = 1.0, points: int = 221):
    """log p(a, c | v) / (p(a | v) p(c | v)) at each row, and draws of A and C from the null."""
    length = len(weights)
    d = _DERIVATIVE[kind]
    q = _parts(x[:, :length], weights, kind, outside, points)
    mg, mh = (q.g * q.dg).sum(1), (q.h * q.dh).sum(1)

    def stat(a: np.ndarray, c: np.ndarray) -> np.ndarray:
        u, w = d(outside * a + q.inputs[:, 0]), d(outside * c + q.inputs[:, length // 2])
        return np.log((1 - q.kappa * u * w) * (1 - q.kappa * mg * mh)
                      / ((1 - q.kappa * u * mh) * (1 - q.kappa * w * mg)))

    def null(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        step = q.grid[1] - q.grid[0]
        out = []
        for p, u, other in ((q.g, q.dg, mh), (q.h, q.dh, mg)):
            t = p * (1 - q.kappa[:, None] * u * other[:, None])
            t = (t / t.sum(1, keepdims=True)).cumsum(1)
            pick = (t > rng.random((len(x), 1)) * t[:, [-1]]).argmax(1)
            out.append(q.grid[pick] + step * (rng.random(len(x)) - 0.5))
        return out[0], out[1]

    return stat, null


def lr_power(weights: list[float], kind: str, n: int = 10000, reps: int = 100, seed: int = 7,
             alpha: float = 0.01) -> float:
    """Simulated power of the likelihood-ratio test that knows the model."""
    scm, a, c = _world(weights, kind, 1.0)
    rng = np.random.default_rng(seed)
    alt, nul = [], []
    for r in range(reps):
        x = sample(scm, n, np.random.default_rng([seed, r]))
        stat, null = log_ratios(x, weights, kind)
        alt.append(stat(x[:, a], x[:, c]).sum())
        nul.append(stat(*null(rng)).sum())
    cut = np.mean(nul) + NormalDist().inv_cdf(1 - alpha) * np.std(nul, ddof=1)
    return float(np.mean(np.array(alt) > cut))
