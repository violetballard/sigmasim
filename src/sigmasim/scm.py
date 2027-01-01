"""Simple structural causal models with cycles, solved at equilibrium.

Each variable is ``x_i = f(sum_j B[i, j] x_j) + e_i`` with Gaussian noise, where
B follows the graph's directed edges (``B[child, parent]``) and f is the
identity (linear), tanh, or sin. A sample is the equilibrium of these equations.

* Linear: ``x = (I - B)^-1 e``, unique when I - B is invertible; we require the
  spectral radius of B below 1 so the equilibrium is also stable.
* tanh: fixed-point iteration from zero. tanh is 1-Lipschitz, so the map is a
  contraction when the largest singular value of B is below 1, which makes the
  equilibrium unique for every noise draw and the SCM simple. ``random_scm``
  rescales B to meet that bound and records the factor it used.
* sin: the same contraction argument (sin is 1-Lipschitz). tanh models at these
  strengths stay close to linear, so the dependencies that only
  sigma-separation implies are too weak to detect; sin is the strongly
  nonlinear arm.

Why sigma-only dependencies are weak: in a two-node loop x1 = f(a x0 + b x2) + e1,
x2 = f(c x3 + d x1) + e2, the density of (x0, x3) given (x1, x2) factors except
for the Jacobian 1 - b d f'(.) f'(.), which couples x0 and x3. Its swing is set
by the loop gain b d, which contraction keeps below 1. So these dependencies
grow with loop gain and with the curvature of f, and fade on loops with a weak
link. ``loop_gain`` reports the spectral radius of B on each loop.

Linear cyclic models obey d-separation. Wherever that implies an independence
that sigma-separation does not, they are not sigma-faithful. The tanh models are the main
arm; the linear ones are a stress test.

Edge strengths are drawn from ``strength`` with a random sign. ``weak_link``
sets one edge inside each cycle to that absolute strength, which is how the
weakest-link question (RQ5) is posed.

Selection nodes get the same kind of equation; ``sample`` keeps the rows where
every selection variable is above its ``1 - keep`` quantile.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .graph import Graph


KINDS = ("linear", "tanh", "sin")
# tanh and sin are both 1-Lipschitz, so a spectral norm under 1 keeps the map
# contractive. Wider noise for sin was tried and weakens the sigma-only
# dependencies (the sine term shrinks relative to the noise), so all use sd 1.
NOISE_SD = {"linear": 1.0, "tanh": 1.0, "sin": 1.0}
_LINK = {"tanh": np.tanh, "sin": np.sin}


@dataclass
class SCM:
    graph: Graph
    B: np.ndarray
    kind: str = "tanh"
    noise_sd: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if self.noise_sd is None:
            self.noise_sd = np.full(self.graph.n, NOISE_SD[self.kind])


def random_scm(
    graph: Graph,
    rng: np.random.Generator,
    *,
    kind: str = "tanh",
    strength: tuple[float, float] = (0.4, 0.9),
    weak_link: float | None = None,
    max_norm: float = 0.95,
) -> SCM:
    """Draw edge weights for ``graph`` and make the equilibrium unique."""
    n = graph.n
    B = np.zeros((n, n))
    for a, b in sorted(graph.directed):
        B[b, a] = rng.uniform(*strength) * rng.choice((-1.0, 1.0))
    weak_edges = []
    if weak_link is not None:
        for comp in graph.cycles():
            inside = sorted((a, b) for a, b in graph.directed if a in comp and b in comp)
            a, b = inside[int(rng.integers(len(inside)))]
            B[b, a] = np.sign(B[b, a]) * weak_link
            weak_edges.append((a, b))
    scale = 1.0
    if kind in _LINK:
        norm = np.linalg.norm(B, 2)
        if norm >= max_norm:
            scale = max_norm / norm
    else:
        rho = max(abs(np.linalg.eigvals(B))) if n else 0.0
        if rho >= max_norm:
            scale = max_norm / rho
    B *= scale
    return SCM(graph, B, kind, meta={"scale": scale, "weak_edges": weak_edges, "weak_link": weak_link,
                                     "strength": strength})


def loop_gain(scm: SCM) -> float:
    """Largest spectral radius of B restricted to a strongly connected component (0 if acyclic)."""
    best = 0.0
    for comp in scm.graph.cycles():
        idx = sorted(comp)
        sub = scm.B[np.ix_(idx, idx)]
        best = max(best, float(max(abs(np.linalg.eigvals(sub)))))
    return best


def _solve(scm: SCM, e: np.ndarray, tol: float = 1e-10, max_iter: int = 10000) -> np.ndarray:
    """Equilibria for noise rows e (samples by variables)."""
    if scm.kind == "linear":
        A = np.eye(scm.B.shape[0]) - scm.B
        return np.linalg.solve(A, e.T).T
    x = np.zeros_like(e)
    for _ in range(max_iter):
        new = _LINK[scm.kind](x @ scm.B.T) + e
        if np.max(np.abs(new - x)) < tol:
            return new
        x = new
    raise RuntimeError("equilibrium iteration did not converge")


def sample(scm: SCM, n: int, rng: np.random.Generator, *, keep: float = 0.5, max_draws: int = 50) -> np.ndarray:
    """n selected rows over the observed variables (columns in ``graph.observed`` order).

    With selection nodes, draws in batches and keeps rows where every selection
    variable is above its population ``1 - keep`` quantile, estimated once from
    a large unselected draw.
    """
    g = scm.graph
    obs = g.observed
    sel = g.selection
    if not sel:
        e = rng.standard_normal((n, g.n)) * scm.noise_sd
        return _solve(scm, e)[:, obs]
    pilot = _solve(scm, rng.standard_normal((20000, g.n)) * scm.noise_sd)
    cut = np.quantile(pilot[:, sel], 1 - keep, axis=0)
    rows = []
    have = 0
    for _ in range(max_draws):
        batch = int(np.ceil((n - have) / keep * 1.2)) + 10
        x = _solve(scm, rng.standard_normal((batch, g.n)) * scm.noise_sd)
        ok = np.all(x[:, sel] > cut, axis=1)
        rows.append(x[ok][:, obs])
        have += int(ok.sum())
        if have >= n:
            break
    data = np.vstack(rows)
    if len(data) < n:
        raise RuntimeError("selection kept too few rows")
    return data[:n]


class FisherZ:
    """Fisher-z partial-correlation test over node ids (True means independent)."""

    def __init__(self, data: np.ndarray, nodes: list[int], alpha: float = 0.01) -> None:
        from math import erf, sqrt

        self.n = data.shape[0]
        self.corr = np.corrcoef(data, rowvar=False)
        self.pos = {v: k for k, v in enumerate(nodes)}
        self.alpha = alpha
        self._erf, self._sqrt = erf, sqrt
        self.calls = 0
        self._cache: dict = {}

    def pvalue(self, x: int, y: int, z) -> float:
        idx = [self.pos[x], self.pos[y]] + [self.pos[v] for v in z]
        sub = self.corr[np.ix_(idx, idx)]
        try:
            prec = np.linalg.inv(sub)
        except np.linalg.LinAlgError:
            prec = np.linalg.pinv(sub)
        r = -prec[0, 1] / np.sqrt(prec[0, 0] * prec[1, 1])
        r = min(0.9999999, max(-0.9999999, r))
        dof = self.n - len(idx) - 1
        if dof <= 0:
            return 1.0
        stat = abs(0.5 * np.log((1 + r) / (1 - r))) * self._sqrt(dof)
        return 2 * (1 - 0.5 * (1 + self._erf(stat / self._sqrt(2))))

    def __call__(self, x: int, y: int, z=()) -> bool:
        key = (min(x, y), max(x, y), frozenset(z))
        if key not in self._cache:
            self.calls += 1
            self._cache[key] = self.pvalue(x, y, list(z)) > self.alpha
        return self._cache[key]
