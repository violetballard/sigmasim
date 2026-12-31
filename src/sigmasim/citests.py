"""A nonparametric conditional-independence test: RCoT (Strobl, Zhang and Visweswaran, 2019).

Gaussian partial-correlation tests only see linear dependence, so on cyclic data
they answer as if the model were linear and miss the dependencies that set
sigma-separation apart from d-separation. RCoT approximates a kernel test with
random Fourier features:

1. standardize X, Y and Z, and map each through random cosine features
   (``n_xy`` features for X and for Y, ``n_z`` for Z, bandwidths by the median
   heuristic);
2. remove what the Z features predict from the X and Y features (ridge
   regression);
3. the statistic is n times the squared Frobenius norm of the cross-covariance
   of the residual features;
4. under independence it is close to a weighted sum of chi-squares, whose
   weights are the eigenvalues of the covariance of the residual products; the
   p-value uses a gamma distribution with the same mean and variance
   (Satterthwaite-Welch), where Strobl et al. use the Lindsay-Pilla-Basak
   approximation.

NumPy only. Features are drawn from a seed fixed per test, so answers repeat.
"""
from __future__ import annotations

import math

import numpy as np


def _gamma_sf(x: float, shape: float, scale: float) -> float:
    """Upper tail of a gamma distribution, by series or continued fraction."""
    if x <= 0:
        return 1.0
    a, z = shape, x / scale
    if z < a + 1:  # series for the lower regularized gamma
        term = total = 1.0 / a
        n = a
        for _ in range(10000):
            n += 1
            term *= z / n
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        lower = total * math.exp(-z + a * math.log(z) - math.lgamma(a))
        return max(0.0, 1.0 - lower)
    # Lentz continued fraction for the upper regularized gamma
    tiny = 1e-300
    b = z + 1 - a
    c = 1 / tiny
    d = 1 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-14:
            break
    return min(1.0, math.exp(-z + a * math.log(z) - math.lgamma(a)) * h)


def _features(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    if x.ndim == 1:
        x = x[:, None]
    m = min(len(x), 500)
    sub = x[:m]
    d = np.sqrt(((sub[:, None, :] - sub[None, :, :]) ** 2).sum(-1))
    sigma = np.median(d[d > 0]) if np.any(d > 0) else 1.0
    W = rng.standard_normal((x.shape[1], k)) / sigma
    b = rng.uniform(0, 2 * np.pi, k)
    f = np.sqrt(2.0) * np.cos(x @ W + b)
    return f - f.mean(0)


class RCoT:
    """RCoT over node ids (True means independent)."""

    def __init__(self, data: np.ndarray, nodes: list[int], alpha: float = 0.01,
                 n_xy: int = 5, n_z: int = 100, ridge: float = 1e-10, seed: int = 0) -> None:
        sd = data.std(0)
        sd[sd == 0] = 1
        self.x = (data - data.mean(0)) / sd
        self.n = len(data)
        self.pos = {v: k for k, v in enumerate(nodes)}
        self.alpha, self.n_xy, self.n_z, self.ridge, self.seed = alpha, n_xy, n_z, ridge, seed
        self.calls = 0
        self._cache: dict = {}

    def pvalue(self, x: int, y: int, z) -> float:
        z = sorted(z)
        key = (min(x, y), max(x, y), tuple(z))
        rng = np.random.default_rng([self.seed, *key[:2], *key[2]])
        fx = _features(self.x[:, self.pos[x]], self.n_xy, rng)
        fy = _features(self.x[:, self.pos[y]], self.n_xy, rng)
        if z:
            fz = _features(self.x[:, [self.pos[v] for v in z]], self.n_z, rng)
            A = fz.T @ fz + self.ridge * self.n * np.eye(fz.shape[1])
            fx = fx - fz @ np.linalg.solve(A, fz.T @ fx)
            fy = fy - fz @ np.linalg.solve(A, fz.T @ fy)
        n = self.n
        cxy = fx.T @ fy / n
        stat = n * float((cxy ** 2).sum())
        prod = (fx[:, :, None] * fy[:, None, :]).reshape(n, -1)
        prod = prod - prod.mean(0)
        lam = np.linalg.eigvalsh(prod.T @ prod / n)
        lam = lam[lam > 1e-12]
        if len(lam) == 0:
            return 1.0
        mean, var = lam.sum(), 2 * (lam ** 2).sum()
        return _gamma_sf(stat, mean ** 2 / var, var / mean)

    def __call__(self, x: int, y: int, z=()) -> bool:
        key = (min(x, y), max(x, y), frozenset(z))
        if key not in self._cache:
            self.calls += 1
            self._cache[key] = self.pvalue(x, y, list(z)) > self.alpha
        return self._cache[key]
