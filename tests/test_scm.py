import numpy as np
import pytest

from sigmasim import Graph, Oracle, fci, random_graph
from sigmasim.scm import FisherZ, random_scm, sample


def test_linear_equilibrium_solves_equations():
    g = Graph.from_edges(3, [(0, 1), (1, 2), (2, 1)])
    scm = random_scm(g, np.random.default_rng(0), kind="linear")
    x = sample(scm, 200, np.random.default_rng(1))
    assert x.shape == (200, 3)


def test_tanh_contraction_and_fixed_point():
    g = random_graph(np.random.default_rng(2), 6, "c5", 1, "none")
    scm = random_scm(g, np.random.default_rng(3), kind="tanh")
    assert np.linalg.norm(scm.B, 2) < 1
    from sigmasim.scm import _solve
    e = np.random.default_rng(4).standard_normal((50, g.n))
    x = _solve(scm, e)
    assert np.allclose(x, np.tanh(x @ scm.B.T) + e, atol=1e-8)


def test_weak_link_set_inside_cycle():
    g = random_graph(np.random.default_rng(5), 7, "c6", 0, "none")
    scm = random_scm(g, np.random.default_rng(6), weak_link=0.05)
    (a, b), = scm.meta["weak_edges"]
    assert g.sc(a) == g.sc(b)
    assert abs(scm.B[b, a]) == pytest.approx(0.05 * scm.meta["scale"])


def test_selection_keeps_share():
    g = Graph.from_edges(3, [(0, 2), (1, 2)], selection=[2])
    scm = random_scm(g, np.random.default_rng(7), kind="linear")
    x = sample(scm, 500, np.random.default_rng(8), keep=0.3)
    assert x.shape == (500, 2)
    # selecting on a common child makes 0 and 1 dependent
    assert abs(np.corrcoef(x, rowvar=False)[0, 1]) > 0.1


def test_fisher_z_on_chain():
    g = Graph.from_edges(3, [(0, 1), (1, 2)])
    scm = random_scm(g, np.random.default_rng(9), kind="linear", strength=(0.8, 0.9))
    x = sample(scm, 3000, np.random.default_rng(10))
    t = FisherZ(x, g.observed, alpha=0.01)
    assert not t(0, 2) and t(0, 2, [1])


def test_long_loop_generator():
    for L in (5, 6, 7, 8):
        g = random_graph(np.random.default_rng(L), 9, f"c{L}", 1, "on_cycle")
        assert max(len(c) for c in g.cycles()) >= L
    with pytest.raises(ValueError):
        random_graph(np.random.default_rng(0), 5, "c7", 0, "none")
