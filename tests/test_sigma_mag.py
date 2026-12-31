import numpy as np
import pytest

from sigmasim import ARROW, TAIL, Graph, Oracle, fci, m_separated, missed_colliders, random_graph, sigma_mag, validate
from sigmasim.generate import design_cells


def mark(h, a, b):
    return int(h.amat[h.index(a), h.index(b)])


def test_selection_collider_becomes_undirected():
    # 0 -> S <- 1: both are ancestors of S, so tails at both ends
    g = Graph.from_edges(3, [(0, 2), (1, 2)], selection=[2])
    h = sigma_mag(g)
    assert mark(h, 0, 1) == TAIL and mark(h, 1, 0) == TAIL


def test_cycle_becomes_undirected():
    g = Graph.from_edges(3, [(0, 1), (1, 0), (1, 2)])
    h = sigma_mag(g)
    assert mark(h, 0, 1) == TAIL and mark(h, 1, 0) == TAIL
    assert mark(h, 1, 2) == ARROW and mark(h, 2, 1) == TAIL


def test_inducing_walk_through_selected_collider():
    # Reconstruction of the a -> b <-> d case in Yao and Mooij (2025), section 3:
    # b is a collider and an ancestor of s, so a and d are adjacent, oriented a -> d.
    a, b, d, u, s = range(5)
    g = Graph.from_edges(5, [(a, b), (u, b), (u, d), (b, s), (a, s)], latent=[u], selection=[s])
    h = sigma_mag(g)
    assert mark(h, a, d) == ARROW and mark(h, d, a) == TAIL


def test_m_separation_simple():
    g = Graph.from_edges(3, [(0, 1), (1, 2)])
    h = sigma_mag(g)
    assert m_separated(h, 0, 2, [1])
    assert not m_separated(h, 0, 2)


@pytest.mark.parametrize("cycles,selection", design_cells())
def test_theorem_2_and_definition_4(cycles, selection):
    """The built sigma-MAG meets Definition 4 and Theorem 2 on every query."""
    for k in range(8):
        g = random_graph(np.random.default_rng([3, k]), 6, cycles, 1, selection, degree=2.5)
        o = Oracle(g)
        h = sigma_mag(g, o)
        v = validate(h, o)
        assert v["ancestral"] == v["sigma_complete"] == v["same_type"] == v["arrow_clique"] == 0, (k, v)
        assert v["m_vs_sigma"] == 0, (k, v, g.to_dict())


def test_fci_orients_every_invariant_collider_in_controls():
    for k in range(30):
        g = random_graph(np.random.default_rng([4, k]), 6, "none", 1, "random2")
        o = Oracle(g)
        assert missed_colliders(fci(g.observed, o), sigma_mag(g, o)) == 0
