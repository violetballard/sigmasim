import numpy as np
import pytest

from sigmasim import ARROW, CIRCLE, TAIL, Graph, Oracle, check, fci, random_graph


def run(g, **kw):
    o = Oracle(g)
    return fci(g.observed, o, **kw), o


def mark(pag, a, b):
    return int(pag.amat[pag.index(a), pag.index(b)])


def test_collider():
    g = Graph.from_edges(3, [(0, 2), (1, 2)])
    pag, _ = run(g)
    assert mark(pag, 0, 2) == ARROW and mark(pag, 2, 0) == CIRCLE
    assert mark(pag, 1, 2) == ARROW and mark(pag, 2, 1) == CIRCLE
    assert mark(pag, 0, 1) == 0


def test_chain_all_circles():
    g = Graph.from_edges(3, [(0, 1), (1, 2)])
    pag, _ = run(g)
    assert mark(pag, 0, 1) == CIRCLE and mark(pag, 1, 0) == CIRCLE
    assert mark(pag, 0, 2) == 0


def test_y_structure_orients_tail():
    # 0 -> 2 <- 1, 2 -> 3: R1 gives 2 -> 3
    g = Graph.from_edges(4, [(0, 2), (1, 2), (2, 3)])
    pag, _ = run(g)
    assert mark(pag, 2, 3) == ARROW and mark(pag, 3, 2) == TAIL


def test_latent_confounder_bidirected():
    # 0 -> 1 <-> 2 <- 3 through a latent: 1 <-> 2
    g = Graph.from_edges(5, [(0, 1), (4, 1), (4, 2), (3, 2)], latent=[4])
    pag, _ = run(g)
    assert mark(pag, 1, 2) == ARROW and mark(pag, 2, 1) == ARROW


def test_selection_gives_undirected():
    # 0 -> S <- 1 with S selected: 0 and 1 dependent given S, edge 0 - 1 with tails
    g = Graph.from_edges(5, [(0, 4), (1, 4), (0, 2), (1, 3)], selection=[4])
    pag, _ = run(g)
    rep = check(pag, g)
    assert rep.sound, rep.violations


def _controls(cycles, selection, seeds):
    bad = []
    for seed in seeds:
        g = random_graph(np.random.default_rng(seed), 6, cycles, 1, selection, degree=2.0)
        pag, o = run(g)
        rep = check(pag, g, o)
        if not rep.sound:
            bad.append((seed, rep.violations, pag.meta))
    return bad


@pytest.mark.parametrize("selection", ["none", "random1", "random2"])
def test_control_acyclic(selection):
    """No cycles: FCI with Zhang's rules is sound with or without selection."""
    bad = _controls("none", selection, range(60))
    assert not bad, bad[:3]


@pytest.mark.parametrize("cycles", ["c2", "c3", "two_shared"])
def test_control_cyclic_no_selection(cycles):
    """Cycles without selection: sound (Mooij and Claassen, 2020)."""
    bad = _controls(cycles, "none", range(60))
    assert not bad, bad[:3]
