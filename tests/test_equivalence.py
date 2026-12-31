import numpy as np
import pytest

from sigmasim import ARROW, CIRCLE, TAIL, Graph, Oracle, fci, random_graph, sigma_mag
from sigmasim.equivalence import completeness, equivalence_class, invariant_marks


def test_collider_class_is_one_graph():
    # 0 -> 2 <- 1: the collider fixes both arrowheads; the tails at 0 and 1 vary
    # (0 -> 2 and 0 <-> 2 are equivalent here), so they come back as circles.
    g = Graph.from_edges(3, [(0, 2), (1, 2)])
    o = Oracle(g)
    h = sigma_mag(g, o)
    inv = invariant_marks(equivalence_class(h, o))
    assert inv[0, 2] == ARROW and inv[1, 2] == ARROW
    assert inv[2, 0] == CIRCLE and inv[2, 1] == CIRCLE


def test_truth_is_in_its_class_and_fci_matches_invariants():
    for k in range(10):
        g = random_graph(np.random.default_rng([5, k]), 5, "c3", 1, "on_cycle", degree=2.0)
        o = Oracle(g)
        h = sigma_mag(g, o)
        mem = equivalence_class(h, o, max_edges=9)
        if mem is None:
            continue
        assert any((m == h.amat).all() for m in mem)
        c = completeness(fci(g.observed, o), invariant_marks(mem))
        assert c["fci_contradicts_invariant"] == 0


def test_too_many_edges_returns_none():
    g = Graph.from_edges(5, [(a, b) for a in range(5) for b in range(a + 1, 5)])
    o = Oracle(g)
    assert equivalence_class(sigma_mag(g, o), o, max_edges=5) is None


def test_mark_witnesses_agree_with_enumeration():
    from sigmasim.equivalence import mark_witnesses
    for k in range(6):
        g = random_graph(np.random.default_rng([5, k]), 5, "c3", 1, "on_cycle", degree=2.0)
        o = Oracle(g)
        h = sigma_mag(g, o)
        mem = equivalence_class(h, o, max_edges=9)
        if mem is None:
            continue
        w = mark_witnesses(h, o, fci(g.observed, o), max_leaves=None)
        assert w["circles_missed_invariant"] == 0 and w["oriented_variant"] == 0
        assert w["circles_unknown"] == 0 and w["oriented_unknown"] == 0
