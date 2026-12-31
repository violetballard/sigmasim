import networkx as nx
import numpy as np
import pytest

from helpers import random_digraph, random_queries, to_networkx
from sigmasim import Graph, acyclify, d_separated, sigma_separated


def test_forre_mooij_example():
    # X1 -> X2 <-> X3 <- X4 (2 and 3 form a cycle). Given {X2, X3}:
    # d-separated, but not sigma-separated, because X3's tail points into its own component.
    g = Graph.from_edges(4, [(0, 1), (1, 2), (2, 1), (3, 2)])
    assert d_separated(g, 0, 3, {1, 2})
    assert not sigma_separated(g, 0, 3, {1, 2})


def test_tail_out_of_component_blocks():
    # 0 -> 1 <-> 2 -> 3: conditioning on 2 blocks, since 2 -> 3 leaves the component
    g = Graph.from_edges(4, [(0, 1), (1, 2), (2, 1), (2, 3)])
    assert sigma_separated(g, 0, 3, {2})
    assert not sigma_separated(g, 0, 3, {1})  # 1's tail points to 2, same component


def test_collider_and_descendant():
    g = Graph.from_edges(4, [(0, 2), (1, 2), (2, 3)])
    assert sigma_separated(g, 0, 1)
    assert not sigma_separated(g, 0, 1, {2})
    assert not sigma_separated(g, 0, 1, {3})


def test_disjoint_sets_required():
    g = Graph.from_edges(3, [(0, 1)])
    with pytest.raises(ValueError):
        sigma_separated(g, 0, 0)
    with pytest.raises(ValueError):
        sigma_separated(g, 0, 1, {1})


@pytest.mark.parametrize("seed", range(5))
def test_acyclic_matches_networkx(seed):
    rng = np.random.default_rng(seed)
    for _ in range(40):
        g = random_digraph(rng, 7, 0.3, cyclic=False)
        G = to_networkx(g)
        for x, y, z in random_queries(rng, 7, 25):
            truth = nx.is_d_separator(G, {x}, {y}, z)
            assert d_separated(g, x, y, z) == truth
            assert sigma_separated(g, x, y, z) == truth


@pytest.mark.parametrize("seed", range(5))
def test_sigma_equals_d_in_acyclification(seed):
    """Forre and Mooij (2017): sigma-separation in G is d-separation in its acyclification."""
    rng = np.random.default_rng(100 + seed)
    for _ in range(40):
        g = random_digraph(rng, 7, 0.25, cyclic=True)
        a = acyclify(g)
        G = to_networkx(a)
        assert nx.is_directed_acyclic_graph(G)
        for x, y, z in random_queries(rng, 7, 25):
            s = sigma_separated(g, x, y, z)
            assert s == d_separated(a, x, y, z)
            assert s == nx.is_d_separator(G, {x}, {y}, z)
