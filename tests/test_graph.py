from sigmasim import Graph, LATENT, SELECTION


def test_components_and_ancestors():
    # 0 -> 1 <-> 2 (cycle 1,2,3), 3 -> 4
    g = Graph.from_edges(5, [(0, 1), (1, 2), (2, 3), (3, 1), (3, 4)])
    assert g.sc(1) == frozenset({1, 2, 3})
    assert g.sc(0) == frozenset({0})
    assert g.cycles() == [frozenset({1, 2, 3})]
    assert g.ancestors({2}) == {0, 1, 2, 3}
    assert g.descendants({2}) == {1, 2, 3, 4}


def test_roles():
    g = Graph.from_edges(4, [(2, 0), (2, 1), (0, 3)], latent=[2], selection=[3])
    assert g.observed == [0, 1]
    assert g.latent == [2] and g.roles[2] == LATENT
    assert g.selection == [3] and g.roles[3] == SELECTION


def test_round_trip():
    g = Graph.from_edges(3, [(0, 1), (1, 0)], bidirected=[(1, 2)], latent=[2])
    h = Graph.from_dict(g.to_dict())
    assert h.directed == g.directed and h.bidirected == g.bidirected and h.roles == g.roles


def test_self_loop_rejected():
    import pytest
    with pytest.raises(ValueError):
        Graph.from_edges(2, [(0, 0)])
