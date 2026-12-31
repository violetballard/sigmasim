from sigmasim import Graph, Oracle, fci, graph_dot, pag_dot


def test_dot_text():
    g = Graph.from_edges(4, [(0, 1), (1, 0), (1, 2), (3, 2)], latent=[3])
    d = graph_dot(g, "example")
    assert d.startswith("digraph") and "cluster_0" in d and "style=dashed" in d
    p = fci(g.observed, Oracle(g))
    assert "arrowhead=" in pag_dot(p, highlight={(1, 2)})
