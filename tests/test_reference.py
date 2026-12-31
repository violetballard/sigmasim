import numpy as np

from sigmasim import Oracle, fci, random_graph
from sigmasim.reference import answer_table, compare, export_world


def test_answer_table_keys_and_values():
    g = random_graph(np.random.default_rng(2), 5, "c2", 1, "on_cycle")
    t = answer_table(g)
    # 10 pairs, each with 2**3 conditioning sets
    assert len(t) == 10 * 8
    o = Oracle(g)
    obs = g.observed
    assert t["0,1|2,3"] == int(o(obs[0], obs[1], [obs[2], obs[3]]))


def test_compare_counts_differences():
    g = random_graph(np.random.default_rng(3), 5, "c3", 0, "none")
    p = fci(g.observed, Oracle(g))
    assert compare(p, p.amat)["same"]
    other = p.amat.copy()
    i, j = np.argwhere(other != 0)[0]
    other[i, j] = 3 if other[i, j] != 3 else 2
    c = compare(p, other)
    assert not c["same"] and c["mark_diff"] == 1 and c["adjacency_diff"] == 0


def test_export_round_trip():
    g = random_graph(np.random.default_rng(4), 5, "none", 1, "random1")
    w = export_world(g, "x")
    assert w["tag"] == "x" and w["p"] == 5 and w["graph"] == g.to_dict()
