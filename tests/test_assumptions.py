import numpy as np

from sigmasim.assumptions import audit_graph, jci_world


def test_right_assertions_stay_sound_and_wrong_ones_show_up():
    rows = []
    for k in range(4):
        for c, s in (("c3", "downstream"), ("two_shared", "on_cycle"), ("c2", "none")):
            for feed in (False, True):
                g = jci_world(np.random.default_rng([1, k]), np.random.default_rng([2, k]), 6, c, s, feed_context=feed)
                rows += audit_graph(g, np.random.default_rng([3, k]))
    kinds = {r["kind"] for r in rows}
    assert {"baseline", "context_endogenous"} <= kinds
    for r in rows:
        if r["kind"] in ("baseline", "direction_right"):
            assert r["sys_wrong"] + r["ctx_wrong"] + r["adj_errors"] == 0
        if r["kind"] == "direction_reversed":
            assert r["sys_wrong"] > 0
        assert r["wrong_asserted"] + r["wrong_spread"] == r["sys_wrong"] + r["ctx_wrong"]
