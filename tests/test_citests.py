import numpy as np

from sigmasim.citests import RCoT, _gamma_sf
from sigmasim.loops import LoopCell, loop_world, probe
from sigmasim.oracle import Oracle


def test_gamma_tail_matches_known_values():
    # scipy.stats.gamma.sf(3, 2, scale=1.5) and (40, 5, scale=2)
    assert abs(_gamma_sf(3.0, 2.0, 1.5) - 0.40600584970983794) < 1e-12
    assert abs(_gamma_sf(40.0, 5.0, 2.0) - 1.694474393006737e-05) < 1e-15


def test_rcot_sees_nonlinear_dependence_and_respects_conditioning():
    rng = np.random.default_rng(0)
    n = 2000
    z = rng.standard_normal(n)
    x = np.tanh(2 * z) + 0.5 * rng.standard_normal(n)
    y = np.exp(z) + 0.5 * rng.standard_normal(n)
    t = RCoT(np.c_[x, y, z], [0, 1, 2], alpha=0.01)
    assert not t(0, 1)          # dependent marginally
    assert t(0, 1, [2])         # independent given z
    w = rng.standard_normal(n)
    t2 = RCoT(np.c_[w, w ** 2 + 0.3 * rng.standard_normal(n)], [0, 1], alpha=0.01)
    assert not t2(0, 1)         # zero correlation, still dependent


def test_loop_world_is_sigma_connected_but_d_separated():
    for L in (2, 3, 5):
        g, scm, a, c, loop = loop_world(LoopCell(L, 0.8, "sin", 100))
        assert not Oracle(g)(a, c, set(loop))
        assert Oracle(g, "d")(a, c, set(loop))


def test_probe_finds_strong_two_loop_and_not_linear():
    assert probe(LoopCell(2, 0.9, "sin", 5000), 3)["rcot_detected"] == 3
    assert probe(LoopCell(2, 0.9, "linear", 5000), 3)["rcot_detected"] <= 1


def test_selection_aware_jci_is_sound_on_oracle_and_naive_is_not():
    from sigmasim import check, fci, random_graph
    from sigmasim.jci import add_contexts, jci_background
    naive_wrong = aware_wrong = 0
    for k in range(6):
        g = add_contexts(random_graph(np.random.default_rng([31, k]), 6, "c3", 0, "downstream", 2.0),
                         np.random.default_rng([32, k]))
        o = Oracle(g)
        ctx, sysv = sorted(g.meta["contexts"]), g.meta["system"]
        anc = g.ancestors(set(g.selection))
        bg, fx = jci_background(ctx, sysv, "12")
        naive_wrong += len(check(fci(g.observed, o, background=bg, fixed_adjacent=fx), g, o).violations)
        bg, fx = jci_background(ctx, sysv, "12", not_selection_ancestors=set(sysv) - anc)
        aware_wrong += len(check(fci(g.observed, o, background=bg, fixed_adjacent=fx), g, o).violations)
    assert aware_wrong == 0 and naive_wrong > 0
