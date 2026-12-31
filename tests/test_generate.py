import numpy as np
import pytest

from sigmasim import random_graph
from sigmasim.generate import CYCLES, SELECTIONS, design_cells, supported


def test_seeded():
    a = random_graph(np.random.default_rng(7), 8, "two_shared", 2, "two_cycles")
    b = random_graph(np.random.default_rng(7), 8, "two_shared", 2, "two_cycles")
    assert a.to_dict() == b.to_dict()


@pytest.mark.parametrize("cycles,selection", design_cells())
def test_cells(cycles, selection):
    rng = np.random.default_rng(1)
    for _ in range(20):
        g = random_graph(rng, 7, cycles, 1, selection)
        assert len(g.observed) == 7 and len(g.latent) == 1
        assert len(g.selection) == (0 if selection == "none" else 1)
        for s in g.selection:
            assert not g.children(s)
        assert g.has_cycle() == (cycles != "none")


def test_unsupported_cells_refused():
    with pytest.raises(ValueError):
        random_graph(np.random.default_rng(0), 7, "none", 1, "on_cycle")
    with pytest.raises(ValueError):
        random_graph(np.random.default_rng(0), 7, "c3", 1, "two_cycles")


def test_design_cells_count():
    # 3 acyclic + 5 for each one-cycle structure + 6 for each two-cycle structure
    assert len(design_cells()) == 3 + 5 * 2 + 6 * 2
