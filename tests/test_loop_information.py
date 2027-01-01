import numpy as np
import pytest

from sigmasim.loop_information import _world, dependence, gain_bound, log_ratios
from sigmasim.scm import sample


def test_linear_loops_have_no_dependence():
    assert abs(dependence([0.9, 0.9], "linear", draws=50)) < 1e-12


@pytest.mark.parametrize("kind", ["sin", "tanh"])
@pytest.mark.parametrize("weights", [[0.95, 0.95], [0.9, 0.1], [0.9, 0.9, 0.9], [-0.8, 0.9, 0.7, 0.9]])
def test_dependence_is_positive_and_within_the_gain_bound(kind, weights):
    info = dependence(weights, kind, draws=200)
    assert 0 < info <= gain_bound(float(np.prod(np.abs(weights))))


def test_density_matches_simulated_rows():
    """The mean log ratio over real draws is the dependence, and the mean inverse ratio is 1."""
    weights = [0.9, 0.9]
    scm, a, c = _world(weights, "sin", 1.0)
    x = sample(scm, 40000, np.random.default_rng(3))
    stat, _ = log_ratios(x, weights, "sin", points=121)
    r = stat(x[:, a], x[:, c])
    assert abs(r.mean() - dependence(weights, "sin", draws=1000)) < 4 * r.std() / 200
    assert abs(np.exp(-r).mean() - 1) < 4 * np.exp(-r).std() / 200
