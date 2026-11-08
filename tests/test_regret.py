"""Regret arithmetic on a two-arm toy with known means, intervals over seeds, and pairing."""

import numpy as np
import pytest

from fairshare.env.simulator import Simulator
from fairshare.eval.regret import (
    MismatchedSeedsError,
    cumulative_at,
    over_seeds,
    paired_difference,
)
from fairshare.ope.feedback import Float
from fairshare.policies.base import Decision, draw


class AlwaysWorse:
    """Always the worse of two arms: regret is exactly the gap every round."""

    n_actions = 3

    def __init__(self) -> None:
        self._rng = np.random.default_rng(0)

    def act(self, context: Float) -> Decision:
        return draw(np.array([1.0, 0.0, 0.0]), self._rng)

    def update(self, context: Float, action: int, reward: float) -> None:
        pass


def test_regret_is_the_gap_times_the_rounds_on_a_toy_with_known_means():
    # Arm 0 at 0.2 and arm 1 at 0.5 for everyone; arm 2 never best.
    sim = Simulator(np.zeros((10, 1)), np.tile([0.2, 0.5, 0.1], (10, 1)))
    run = sim.run(AlwaysWorse(), n_rounds=1_000, seed=1)
    assert cumulative_at(run.regret, (10, 100, 1_000)) == pytest.approx(
        {10: 3.0, 100: 30.0, 1_000: 300.0}
    )


def test_a_run_shorter_than_the_horizon_is_refused():
    with pytest.raises(ValueError, match="cannot report"):
        cumulative_at(np.zeros(10), (100,))


def test_the_interval_over_seeds_covers_the_mean_and_narrows_with_seeds():
    rng = np.random.default_rng(3)
    few = over_seeds(dict(enumerate(rng.normal(5.0, 1.0, 20))))
    many = over_seeds(dict(enumerate(rng.normal(5.0, 1.0, 400))))
    assert few["ci"][0] < few["mean"] < few["ci"][1]
    assert many["ci"][1] - many["ci"][0] < few["ci"][1] - few["ci"][0]
    assert many["ci"][0] < 5.0 < many["ci"][1]


def test_a_paired_difference_refuses_mismatched_seeds():
    with pytest.raises(MismatchedSeedsError, match="seeds differ"):
        paired_difference({1: 1.0, 2: 2.0}, {1: 1.0, 3: 2.0})


def test_pairing_removes_the_shared_noise():
    rng = np.random.default_rng(4)
    shared = rng.normal(0.0, 10.0, 200)
    a = {s: 1.0 + shared[s] for s in range(200)}
    b = {s: shared[s] for s in range(200)}
    out = paired_difference(a, b)
    assert out["mean"] == pytest.approx(1.0)
    assert out["ci"][1] - out["ci"][0] < 1e-9
