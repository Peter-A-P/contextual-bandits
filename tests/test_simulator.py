"""The simulator: regret on a toy with known means, pairing by seed, and the two models."""

import numpy as np
import pytest

from fairshare.env.simulator import (
    FAMILIES,
    Simulator,
    calibration,
    expected_visit_rates,
    policy_features,
)
from fairshare.ope.feedback import Float
from fairshare.policies.base import Decision
from fairshare.policies.thompson import BernoulliThompson
from fairshare.policies.uniform import Uniform

#: Two kinds of customer; the best arm differs between them.
MU = np.array([[0.1, 0.3, 0.2], [0.4, 0.1, 0.2]])


class Oracle:
    """Plays the best arm for each customer kind, read off its one feature."""

    n_actions = 3

    def act(self, context: Float) -> Decision:
        a = int(np.argmax(MU[int(context[0])]))
        p = np.zeros(3)
        p[a] = 1.0
        return Decision(a, 1.0, p)

    def update(self, context: Float, action: int, reward: float) -> None:
        pass


def _toy() -> Simulator:
    kinds = np.array([0, 1] * 50)
    return Simulator(kinds[:, None].astype(np.float64), MU[kinds])


def test_the_oracle_has_no_regret():
    run = _toy().run(Oracle(), n_rounds=500, seed=1)
    assert run.regret.max() == 0.0
    assert run.expected.mean() == pytest.approx(0.35, abs=0.03)


def test_uniform_regret_is_the_mean_gap_to_the_best_arm():
    # Kind 0 gaps (0.2, 0, 0.1), kind 1 gaps (0, 0.3, 0.2): mean 0.8 / 6.
    run = _toy().run(Uniform(3, seed=0), n_rounds=30_000, seed=2)
    assert run.regret.mean() == pytest.approx(0.8 / 6, abs=0.005)
    assert np.allclose(run.propensities, 1 / 3)


def test_the_same_seed_meets_the_same_customers_whatever_the_policy():
    sim = _toy()
    a = sim.run(Uniform(3, seed=0), n_rounds=200, seed=5)
    b = sim.run(BernoulliThompson(3, seed=0), n_rounds=200, seed=5)
    assert (a.rows == b.rows).all()
    same = a.actions == b.actions
    assert (a.rewards[same] == b.rewards[same]).all()


def test_rates_outside_zero_one_are_refused():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        Simulator(np.zeros((2, 1)), np.array([[0.1, 1.2, 0.3], [0.1, 0.2, 0.3]]))


@pytest.mark.slow
@pytest.mark.parametrize("family", FAMILIES)
def test_each_family_is_calibrated_on_held_out_hillstrom(family: str):
    from fairshare.data import hillstrom

    data = hillstrom.load()
    x = policy_features(data)
    assert x.shape == (64_000, 12)
    assert np.allclose(x.mean(axis=0), 0, atol=1e-9)
    mu = expected_visit_rates(data, family, seed=20261112)  # type: ignore[arg-type]
    assert mu.shape == (64_000, 3)
    cal = calibration(data, mu)
    for arm in cal["arms"].values():
        assert arm["predicted"] == pytest.approx(arm["observed"], abs=0.01)
        assert arm["brier"] < arm["brier_base_rate"]
        assert arm["ece"] < 0.02


def test_a_capped_policy_keeps_every_segment_near_its_fair_share():
    from fairshare.policies.capped import Capped
    from fairshare.policies.thompson import LinearThompson

    # Two segments, 20% and 80% of customers, with opposite best arms: an uncapped learner
    # explores the small segment's arm less and lets it carry more than its share.
    rng = np.random.default_rng(0)
    n = 5_000
    small = rng.random(n) < 0.2
    mu = np.where(small[:, None], [0.30, 0.10, 0.05], [0.10, 0.30, 0.05])
    x = small[:, None].astype(np.float64)
    sim = Simulator(x, mu)

    def segment_of(context: Float) -> int:
        return int(context[0] > 0.5)

    uncapped = Capped(LinearThompson(3, 1, v=1.0, seed=1), segment_of, 2, cap=1e9, seed=1)
    capped = Capped(LinearThompson(3, 1, v=1.0, seed=1), segment_of, 2, cap=1.0, seed=1)
    sim.run(uncapped, 20_000, seed=3)
    sim.run(capped, 20_000, seed=3)
    worst_uncapped = max(uncapped.ratio(0), uncapped.ratio(1))
    worst_capped = max(capped.ratio(0), capped.ratio(1))
    assert worst_uncapped > 2.0
    assert capped.held > 0
    assert worst_capped < worst_uncapped
    assert worst_capped < 1.15
