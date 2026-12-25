"""The non-stationary policies: each forgets, and each still states its propensities."""

import numpy as np
import pytest

from fairshare.policies.base import Policy
from fairshare.policies.nonstationary import (
    ChangeDetectThompson,
    DiscountedThompson,
    PageHinkley,
    SlidingWindowUCB,
)
from fairshare.policies.thompson import BernoulliThompson

X = np.zeros(1)


def _switching_run(
    policy: Policy, n: int = 6_000, switch: int = 3_000, seed: int = 0
) -> np.ndarray:
    """Arm 0 pays 0.6 then 0.1; arm 1 pays 0.3. Return the last 1,000 actions."""
    rng = np.random.default_rng(seed)
    actions = []
    for t in range(n):
        d = policy.act(X)
        assert d.propensity == pytest.approx(d.probabilities[d.action])
        assert d.probabilities.sum() == pytest.approx(1.0)
        rate = (0.6 if t < switch else 0.1) if d.action == 0 else 0.3
        policy.update(X, d.action, float(rng.random() < rate))
        actions.append(d.action)
    return np.array(actions[-1_000:])


def test_discounting_lets_the_policy_leave_an_arm_that_stopped_paying():
    stationary = _switching_run(BernoulliThompson(2, seed=1))
    discounted = _switching_run(DiscountedThompson(2, gamma=0.99, seed=1))
    assert (discounted == 1).mean() > 0.8
    assert (discounted == 1).mean() > (stationary == 1).mean()


def test_gamma_of_one_is_stationary_and_bad_gammas_are_refused():
    with pytest.raises(ValueError, match="gamma"):
        DiscountedThompson(2, gamma=0.0, seed=0)
    policy = DiscountedThompson(2, gamma=1.0, seed=0)
    policy.update(X, 0, 1.0)
    policy.update(X, 0, 0.0)
    assert policy.wins.tolist() == [1.0, 0.0]
    assert policy.losses.tolist() == [1.0, 0.0]


def test_the_sliding_window_forgets_and_tries_unplayed_arms_first():
    policy = SlidingWindowUCB(3, window=2, c=1.0, seed=0)
    first = policy.act(X)
    assert first.probabilities.tolist() == pytest.approx([1 / 3] * 3)
    for a in (0, 1, 2):
        policy.update(X, a, 1.0)
    assert policy.counts.tolist() == [0.0, 1.0, 1.0]
    assert policy.act(X).action == 0
    assert (_switching_run(SlidingWindowUCB(2, window=500, c=0.5, seed=1)) == 1).mean() > 0.7


def test_page_hinkley_fires_on_a_drop_and_not_on_a_steady_stream():
    rng = np.random.default_rng(0)
    steady = PageHinkley(delta=0.05, threshold=20.0)
    assert not any(steady.add(float(rng.random() < 0.3)) for _ in range(5_000))
    drop = PageHinkley(delta=0.05, threshold=20.0)
    for _ in range(1_000):
        drop.add(float(rng.random() < 0.6))
    assert any(drop.add(float(rng.random() < 0.1)) for _ in range(1_000))


def test_the_detector_restarts_after_the_switch_and_logs_when():
    policy = ChangeDetectThompson(2, delta=0.05, threshold=20.0, seed=1)
    late = _switching_run(policy)
    assert policy.alarms
    assert any(a > 3_000 for a in policy.alarms)
    assert (late == 1).mean() > 0.8
