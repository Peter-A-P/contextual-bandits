"""Replay on a toy log with a known answer: the value, the share kept, and what it refuses."""

import numpy as np
import pytest

from fairshare.env.replay import NotUniformError, replay
from fairshare.ope.feedback import Float
from fairshare.policies.base import Decision
from fairshare.policies.thompson import BernoulliThompson
from fairshare.policies.uniform import Uniform

K = 3
#: Click rate of each action in each of two context types.
MEANS = np.array([[0.1, 0.5, 0.3], [0.6, 0.2, 0.4]])


class Fixed:
    """Action 1 for context type 0, action 0 for type 1: true value 0.5 * 0.5 + 0.5 * 0.6."""

    n_actions = K

    def __init__(self) -> None:
        self.updates = 0

    def act(self, context: Float) -> Decision:
        a = 1 if context[0] == 0 else 0
        p = np.zeros(K)
        p[a] = 1.0
        return Decision(a, 1.0, p)

    def update(self, context: Float, action: int, reward: float) -> None:
        self.updates += 1


def _log(n: int, seed: int) -> tuple[Float, np.ndarray, Float, Float]:
    rng = np.random.default_rng(seed)
    kind = rng.integers(0, 2, size=n)
    actions = rng.integers(0, K, size=n)
    rewards = (rng.random(n) < MEANS[kind, actions]).astype(np.float64)
    return kind[:, None].astype(np.float64), actions, rewards, np.full(n, 1.0 / K)


def test_replay_recovers_a_known_policy_value_and_keeps_a_third():
    contexts, actions, rewards, pscores = _log(60_000, seed=1)
    policy = Fixed()
    out = replay(policy, contexts, actions, rewards, pscores)
    assert out.kept_share == pytest.approx(1 / K, abs=0.01)
    se = np.sqrt(0.55 * 0.45 / out.kept)
    assert abs(out.value - 0.55) < 3 * se
    assert policy.updates == out.kept


def test_a_policy_learns_only_from_the_rows_it_kept():
    contexts, actions, rewards, pscores = _log(3_000, seed=2)
    policy = BernoulliThompson(K, seed=0)
    out = replay(policy, contexts, actions, rewards, pscores)
    assert (policy.alpha + policy.beta - 2.0).sum() == pytest.approx(out.kept)
    assert out.propensities.min() > 0


def test_a_log_that_was_not_uniform_is_refused():
    contexts, actions, rewards, pscores = _log(100, seed=3)
    pscores[0] = 0.5
    with pytest.raises(NotUniformError):
        replay(Uniform(K, seed=0), contexts, actions, rewards, pscores)


def test_max_kept_stops_the_replay():
    contexts, actions, rewards, pscores = _log(10_000, seed=4)
    out = replay(Uniform(K, seed=0), contexts, actions, rewards, pscores, max_kept=50)
    assert out.kept == 50
    assert out.n_rows < 10_000
