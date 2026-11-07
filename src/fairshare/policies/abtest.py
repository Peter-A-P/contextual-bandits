"""The incumbent: a fixed test, uniform over the arms, sized for power, then commit.

The test runs ``n_per_arm * n_actions`` rounds uniformly at random (propensity ``1 / K``),
then plays the arm with the highest observed mean for everyone, for ever (propensity one).
The size comes from :func:`sample_size_per_arm`, the usual two-proportion formula; the caller
names the two rates it is sized to tell apart, which on Hillstrom are the best two arms'
observed visit rates (docs/policies.md).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm

from fairshare.ope.feedback import Float
from fairshare.policies.base import Decision, draw


def sample_size_per_arm(
    p1: float, p2: float, *, alpha: float = 0.05, power: float = 0.8
) -> int:
    """Rows per arm for a two-sided test of ``p1 == p2`` at ``alpha`` with ``power``.

    ``n = (z_a * sqrt(2 pbar (1 - pbar)) + z_b * sqrt(p1 q1 + p2 q2))^2 / (p1 - p2)^2``,
    rounded up, with ``z_a`` the two-sided critical value and ``z_b`` the power quantile.
    """
    if p1 == p2:
        msg = "the two rates must differ for a test to have power"
        raise ValueError(msg)
    z_a = float(norm.ppf(1.0 - alpha / 2.0))
    z_b = float(norm.ppf(power))
    pbar = (p1 + p2) / 2.0
    top = z_a * math.sqrt(2.0 * pbar * (1.0 - pbar)) + z_b * math.sqrt(
        p1 * (1.0 - p1) + p2 * (1.0 - p2)
    )
    return math.ceil(top**2 / (p1 - p2) ** 2)


class FixedTest:
    """Uniform for ``n_per_arm * n_actions`` rounds, then the best observed arm."""

    def __init__(self, n_actions: int, *, n_per_arm: int, seed: int) -> None:
        """A fixed test of ``n_per_arm`` expected rows per arm."""
        if n_per_arm < 1:
            msg = f"n_per_arm must be positive, got {n_per_arm}"
            raise ValueError(msg)
        self.n_actions = n_actions
        self.test_rounds = n_per_arm * n_actions
        self.rounds = 0
        self.sums = np.zeros(n_actions)
        self.counts = np.zeros(n_actions)
        self.committed: int | None = None
        self._rng = np.random.default_rng(seed)

    def act(self, context: Float) -> Decision:
        """Uniform while testing; the committed arm afterwards."""
        if self.committed is None and self.rounds >= self.test_rounds:
            means = np.where(self.counts > 0, self.sums / np.maximum(self.counts, 1), -np.inf)
            self.committed = int(np.argmax(means))
        if self.committed is None:
            return draw(np.full(self.n_actions, 1.0 / self.n_actions), self._rng)
        p = np.zeros(self.n_actions)
        p[self.committed] = 1.0
        return draw(p, self._rng)

    def update(self, context: Float, action: int, reward: float) -> None:
        """Count the reward while the test runs; nothing is learned after commitment.

        Rounds are counted here rather than in ``act``, so under replay the test lasts the
        stated number of rounds that were actually played.
        """
        self.rounds += 1
        if self.committed is None:
            self.sums[action] += reward
            self.counts[action] += 1.0
