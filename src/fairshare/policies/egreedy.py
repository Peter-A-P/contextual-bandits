"""Epsilon-greedy over per-action ridge estimates."""

from __future__ import annotations

import numpy as np

from fairshare.ope.feedback import Float
from fairshare.policies.base import Decision, argmax_distribution, draw
from fairshare.policies.linear import RidgeArms


class EpsilonGreedy:
    """The best current estimate with probability ``1 - epsilon``, uniform otherwise.

    The stated distribution is ``1 - epsilon`` spread over the actions tied for the best
    estimate plus ``epsilon / n_actions`` on every action, so every action keeps at least
    ``epsilon / n_actions`` and every propensity is exact.
    """

    def __init__(
        self, n_actions: int, n_features: int, *, epsilon: float, seed: int, ridge: float = 1.0
    ) -> None:
        """An epsilon-greedy policy; ``epsilon`` in (0, 1]."""
        if not 0.0 < epsilon <= 1.0:
            msg = f"epsilon must be in (0, 1], got {epsilon}"
            raise ValueError(msg)
        self.n_actions = n_actions
        self.epsilon = epsilon
        self.model = RidgeArms(n_actions, n_features, ridge)
        self._rng = np.random.default_rng(seed)

    def act(self, context: Float) -> Decision:
        """Exploit with probability ``1 - epsilon``."""
        greedy = argmax_distribution(self.model.mean(self.model.features(context)))
        p = (1.0 - self.epsilon) * greedy + self.epsilon / self.n_actions
        return draw(p, self._rng)

    def update(self, context: Float, action: int, reward: float) -> None:
        """Update the chosen action's ridge model."""
        self.model.update(self.model.features(context), action, reward)
