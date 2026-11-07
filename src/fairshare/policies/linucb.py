"""LinUCB (disjoint): the action with the highest upper confidence bound, Li et al. 2010."""

from __future__ import annotations

import numpy as np

from fairshare.ope.feedback import Float
from fairshare.policies.base import Decision, argmax_distribution, draw
from fairshare.policies.linear import RidgeArms


class LinUCB:
    """The highest ``mean + alpha * sqrt(x^T A^-1 x)``, ties broken uniformly.

    Deterministic apart from ties, so its propensity is one (or one over the ties). It is
    the policy whose own log is least evaluable afterwards, which docs/policies.md says.
    """

    def __init__(
        self, n_actions: int, n_features: int, *, alpha: float, seed: int, ridge: float = 1.0
    ) -> None:
        """A LinUCB policy with exploration width ``alpha`` (non-negative)."""
        if alpha < 0:
            msg = f"alpha must be non-negative, got {alpha}"
            raise ValueError(msg)
        self.n_actions = n_actions
        self.alpha = alpha
        self.model = RidgeArms(n_actions, n_features, ridge)
        self._rng = np.random.default_rng(seed)

    def act(self, context: Float) -> Decision:
        """Choose the highest upper bound."""
        x = self.model.features(context)
        ucb = self.model.mean(x) + self.alpha * np.sqrt(self.model.variance(x))
        return draw(argmax_distribution(ucb), self._rng)

    def update(self, context: Float, action: int, reward: float) -> None:
        """Update the chosen action's ridge model."""
        self.model.update(self.model.features(context), action, reward)
