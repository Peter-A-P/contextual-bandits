"""Uniform random: the incumbent that learns nothing and explores everyone equally."""

from __future__ import annotations

import numpy as np

from fairshare.ope.feedback import Float
from fairshare.policies.base import Decision, draw


class Uniform:
    """Every action with probability ``1 / n_actions``, whatever the context."""

    def __init__(self, n_actions: int, seed: int) -> None:
        """A uniform policy over ``n_actions``, drawing from its own seeded generator."""
        self.n_actions = n_actions
        self._rng = np.random.default_rng(seed)
        self._p = np.full(n_actions, 1.0 / n_actions)

    def act(self, context: Float) -> Decision:
        """Draw uniformly."""
        return draw(self._p, self._rng)

    def update(self, context: Float, action: int, reward: float) -> None:
        """Nothing to learn."""
