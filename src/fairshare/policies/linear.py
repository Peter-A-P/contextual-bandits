"""Per-action ridge regression with a rank-one inverse update, shared by the linear policies.

Each action keeps its own ``A = lambda I + sum x x'`` and ``b = sum r x``. ``A`` is held as
its inverse and updated by Sherman-Morrison, so an update costs ``O(d^2)`` and no solve is
ever needed. The context gets a constant feature appended, so each action has its own
intercept.
"""

from __future__ import annotations

import numpy as np

from fairshare.ope.feedback import Float


class RidgeArms:
    """Ridge estimates of the expected reward of each action, one model per action."""

    def __init__(self, n_actions: int, n_features: int, ridge: float = 1.0) -> None:
        """Start every action at the prior: weights zero, covariance ``I / ridge``."""
        if ridge <= 0:
            msg = f"ridge must be positive, got {ridge}"
            raise ValueError(msg)
        d = n_features + 1
        self.n_actions = n_actions
        self.n_features = n_features
        self.a_inv = np.repeat((np.eye(d) / ridge)[None], n_actions, axis=0)
        self.b = np.zeros((n_actions, d))

    def features(self, context: Float) -> Float:
        """The context with the intercept feature appended."""
        x = np.asarray(context, dtype=np.float64).ravel()
        if x.size != self.n_features:
            msg = f"context has {x.size} features, the model {self.n_features}"
            raise ValueError(msg)
        return np.append(x, 1.0)

    def mean(self, x: Float) -> Float:
        """Each action's ridge estimate at ``x``."""
        theta = np.einsum("kij,kj->ki", self.a_inv, self.b)
        return np.asarray(theta @ x)

    def variance(self, x: Float) -> Float:
        """Each action's ``x^T A^-1 x``: the width of what is not yet known at ``x``."""
        return np.asarray(np.einsum("i,kij,j->k", x, self.a_inv, x))

    def update(self, x: Float, action: int, reward: float) -> None:
        """Add one observation to the model of ``action``."""
        a_inv = self.a_inv[action]
        ax = a_inv @ x
        self.a_inv[action] = a_inv - np.outer(ax, ax) / (1.0 + x @ ax)
        self.b[action] += reward * x
