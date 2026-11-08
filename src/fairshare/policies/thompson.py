"""Thompson sampling: Bernoulli (Beta posteriors) and linear (Gaussian posteriors).

Each decision takes ``n_draws`` posterior draws, states how often each action wins across
them, and samples the action from that distribution (``base.py`` says why that makes the
propensity exact). With a single draw this would be textbook Thompson sampling, whose
propensity has no closed form; ``n_draws`` is therefore at least 100.
"""

from __future__ import annotations

import numpy as np

from fairshare.ope.feedback import Float
from fairshare.policies.base import Decision, draw, sampled_argmax_distribution
from fairshare.policies.linear import RidgeArms

MIN_DRAWS = 100


def check_draws(n_draws: int) -> None:
    """Refuse fewer posterior draws than a stated propensity needs."""
    if n_draws < MIN_DRAWS:
        msg = f"n_draws must be at least {MIN_DRAWS} to state a propensity, got {n_draws}"
        raise ValueError(msg)


class BernoulliThompson:
    """Context-free Thompson sampling with a Beta(alpha, beta) prior per action."""

    def __init__(
        self,
        n_actions: int,
        *,
        seed: int,
        n_draws: int = 256,
        prior: tuple[float, float] = (1.0, 1.0),
    ) -> None:
        """Beta posteriors over each action's success rate."""
        check_draws(n_draws)
        self.n_actions = n_actions
        self.n_draws = n_draws
        self.alpha = np.full(n_actions, prior[0])
        self.beta = np.full(n_actions, prior[1])
        self._rng = np.random.default_rng(seed)

    def act(self, context: Float) -> Decision:
        """Draw from the posteriors; ignores the context."""
        samples = self._rng.beta(self.alpha, self.beta, size=(self.n_draws, self.n_actions))
        return draw(sampled_argmax_distribution(samples), self._rng)

    def update(self, context: Float, action: int, reward: float) -> None:
        """Count a success or a failure; a reward in [0, 1] counts fractionally."""
        if not 0.0 <= reward <= 1.0:
            msg = f"Bernoulli Thompson sampling needs a reward in [0, 1], got {reward}"
            raise ValueError(msg)
        self.alpha[action] += reward
        self.beta[action] += 1.0 - reward


class LinearThompson:
    """Linear Thompson sampling: each action's score at ``x`` drawn from its posterior.

    The posterior of action k's weights is ``N(A_k^-1 b_k, v^2 A_k^-1)``, so its score at
    ``x`` is normal with mean ``x^T A_k^-1 b_k`` and variance ``v^2 x^T A_k^-1 x``. The draws
    come from those one-dimensional normals directly, which is exact and cheap.
    """

    def __init__(
        self,
        n_actions: int,
        n_features: int,
        *,
        v: float,
        seed: int,
        n_draws: int = 256,
        ridge: float = 1.0,
    ) -> None:
        """A linear Thompson policy with posterior scale ``v`` (positive)."""
        check_draws(n_draws)
        if v <= 0:
            msg = f"v must be positive, got {v}"
            raise ValueError(msg)
        self.n_actions = n_actions
        self.v = v
        self.n_draws = n_draws
        self.model = RidgeArms(n_actions, n_features, ridge)
        self._rng = np.random.default_rng(seed)

    def act(self, context: Float) -> Decision:
        """Draw each action's score from its posterior and state how often each wins."""
        x = self.model.features(context)
        mean = self.model.mean(x)
        sd = self.v * np.sqrt(self.model.variance(x))
        samples = mean + sd * self._rng.standard_normal((self.n_draws, self.n_actions))
        return draw(sampled_argmax_distribution(samples), self._rng)

    def update(self, context: Float, action: int, reward: float) -> None:
        """Update the chosen action's posterior."""
        self.model.update(self.model.features(context), action, reward)
