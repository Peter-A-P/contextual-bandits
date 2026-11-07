"""The one interface every policy implements: act with a propensity, then learn.

A policy states the whole distribution it draws its action from, and the action is drawn
from exactly that distribution, so the propensity it logs is the true probability of the
choice it made. A policy whose natural form has no closed-form distribution (Thompson
sampling) states the Monte Carlo distribution of its own posterior draws and then samples
from it: that is a different, fully specified randomised policy, and its propensities are
exact rather than estimated (docs/policies.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from fairshare.ope.feedback import Float

#: Probabilities must sum to one within this tolerance.
TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class Decision:
    """One decision and the distribution it was drawn from.

    Attributes:
        action: The chosen action.
        propensity: The probability the policy gave that action; always in (0, 1].
        probabilities: The full distribution over actions, summing to one.
    """

    action: int
    propensity: float
    probabilities: Float


@runtime_checkable
class Policy(Protocol):
    """``act(context) -> Decision`` and ``update(context, action, reward)``."""

    n_actions: int

    def act(self, context: Float) -> Decision:
        """Choose an action for one context and state its probability."""
        ...

    def update(self, context: Float, action: int, reward: float) -> None:
        """Learn from the reward of an action this policy took."""
        ...


def draw(probabilities: Float, rng: np.random.Generator) -> Decision:
    """Draw an action from ``probabilities`` and return it with its propensity."""
    p = np.asarray(probabilities, dtype=np.float64)
    total = float(p.sum())
    if p.ndim != 1 or (p < 0).any() or abs(total - 1.0) > TOLERANCE:
        msg = f"not a distribution over actions: sum {total!r}, shape {p.shape}"
        raise ValueError(msg)
    action = int(rng.choice(p.size, p=p / total))
    return Decision(action=action, propensity=float(p[action]), probabilities=p)


def argmax_distribution(scores: Float) -> Float:
    """Uniform over the actions tied for the highest score; zero elsewhere."""
    best = scores == scores.max()
    return np.asarray(best / best.sum(), dtype=np.float64)


def sampled_argmax_distribution(samples: Float) -> Float:
    """How often each action wins across posterior draws of shape (n_draws, n_actions)."""
    winners = np.argmax(samples, axis=1)
    counts = np.bincount(winners, minlength=samples.shape[1]).astype(np.float64)
    return counts / counts.sum()
