"""Policies built to notice that the world has changed (PLAN.md section 2.5).

- ``DiscountedThompson``: Bernoulli Thompson sampling whose counts decay by ``gamma`` every
  round, so old evidence fades (Raj and Kalyani 2017).
- ``SlidingWindowUCB``: UCB on the last ``window`` rounds only (Garivier and Moulines 2011).
- ``ChangeDetectThompson``: Bernoulli Thompson sampling that restarts its posteriors when a
  two-sided Page-Hinkley test on the played arm's rewards fires (Hinkley 1971); each restart
  is logged, which is how its false alarms in the quiet period are counted.

All three are context-free; the shift runs give one copy to each zip code type
(``remedies.BySegment``), so a swap in one segment is seen by that segment's copy. Each states
the distribution it draws from: the Thompson ones by Monte Carlo over ``n_draws`` posterior
draws as ``thompson.py`` does, the UCB one as uniform over its tied best scores.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from fairshare.ope.feedback import Float
from fairshare.policies.base import (
    Decision,
    argmax_distribution,
    draw,
    sampled_argmax_distribution,
)
from fairshare.policies.thompson import BernoulliThompson, check_draws


class DiscountedThompson:
    """Beta posteriors whose successes and failures decay by ``gamma`` each round."""

    def __init__(self, n_actions: int, *, gamma: float, seed: int, n_draws: int = 256) -> None:
        """``gamma`` in (0, 1]; 1 is stationary Thompson sampling with a Beta(1, 1) prior."""
        check_draws(n_draws)
        if not 0.0 < gamma <= 1.0:
            msg = f"gamma must be in (0, 1], got {gamma}"
            raise ValueError(msg)
        self.n_actions = n_actions
        self.gamma = gamma
        self.n_draws = n_draws
        self.wins = np.zeros(n_actions)
        self.losses = np.zeros(n_actions)
        self._rng = np.random.default_rng(seed)

    def act(self, context: Float) -> Decision:
        """Draw from Beta(1 + wins, 1 + losses); ignores the context."""
        samples = self._rng.beta(
            1.0 + self.wins, 1.0 + self.losses, size=(self.n_draws, self.n_actions)
        )
        return draw(sampled_argmax_distribution(samples), self._rng)

    def update(self, context: Float, action: int, reward: float) -> None:
        """Decay every count, then count this round."""
        self.wins *= self.gamma
        self.losses *= self.gamma
        self.wins[action] += reward
        self.losses[action] += 1.0 - reward


class SlidingWindowUCB:
    """UCB over the last ``window`` rounds; an arm unplayed in the window is tried first."""

    def __init__(self, n_actions: int, *, window: int, c: float, seed: int) -> None:
        """``window`` rounds of memory and exploration constant ``c`` (both positive)."""
        if window < 1 or c <= 0:
            msg = f"window must be at least 1 and c positive, got {window} and {c}"
            raise ValueError(msg)
        self.n_actions = n_actions
        self.window = window
        self.c = c
        self.memory: deque[tuple[int, float]] = deque()
        self.counts = np.zeros(n_actions)
        self.sums = np.zeros(n_actions)
        self._rng = np.random.default_rng(seed)

    def act(self, context: Float) -> Decision:
        """The highest window mean plus bonus, ties broken uniformly."""
        n = len(self.memory)
        scores = np.full(self.n_actions, np.inf)
        seen = self.counts > 0
        mean = self.sums[seen] / self.counts[seen]
        scores[seen] = mean + self.c * np.sqrt(np.log(max(n, 2)) / self.counts[seen])
        return draw(argmax_distribution(scores), self._rng)

    def update(self, context: Float, action: int, reward: float) -> None:
        """Add this round; forget the round that falls out of the window."""
        self.memory.append((action, reward))
        self.counts[action] += 1
        self.sums[action] += reward
        if len(self.memory) > self.window:
            old_action, old_reward = self.memory.popleft()
            self.counts[old_action] -= 1
            self.sums[old_action] -= old_reward


class PageHinkley:
    """Two-sided Page-Hinkley test on a stream of rewards.

    It fires when the mean moves by more than ``delta`` for long enough that the cumulative
    deviation passes ``threshold``.
    """

    def __init__(self, *, delta: float, threshold: float, min_samples: int = 30) -> None:
        """Tolerance ``delta``, alarm ``threshold``; no alarm before ``min_samples``."""
        self.delta = delta
        self.threshold = threshold
        self.min_samples = min_samples
        self.reset()

    def reset(self) -> None:
        """Forget the stream."""
        self.n = 0
        self.mean = 0.0
        self.up = 0.0
        self.up_min = 0.0
        self.down = 0.0
        self.down_max = 0.0

    def add(self, value: float) -> bool:
        """Add one value; True when the test fires."""
        self.n += 1
        self.mean += (value - self.mean) / self.n
        self.up += value - self.mean - self.delta
        self.up_min = min(self.up_min, self.up)
        self.down += value - self.mean + self.delta
        self.down_max = max(self.down_max, self.down)
        if self.n < self.min_samples:
            return False
        return (self.up - self.up_min > self.threshold) or (
            self.down_max - self.down > self.threshold
        )


class ChangeDetectThompson:
    """Bernoulli Thompson sampling that restarts when a Page-Hinkley test fires on any arm."""

    def __init__(
        self,
        n_actions: int,
        *,
        delta: float,
        threshold: float,
        seed: int,
        n_draws: int = 256,
    ) -> None:
        """One Page-Hinkley test per arm, on the rewards of the rounds that arm was played."""
        self.n_actions = n_actions
        self.seed = seed
        self.n_draws = n_draws
        self.inner = BernoulliThompson(n_actions, seed=seed, n_draws=n_draws)
        self.tests = [PageHinkley(delta=delta, threshold=threshold) for _ in range(n_actions)]
        self.rounds = 0
        self.alarms: list[int] = []

    def act(self, context: Float) -> Decision:
        """The current posterior's decision."""
        return self.inner.act(context)

    def update(self, context: Float, action: int, reward: float) -> None:
        """Learn; on an alarm, log the round and restart every posterior and test."""
        self.rounds += 1
        self.inner.update(context, action, reward)
        if self.tests[action].add(reward):
            self.alarms.append(self.rounds)
            # The posterior restarts from the prior; its random stream carries on, so a
            # restart does not replay the draws of the start of the run.
            self.inner.alpha[:] = 1.0
            self.inner.beta[:] = 1.0
            for test in self.tests:
                test.reset()
