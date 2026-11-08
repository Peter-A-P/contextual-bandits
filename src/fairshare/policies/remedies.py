"""Two remedies for the burden on a small segment, after the cap was rejected (2026-11-08).

The cap (``fairshare.policies.capped``) withheld exploration from a segment over its share
and made that segment's burden worse: on Hillstrom the burden comes from the learner knowing
the smallest segment too little, not from exploring it too much (docs/policies.md). Both
remedies here give the burdened segment more information instead.

- ``BySegment`` fits one copy of the inner policy per segment, so a small segment's model is
  not averaged in with the large ones. It needs no regret signal and could be deployed as is.
- ``Floor`` keeps one model and, while a segment is over ``trigger`` times its fair share,
  mixes a uniform share ``epsilon`` into that segment's distribution, so it is explored more
  rather than less. Like the cap it reads the simulator's regret, so it runs on the
  simulator only.

Both state the exact distribution they draw from, so every decision keeps its propensity.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from fairshare.ope.feedback import Float
from fairshare.policies.base import Decision, Policy, draw
from fairshare.policies.capped import Capped


def segment_seed(seed: int, segment: int) -> int:
    """A distinct, reproducible seed for each segment's copy of the policy."""
    return int(np.random.SeedSequence([seed, segment]).generate_state(1)[0])


class BySegment:
    """One independent copy of a policy per segment; each learns from its own customers."""

    def __init__(
        self,
        build: Callable[[int], Policy],
        segment_of: Callable[[Float], int],
        n_segments: int,
        *,
        seed: int,
    ) -> None:
        """``build(seed)`` makes one copy; segment k gets ``segment_seed(seed, k)``."""
        self.copies = [build(segment_seed(seed, k)) for k in range(n_segments)]
        self.n_actions = self.copies[0].n_actions
        self.segment_of = segment_of

    def act(self, context: Float) -> Decision:
        """The decision of this customer's segment's copy, with its propensity."""
        return self.copies[self.segment_of(context)].act(context)

    def update(self, context: Float, action: int, reward: float) -> None:
        """Only the customer's segment's copy learns from the round."""
        self.copies[self.segment_of(context)].update(context, action, reward)


class Floor(Capped):
    """``inner``, with a uniform share ``epsilon`` mixed in for a segment over ``trigger``."""

    def __init__(
        self,
        inner: Policy,
        segment_of: Callable[[Float], int],
        n_segments: int,
        *,
        trigger: float,
        epsilon: float,
        seed: int,
        warmup: int = 1_000,
    ) -> None:
        """``epsilon`` in (0, 1]; the running burden is kept as the cap keeps it."""
        if not 0.0 < epsilon <= 1.0:
            msg = f"epsilon must be in (0, 1], got {epsilon}"
            raise ValueError(msg)
        super().__init__(inner, segment_of, n_segments, cap=trigger, seed=seed, warmup=warmup)
        self.epsilon = epsilon

    def act(self, context: Float) -> Decision:
        """The inner distribution, mixed with uniform when this segment is over the trigger."""
        decision = self.inner.act(context)
        segment = self.segment_of(context)
        if self.rounds.sum() < self.warmup or self.ratio(segment) <= self.cap:
            return decision
        self.held += 1
        uniform = np.full(self.n_actions, 1.0 / self.n_actions)
        mixed = (1.0 - self.epsilon) * decision.probabilities + self.epsilon * uniform
        return draw(mixed, self._rng)
