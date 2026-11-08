"""The per-segment cap on the burden of exploration, as a wrapper around any policy.

The wrapper keeps each segment's running rounds and regret. When a customer's segment is
carrying more than ``cap`` times its fair share of the regret so far (its burden ratio,
``fairshare.eval.burden``), the wrapper does not let the inner policy explore on that
customer: it plays the action the inner policy currently thinks most likely to be best (the
mode of its stated distribution), with propensity one, or one over the tied actions. The
inner policy still learns from that round.

Running regret needs the expected reward of every action, which only the simulator knows, so
the simulator reports each round's regret to the wrapper (``observe_regret``) and the cap runs
on the simulator only. A deployed cap would need an estimate of regret instead, which
PLAN.md section 2.3 lists as deferred. Exploiting a segment less can leave it with a worse
message for good: the cost of the cap may move from the learning period to the long run,
which the final policy quality per segment measures.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from fairshare.ope.feedback import Float
from fairshare.policies.base import Decision, Policy, argmax_distribution, draw


class Capped:
    """``inner``, except on a customer whose segment is over ``cap`` times its fair share."""

    def __init__(
        self,
        inner: Policy,
        segment_of: Callable[[Float], int],
        n_segments: int,
        *,
        cap: float,
        seed: int,
        warmup: int = 1_000,
    ) -> None:
        """Wrap ``inner``; ``warmup`` rounds pass before the cap applies (ratios are noise)."""
        if cap < 1.0:
            msg = f"a cap below 1.0 cannot hold for every segment at once, got {cap}"
            raise ValueError(msg)
        self.inner = inner
        self.n_actions = inner.n_actions
        self.segment_of = segment_of
        self.cap = cap
        self.warmup = warmup
        self.rounds = np.zeros(n_segments)
        self.regret = np.zeros(n_segments)
        self.held = 0
        self._rng = np.random.default_rng(seed)

    def ratio(self, segment: int) -> float:
        """The segment's burden ratio so far; 1.0 before there is regret to share."""
        total_rounds = self.rounds.sum()
        total_regret = self.regret.sum()
        if total_regret <= 0 or self.rounds[segment] == 0:
            return 1.0
        regret_share = self.regret[segment] / total_regret
        return float(regret_share / (self.rounds[segment] / total_rounds))

    def act(self, context: Float) -> Decision:
        """The inner policy's decision, or its mode when this segment is over the cap."""
        decision = self.inner.act(context)
        segment = self.segment_of(context)
        if self.rounds.sum() < self.warmup or self.ratio(segment) <= self.cap:
            return decision
        self.held += 1
        return draw(argmax_distribution(decision.probabilities), self._rng)

    def update(self, context: Float, action: int, reward: float) -> None:
        """The inner policy learns from every round, held or not."""
        self.inner.update(context, action, reward)

    def observe_regret(self, context: Float, regret: float) -> None:
        """The simulator's report of this round's regret."""
        segment = self.segment_of(context)
        self.rounds[segment] += 1
        self.regret[segment] += regret
