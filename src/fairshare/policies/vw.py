"""Vowpal Wabbit's ``--cb_explore_adf``: the industrial baseline, through its Python bindings.

Each round is one multiline example: a shared line with the context's features, then one
line per action naming it. VW returns a probability mass function over the actions; it is
renormalised in double precision (VW computes it in single) and the action is drawn from it
by ``base.draw``, so the propensity logged is exactly the probability the action was drawn
with. The learning label is VW's cost, the negative of the reward, with that propensity.

Reported runs call it in a Linux container on the rented machine (PLAN.md section 2.2); the
bindings also import on Windows, which is where the tests run.
"""

from __future__ import annotations

import numpy as np
import vowpalwabbit

from fairshare.ope.feedback import Float
from fairshare.policies.base import Decision, draw


class VowpalWabbit:
    """A ``--cb_explore_adf`` learner with the exploration named in ``explore``."""

    def __init__(
        self,
        n_actions: int,
        n_features: int,
        *,
        seed: int,
        explore: str = "--epsilon 0.05",
        extra: str = "",
    ) -> None:
        """A VW workspace; ``explore`` is VW's own exploration flags, for example squarecb."""
        self.n_actions = n_actions
        self.n_features = n_features
        # -q sa crosses the context with the action, so the learner can be contextual at all.
        flags = f"--cb_explore_adf -q sa {explore} --random_seed {seed} --quiet {extra}"
        self.args = flags.strip()
        self._vw = vowpalwabbit.Workspace(self.args)
        self._rng = np.random.default_rng(seed)
        self._last = np.full(n_actions, 1.0 / n_actions)

    def _lines(self, context: Float, label: tuple[int, float, float] | None) -> list[str]:
        x = np.asarray(context, dtype=np.float64).ravel()
        shared = "shared |s " + " ".join(f"f{i}:{v:.6g}" for i, v in enumerate(x))
        lines = [shared]
        for a in range(self.n_actions):
            prefix = ""
            if label is not None and label[0] == a:
                prefix = f"0:{label[1]:.6g}:{label[2]:.6g} "
            lines.append(f"{prefix}|a action{a}")
        return lines

    def act(self, context: Float) -> Decision:
        """Ask VW for its distribution and draw from it."""
        pmf = np.asarray(self._vw.predict(self._lines(context, None)), dtype=np.float64)
        if pmf.shape != (self.n_actions,) or pmf.min() < 0 or pmf.sum() <= 0:
            msg = f"VW returned an unusable distribution: {pmf}"
            raise RuntimeError(msg)
        self._last = pmf / pmf.sum()
        return draw(self._last, self._rng)

    def update(self, context: Float, action: int, reward: float) -> None:
        """Learn from the reward as a cost, with the probability the action was drawn with."""
        p = float(self._last[action])
        self._vw.learn(self._lines(context, (action, -reward, p)))

    def finish(self) -> None:
        """Release the workspace."""
        self._vw.finish()
