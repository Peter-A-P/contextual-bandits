"""Rejection-sampling replay on a uniform log (Li, Chu, Langford and Wang, 2011).

The policy sees the logged rows in order. On each row it chooses; when its choice agrees with
the logged action, the logged reward is its reward and it learns from it, and otherwise the
row is discarded and the policy learns nothing. Because the logging was uniform, the kept
rows are an unbiased sample of what the policy would have met, so the mean kept reward is an
unbiased estimate of its per-round reward over a run of that many kept rounds. About one
row in K is kept.

The method needs uniform logging, so a log whose propensities are not all ``1 / K`` is
refused rather than replayed with a bias nobody would see.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fairshare.ope.feedback import Float, Int
from fairshare.policies.base import Policy


class NotUniformError(ValueError):
    """The log was not uniformly randomised, so rejection sampling would be biased."""


@dataclass(frozen=True, slots=True)
class ReplayResult:
    """What a replay kept.

    Attributes:
        rows: Indices of the kept rows, in the order they were kept.
        rewards: The logged reward on each kept row.
        propensities: The policy's propensity of its choice on each kept row.
        n_rows: Rows offered.
    """

    rows: Int
    rewards: Float
    propensities: Float
    n_rows: int

    @property
    def kept(self) -> int:
        """Rows kept."""
        return int(self.rows.size)

    @property
    def kept_share(self) -> float:
        """Share of offered rows kept; about ``1 / K``."""
        return self.kept / self.n_rows

    @property
    def value(self) -> float:
        """Mean reward over the kept rounds."""
        return float(self.rewards.mean()) if self.kept else float("nan")


def replay(
    policy: Policy,
    contexts: Float,
    actions: Int,
    rewards: Float,
    pscores: Float,
    *,
    max_kept: int | None = None,
) -> ReplayResult:
    """Replay ``policy`` on a uniform log.

    Args:
        policy: Any policy; it is updated in place on the kept rows.
        contexts: Shape (n_rows, n_features).
        actions: The logged actions, in ``range(policy.n_actions)``.
        rewards: The logged rewards.
        pscores: The logging propensities; every one must be ``1 / policy.n_actions``.
        max_kept: Stop once this many rows have been kept.

    Returns:
        The kept rows, their rewards and the policy's propensities on them.
    """
    n = actions.shape[0]
    if contexts.shape[0] != n or rewards.shape[0] != n or pscores.shape[0] != n:
        msg = "contexts, actions, rewards and pscores must have one row each per decision"
        raise ValueError(msg)
    expected = 1.0 / policy.n_actions
    if not np.allclose(pscores, expected, rtol=0.0, atol=1e-9):
        msg = (
            f"replay needs uniform logging at 1/{policy.n_actions}; propensities range "
            f"{float(pscores.min())} to {float(pscores.max())}"
        )
        raise NotUniformError(msg)
    kept_rows: list[int] = []
    kept_props: list[float] = []
    for i in range(n):
        decision = policy.act(contexts[i])
        if decision.action != actions[i]:
            continue
        policy.update(contexts[i], decision.action, float(rewards[i]))
        kept_rows.append(i)
        kept_props.append(decision.propensity)
        if max_kept is not None and len(kept_rows) >= max_kept:
            n = i + 1
            break
    rows = np.asarray(kept_rows, dtype=np.int64)
    return ReplayResult(
        rows=rows,
        rewards=rewards[rows].astype(np.float64),
        propensities=np.asarray(kept_props, dtype=np.float64),
        n_rows=n,
    )
