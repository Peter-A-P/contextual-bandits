"""The shape every estimator reads: one logged decision per row, with its propensity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Float = NDArray[np.float64]
Int = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class LoggedFeedback:
    """A log of decisions and the target policy's probabilities on the same rows.

    Positions (Open Bandit Dataset slots) are folded in before this point: ``target`` is the
    target policy's distribution over actions at the row's context and position, so the
    estimators never see a position and work unchanged on a single-slot log.

    Attributes:
        action: The logged action of each row, in ``range(n_actions)``.
        reward: The observed reward of each row.
        pscore: The logging policy's probability of the logged action, in (0, 1].
        target: Shape (n_rows, n_actions); the target policy's distribution on each row.
    """

    action: Int
    reward: Float
    pscore: Float
    target: Float

    def __post_init__(self) -> None:
        """Refuse a log that cannot be evaluated: every decision needs its propensity."""
        n = self.action.shape[0]
        if not (self.reward.shape == self.pscore.shape == (n,)):
            msg = "action, reward and pscore must be one-dimensional and the same length"
            raise ValueError(msg)
        if self.target.ndim != 2 or self.target.shape[0] != n:
            msg = "target must have shape (n_rows, n_actions)"
            raise ValueError(msg)
        if not np.all((self.pscore > 0) & (self.pscore <= 1)):
            msg = "every logged decision needs a propensity in (0, 1]"
            raise ValueError(msg)
        if np.any(self.action < 0) or np.any(self.action >= self.target.shape[1]):
            msg = "logged actions must index the target's action axis"
            raise ValueError(msg)

    @property
    def n_rows(self) -> int:
        """Number of logged decisions."""
        return int(self.action.shape[0])

    @property
    def n_actions(self) -> int:
        """Number of actions the target distributes over."""
        return int(self.target.shape[1])

    @property
    def target_of_logged(self) -> Float:
        """The target policy's probability of the action that was logged, per row."""
        return self.target[np.arange(self.n_rows), self.action]

    @property
    def weight(self) -> Float:
        """The importance weight of each row: target over logging probability."""
        return self.target_of_logged / self.pscore
