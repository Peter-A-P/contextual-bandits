"""The seven off-policy estimators, written here and checked against a closed form.

Each estimator is a function of per-row quantities and a vector of row counts. With every
count one, it is the usual estimate; with counts drawn by resampling rows, it is one
bootstrap replicate. That keeps the bootstrap a weighted sum over arrays computed once,
which is what makes a thousand replicates over 1.4 million rows affordable.

Notation, per row ``i`` with logged action ``a_i``: ``w_i`` the importance weight
``pi(a_i|x_i) / pscore_i``; ``r_i`` the reward; ``qhat(x_i, a)`` a reward model's estimate;
``dm_i = sum_a pi(a|x_i) qhat(x_i, a)``; ``res_i = r_i - qhat(x_i, a_i)``.
Each estimator's assumptions are in docs/ope.md.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from fairshare.ope.feedback import Float, LoggedFeedback

ESTIMATOR_NAMES = ("ips", "snips", "dm", "dr", "sndr", "switch-dr", "dr-os")
MODEL_FREE = frozenset({"ips", "snips"})


@dataclass(frozen=True, slots=True)
class Components:
    """The per-row quantities every estimator is a weighted sum of."""

    weight: Float
    reward: Float
    dm: Float
    residual: Float

    @property
    def n_rows(self) -> int:
        """Number of rows."""
        return int(self.weight.shape[0])


def components(feedback: LoggedFeedback, qhat: Float | None) -> Components:
    """Compute the per-row quantities once.

    Args:
        feedback: The log, with the target policy's distribution on each row.
        qhat: Shape (n_rows, n_actions); the reward model's estimate for every action on
            every row, or None when only the model-free estimators will be asked for.

    Returns:
        The components. With no model, ``dm`` and ``residual`` are NaN, so a model-based
        estimator asked for by mistake returns NaN rather than a plausible number.
    """
    n = feedback.n_rows
    if qhat is None:
        nan = np.full(n, np.nan)
        return Components(feedback.weight, feedback.reward, nan, nan)
    if qhat.shape != feedback.target.shape:
        msg = f"qhat has shape {qhat.shape}, the target {feedback.target.shape}"
        raise ValueError(msg)
    dm = np.sum(feedback.target * qhat, axis=1)
    residual = feedback.reward - qhat[np.arange(n), feedback.action]
    return Components(feedback.weight, feedback.reward, dm, residual)


Estimator = Callable[[Components, Float], float]


def ips(c: Components, n: Float) -> float:
    """Inverse propensity scoring: unbiased when every target action has logging support."""
    return float(np.dot(n, c.weight * c.reward) / n.sum())


def snips(c: Components, n: Float) -> float:
    """Self-normalised IPS: divides by the weights' sum instead of the row count."""
    return float(np.dot(n, c.weight * c.reward) / np.dot(n, c.weight))


def dm(c: Components, n: Float) -> float:
    """Direct method: the reward model's value of the target; as good as the model."""
    return float(np.dot(n, c.dm) / n.sum())


def dr(c: Components, n: Float) -> float:
    """Doubly robust: the direct method plus an importance-weighted correction."""
    return float(np.dot(n, c.dm + c.weight * c.residual) / n.sum())


def sndr(c: Components, n: Float) -> float:
    """Self-normalised doubly robust: the correction normalised by the weights' sum."""
    return float(
        np.dot(n, c.dm) / n.sum() + np.dot(n, c.weight * c.residual) / np.dot(n, c.weight)
    )


def switch_dr(tau: float) -> Estimator:
    """Switch doubly robust: the correction only on rows whose weight is at most ``tau``."""

    def estimate(c: Components, n: Float) -> float:
        kept = np.where(c.weight <= tau, c.weight * c.residual, 0.0)
        return float(np.dot(n, c.dm + kept) / n.sum())

    return estimate


def dr_os(lam: float) -> Estimator:
    """Doubly robust with optimistic shrinkage: weight ``w`` becomes ``lam w / (w^2 + lam)``."""

    def estimate(c: Components, n: Float) -> float:
        shrunk = c.weight if np.isinf(lam) else lam * c.weight / (c.weight**2 + lam)
        return float(np.dot(n, c.dm + shrunk * c.residual) / n.sum())

    return estimate


def build(*, tau: float, lam: float) -> dict[str, Estimator]:
    """All seven, with the two that take a setting given theirs (sealed for real data)."""
    return {
        "ips": ips,
        "snips": snips,
        "dm": dm,
        "dr": dr,
        "sndr": sndr,
        "switch-dr": switch_dr(tau),
        "dr-os": dr_os(lam),
    }


def point_estimates(c: Components, estimators: Mapping[str, Estimator]) -> dict[str, float]:
    """Each estimator's estimate on the whole log."""
    ones = np.ones(c.n_rows)
    return {name: est(c, ones) for name, est in estimators.items()}


def bootstrap_counts(n_rows: int, rng: np.random.Generator) -> Float:
    """Row counts for one bootstrap replicate: ``n_rows`` rows drawn with replacement."""
    drawn = rng.integers(0, n_rows, size=n_rows)
    return np.bincount(drawn, minlength=n_rows).astype(np.float64)


def bootstrap(
    c: Components,
    estimators: Mapping[str, Estimator],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Float]:
    """Bootstrap replicates of every estimator, on the same resampled rows for all of them.

    The same draw for every estimator makes their differences paired, which is what the
    question "can the estimators be told apart" needs.

    Args:
        c: The per-row components.
        estimators: Name to estimator.
        n_boot: Number of replicates.
        seed: Bootstrap seed (sealed for real data).

    Returns:
        Name to an array of ``n_boot`` replicate estimates.
    """
    rng = np.random.default_rng(seed)
    out = {name: np.empty(n_boot) for name in estimators}
    for b in range(n_boot):
        counts = bootstrap_counts(c.n_rows, rng)
        for name, est in estimators.items():
            out[name][b] = est(c, counts)
    return out


def percentile_interval(replicates: Float, level: float = 0.95) -> tuple[float, float]:
    """The percentile bootstrap interval."""
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(replicates, [tail, 1.0 - tail])
    return float(low), float(high)
