"""What the estimates are for: choosing a policy, and how much data separates two estimators.

Neither calculation has a setting of its own. The choice rule is "deploy the policy with the
higher estimate", and the separating sample size is a plug-in from the paired bootstrap
replicates the sealed protocol already draws, so both can be added after the seal without
changing it (docs/ope.md).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import norm

from fairshare.ope.estimators import Components, percentile_interval
from fairshare.ope.feedback import Float


def logged_value(c: Components, n: Float) -> float:
    """The logging policy's own value: the mean reward of the log, on the same rows.

    Passed to :func:`fairshare.ope.estimators.bootstrap` beside the estimators, so each
    replicate's baseline is computed on the rows that replicate's estimates use.
    """
    return float(np.dot(n, c.reward) / n.sum())


def separating_rows(
    diff_point: float, diff_reps: Float, n_rows: int, level: float = 0.95
) -> dict[str, Any]:
    """The number of logged rows at which a paired difference would exclude zero.

    The difference's bootstrap spread ``s`` at ``n_rows`` shrinks as ``1 / sqrt(rows)``
    while the difference itself, which here is a difference in bias, does not. The pair
    separates once ``z * s * sqrt(n_rows / rows) < |d|``, so

        rows = n_rows * (z * s / |d|) ** 2.

    The range comes from putting each end of the difference's interval in place of ``d``;
    when that interval contains zero the upper end is unbounded, since the data cannot rule
    out that the two estimators have the same error. It is a plug-in range, not an interval
    with a coverage guarantee.

    Args:
        diff_point: The difference on the whole log.
        diff_reps: Its bootstrap replicates.
        n_rows: Rows in the log the replicates were drawn from.
        level: Two-sided level of the separation being asked for.

    Returns:
        ``rows`` (the point value; ``inf`` when the difference is exactly zero), ``range``
        (low, high), and ``multiple`` (``rows / n_rows``).
    """
    z = float(norm.ppf(0.5 + level / 2.0))
    spread = float(np.std(diff_reps, ddof=1))

    def needed(d: float) -> float:
        return math.inf if d == 0.0 else n_rows * (z * spread / abs(d)) ** 2

    low, high = percentile_interval(diff_reps, level)
    ends = sorted((abs(low), abs(high)))
    straddles = low <= 0.0 <= high
    rows = needed(diff_point)
    if straddles:
        # The pair has not separated at n_rows, so no fewer rows can be what it needs.
        rows = max(rows, float(n_rows))
        span = (max(needed(ends[1]), float(n_rows)), math.inf)
    else:
        span = (needed(ends[1]), needed(ends[0]))
    return {"rows": rows, "range": span, "multiple": rows / n_rows}


def cost_of_choice(
    estimate: float,
    estimate_reps: Float,
    baseline: float,
    baseline_reps: Float,
    truth: float,
    truth_reps: Float,
    level: float = 0.95,
) -> dict[str, Any]:
    """Which policy an estimator would deploy against the logging policy, and the cost.

    The choice is the target policy when its estimate beats the logging policy's own value,
    and the logging policy otherwise. The reward given up is the true gap between the two
    when the choice is wrong, and zero when it is right; per replicate it is computed with
    that replicate's estimate, baseline and truth.

    Args:
        estimate: The estimator's value of the target policy.
        estimate_reps: Its replicates.
        baseline: The logging policy's value (:func:`logged_value` on the whole log).
        baseline_reps: Its replicates, on the same rows as ``estimate_reps``.
        truth: The target policy's on-policy value.
        truth_reps: Its replicates.
        level: Interval level.

    Returns:
        The estimated and true lift of the target over the baseline with intervals, the
        choice, the share of replicates that choose wrongly, and the reward given up per
        logged decision with its interval.
    """
    target_is_better = truth > baseline
    chooses_target = estimate > baseline
    rep_target_better = truth_reps > baseline_reps
    rep_chooses_target = estimate_reps > baseline_reps
    wrong = rep_chooses_target != rep_target_better
    given_up = np.where(wrong, np.abs(truth_reps - baseline_reps), 0.0)
    return {
        "estimated_lift": estimate / baseline - 1.0,
        "estimated_lift_ci": percentile_interval(estimate_reps / baseline_reps - 1.0, level),
        "true_lift": truth / baseline - 1.0,
        "true_lift_ci": percentile_interval(truth_reps / baseline_reps - 1.0, level),
        "chooses": "target" if chooses_target else "logging",
        "correct": chooses_target == target_is_better,
        "wrong_share": float(wrong.mean()),
        "given_up": 0.0 if chooses_target == target_is_better else abs(truth - baseline),
        "given_up_ci": percentile_interval(given_up, level),
    }
