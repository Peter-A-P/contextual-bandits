"""Detection lag, the regret paid while it lasts, and false alarms (PLAN.md section 2.5).

For one shift: the affected customers are those whose best arm differs before and after it
(fatigue: after its window has run out). Counting only their decisions from the shift's start,
the lag is the number of rounds until more than half of the last ``k`` of them go to the new
best arm. A policy that never gets there before ``end`` (the next shift, or the end of the run)
is censored at ``end`` and reported as such, never as a short lag. The regret in the window is
every customer's regret from the shift's start to the end of the lag.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from fairshare.ope.feedback import Float, Int

#: Affected decisions in the rolling share.
K = 200


def detection_lag(
    actions: Int,
    rows: Int,
    regret: Float,
    before: Float,
    after: Float,
    *,
    start: int,
    end: int,
    k: int = K,
) -> dict[str, Any]:
    """Lag in rounds from ``start``, censored at ``end``, and the regret paid inside it.

    ``before`` and ``after`` are the expected rates per customer (rows of the data, not
    rounds) before and after the shift.
    """
    old_best, new_best = before.argmax(axis=1), after.argmax(axis=1)
    affected = old_best != new_best
    span = np.arange(start, end)
    hit = span[affected[rows[span]]]
    out: dict[str, Any] = {"affected_share": float(affected.mean())}
    if hit.size < k:
        return out | {"lag": None, "censored": True, "window_regret": float(regret[span].sum())}
    correct = (actions[hit] == new_best[rows[hit]]).astype(np.float64)
    rolling = np.convolve(correct, np.ones(k), mode="valid") / k
    above = np.flatnonzero(rolling > 0.5)
    if above.size == 0:
        return out | {"lag": None, "censored": True, "window_regret": float(regret[span].sum())}
    first = int(hit[above[0] + k - 1])
    lag = first - start + 1
    return out | {
        "lag": lag,
        "censored": False,
        "window_regret": float(regret[start : first + 1].sum()),
    }


def global_rounds(local: list[int], segment_rows: Int) -> list[int]:
    """Map a per-segment copy's update counts (1-based) to the run's round indices."""
    idx = np.asarray(segment_rows)
    return [int(idx[n - 1]) for n in local]


def alarms_in(rounds: list[int], start: int, end: int) -> int:
    """How many alarms fell in ``[start, end)``."""
    return sum(start <= r < end for r in rounds)
