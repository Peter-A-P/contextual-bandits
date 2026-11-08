"""The crossover with a fixed A/B test: from when does learning while sending earn more?

For one seed, the crossover is the first grid point after which the learning policy's
cumulative expected reward stays above the fixed test's, on the same customers and the same
luck (PLAN.md section 2.6). A policy still at or below the fixed test at the last grid point
has no crossover within the horizon on that seed. Over seeds: the median crossover with a
bootstrap interval, and the share of seeds that crossed at all, since a mean over seeds that
did not cross would be undefined.

The fixed test explores uniformly for its whole sample, so every learner is ahead early; the
question the first runs answered (2026-11-08) is the reverse one: whether, once committed,
the fixed test catches up and from when. That is the same function with the arguments
swapped, and the README reports both.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from fairshare.ope.estimators import percentile_interval


def crossover_round(learner: Sequence[float], fixed: Sequence[float], grid: int) -> int | None:
    """The round from which ``learner`` stays strictly above ``fixed``, or None."""
    gap = np.asarray(learner, dtype=np.float64) - np.asarray(fixed, dtype=np.float64)
    if gap.size == 0 or gap[-1] <= 0:
        return None
    not_above = np.flatnonzero(gap <= 0)
    first = 0 if not_above.size == 0 else int(not_above[-1]) + 1
    return (first + 1) * grid


def wilson_interval(hits: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a share of ``hits`` in ``n``."""
    from scipy.stats import norm

    z = float(norm.ppf(0.5 + level / 2))
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def crossover_over_seeds(
    learner: Mapping[int, Sequence[float]],
    fixed: Mapping[int, Sequence[float]],
    grid: int,
    *,
    n_boot: int = 2_000,
    seed: int = 0,
    level: float = 0.95,
) -> dict[str, Any]:
    """Median crossover over the seeds that crossed, its interval, and the share that did."""
    if set(learner) != set(fixed):
        msg = "the learner and the fixed test must run on the same seeds"
        raise ValueError(msg)
    rounds = [crossover_round(learner[s], fixed[s], grid) for s in sorted(learner)]
    crossed = np.array([r for r in rounds if r is not None], dtype=np.float64)
    out: dict[str, Any] = {
        "share_crossed": crossed.size / len(rounds),
        "share_ci": wilson_interval(crossed.size, len(rounds), level),
        "n_seeds": len(rounds),
    }
    if crossed.size == 0:
        out |= {"median": None, "ci": None}
        return out
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, crossed.size, size=(n_boot, crossed.size))
    out |= {
        "median": float(np.median(crossed)),
        "ci": percentile_interval(np.median(crossed[draws], axis=1), level),
    }
    return out
