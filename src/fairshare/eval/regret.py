"""Cumulative regret at stated horizons, with intervals over seeds, and paired differences.

A simulator number is a mean over the reporting seeds with a percentile bootstrap interval
over seeds. A difference between two policies is paired by seed (the simulator gives both
the same customers and the same luck), and a difference over mismatched seeds is refused,
since it would silently drop the pairing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from fairshare.ope.estimators import percentile_interval
from fairshare.ope.feedback import Float

#: The three horizons PLAN.md section 1 reports.
HORIZONS: tuple[int, ...] = (10_000, 50_000, 200_000)
#: The horizon the simulator's ranking is compared with the replay's at: Hillstrom replay
#: keeps about a third of 64,000 rows, about 21,000 rounds.
RANKING_HORIZON = 20_000


class MismatchedSeedsError(ValueError):
    """Two sets of runs do not cover the same seeds."""


def cumulative_at(regret: Float, horizons: Sequence[int] = HORIZONS) -> dict[int, float]:
    """Cumulative regret after each horizon; a run shorter than a horizon is refused."""
    if regret.size < max(horizons):
        msg = f"a run of {regret.size:,} rounds cannot report regret at {max(horizons):,}"
        raise ValueError(msg)
    total = np.cumsum(regret)
    return {h: float(total[h - 1]) for h in horizons}


def over_seeds(
    per_seed: Mapping[int, float], *, n_boot: int = 2_000, seed: int = 0, level: float = 0.95
) -> dict[str, Any]:
    """Mean over seeds with a percentile bootstrap interval over seeds."""
    values = np.array([per_seed[s] for s in sorted(per_seed)], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, values.size, size=(n_boot, values.size))
    reps = values[draws].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci": percentile_interval(reps, level),
        "n_seeds": int(values.size),
    }


def paired_difference(
    a: Mapping[int, float],
    b: Mapping[int, float],
    *,
    n_boot: int = 2_000,
    seed: int = 0,
    level: float = 0.95,
) -> dict[str, Any]:
    """``a - b`` per seed, then :func:`over_seeds`; both must cover the same seeds."""
    if set(a) != set(b):
        only_a = sorted(set(a) - set(b))[:5]
        only_b = sorted(set(b) - set(a))[:5]
        msg = f"seeds differ: only in the first {only_a}, only in the second {only_b}"
        raise MismatchedSeedsError(msg)
    return over_seeds({s: a[s] - b[s] for s in a}, n_boot=n_boot, seed=seed, level=level)
