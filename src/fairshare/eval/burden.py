"""Who pays for the learning: each segment's share of regret over its share of customers.

A burden ratio of 1.0 is a segment's fair share: its customers carry as much of the regret as
they are of the customers. Above 1.0, the learning is paid for disproportionately by that
segment. The segments are customer segments the data records (zip code type, new or
returning), not protected classes, and nothing here is a claim about discrimination.

Computed per seed from the job summaries (``fairshare.sweep.runner.simulate``), then a mean
with a bootstrap interval over seeds.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fairshare.eval.regret import over_seeds


def burden_ratio(run: dict[str, Any], segment: str, horizon: int) -> float:
    """One run's burden ratio for ``segment`` over the first ``horizon`` rounds."""
    key = str(horizon)
    seg = run["segments"][segment][key]
    total_regret = float(run["regret"][key])
    if seg["rounds"] == 0 or total_regret <= 0:
        return float("nan")
    regret_share = seg["regret"] / total_regret
    customer_share = seg["rounds"] / horizon
    return float(regret_share / customer_share)


def burden_over_seeds(
    runs: Sequence[dict[str, Any]], segment: str, horizon: int
) -> dict[str, Any]:
    """Mean burden ratio over seeds, with its interval; a run with no regret is left out."""
    per_seed = {int(r["seed"]): burden_ratio(r, segment, horizon) for r in runs}
    finite = {s: v for s, v in per_seed.items() if v == v}
    return over_seeds(finite)


def customer_share(runs: Sequence[dict[str, Any]], segment: str, horizon: int) -> float:
    """The segment's share of the rounds, averaged over runs."""
    key = str(horizon)
    shares = [r["segments"][segment][key]["rounds"] / horizon for r in runs]
    return float(sum(shares) / len(shares))
