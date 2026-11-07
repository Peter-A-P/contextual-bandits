"""The on-policy truth: the click rate the Thompson sampling policy earned on its own logs.

The only reader of the sealed column. It verifies the OPE seal first, every time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from fairshare.data.obd import TRUTH_COLUMN, Campaign, paths
from fairshare.ope import seal
from fairshare.ope.feedback import Float


def load_truth_clicks(campaign: Campaign, *, root: Path | None = None) -> Float:
    """The Thompson logs' clicks for a campaign, row-aligned with ``obd.load_log``.

    Raises:
        SealError: If the OPE seal is missing, does not match, or is not committed.
    """
    seal.verify(root=root)
    truth = paths("bts", campaign).truth
    if truth is None:  # pragma: no cover - bts always has one
        msg = "no truth file for the Thompson logs"
        raise FileNotFoundError(msg)
    clicks = pl.read_parquet(truth, columns=[TRUTH_COLUMN])[TRUTH_COLUMN]
    return clicks.cast(pl.Float64).to_numpy()


def on_policy_value(clicks: Float, *, n_boot: int, seed: int) -> tuple[float, Float]:
    """The click rate and its bootstrap replicates over rows.

    Returns:
        The rate, and ``n_boot`` replicates. With clicks binary, a replicate is a binomial
        draw over the row count at the observed rate, which is exactly what resampling rows
        gives and costs nothing at twelve million rows.
    """
    n = clicks.size
    rate = float(clicks.mean())
    rng = np.random.default_rng(seed)
    replicates = rng.binomial(n, rate, size=n_boot) / n
    return rate, replicates.astype(np.float64)
