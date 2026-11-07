"""Hillstrom with all three arms as the actions: men's email, women's email, no email.

The URL, digest, column schema and category encodings are 01's, imported from ``itx`` at
``v0.1.0`` so the two projects cannot drift (docs/data.md). What differs: 01 keeps two arms
for a binary treatment; here all three are actions, randomised in equal thirds, so every
row's logging propensity is exactly one third. The reward is ``visit``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from itx.data.hillstrom import CHANNELS, SCHEMA, ZIP_CODES

from fairshare.data.fetch import fetch, sha256_of
from fairshare.ope.feedback import Float, Int

#: The actions, in this order everywhere: index 0 is the men's email.
ARMS = ("Mens E-Mail", "Womens E-Mail", "No E-Mail")
N_ROWS = 64_000
PROPENSITY = 1.0 / 3.0
#: Context features: 01's numeric columns plus the two categoricals, integer coded.
NUMERIC = ("recency", "history", "history_segment", "mens", "womens", "newbie")
CATEGORICAL = ("zip_code", "channel")


class HillstromCheckError(RuntimeError):
    """The file does not have the rows or the arm balance the experiment had."""


@dataclass(frozen=True, slots=True)
class Hillstrom:
    """The experiment as a logged three-armed bandit with known propensities.

    Attributes:
        context: Shape (64000, 8): ``NUMERIC`` then ``CATEGORICAL`` codes, as floats.
        arm: The randomised arm of each row, an index into ``ARMS``.
        visit: Whether the customer visited in the following two weeks.
        conversion: Whether they bought.
        spend: What they spent.
        propensity: One third for every row, by design.
        zip_code: Customer segment, as the source spells it (``Surburban``).
        newbie: Customer segment: new in the previous twelve months.
        channel: Customer segment: purchase channel.
    """

    context: Float
    arm: Int
    visit: Float
    conversion: Float
    spend: Float
    propensity: Float
    zip_code: tuple[str, ...]
    newbie: Int
    channel: tuple[str, ...]


def load(path: Path | None = None) -> Hillstrom:
    """Load and check the file: 64,000 rows, each arm within 1% of a third."""
    source = path if path is not None else fetch("hillstrom", quiet=True)
    frame = pl.read_csv(source, schema=SCHEMA)
    check(frame)
    arm = frame["segment"].replace_strict({name: i for i, name in enumerate(ARMS)}).to_numpy()
    context = frame.select(
        pl.col("recency").cast(pl.Float64),
        pl.col("history").cast(pl.Float64),
        pl.col("history_segment").str.extract(r"^(\d)", 1).cast(pl.Float64),
        pl.col("mens").cast(pl.Float64),
        pl.col("womens").cast(pl.Float64),
        pl.col("newbie").cast(pl.Float64),
        _encode("zip_code", ZIP_CODES),
        _encode("channel", CHANNELS),
    ).to_numpy()
    return Hillstrom(
        context=context,
        arm=arm.astype(np.int64),
        visit=frame["visit"].cast(pl.Float64).to_numpy(),
        conversion=frame["conversion"].cast(pl.Float64).to_numpy(),
        spend=frame["spend"].to_numpy(),
        propensity=np.full(frame.height, PROPENSITY),
        zip_code=tuple(frame["zip_code"].to_list()),
        newbie=frame["newbie"].to_numpy().astype(np.int64),
        channel=tuple(frame["channel"].to_list()),
    )


def check(frame: pl.DataFrame) -> dict[str, int]:
    """Assert the row count and the arm balance; return the counts per arm."""
    if frame.height != N_ROWS:
        msg = f"hillstrom: {frame.height:,} rows, the experiment had {N_ROWS:,}"
        raise HillstromCheckError(msg)
    counts = dict(frame["segment"].value_counts().iter_rows())
    if set(counts) != set(ARMS):
        msg = f"hillstrom: arms {sorted(counts)}, expected {sorted(ARMS)}"
        raise HillstromCheckError(msg)
    for name, count in counts.items():
        if abs(count / N_ROWS - PROPENSITY) > 0.01:
            msg = f"hillstrom: arm {name!r} has {count:,} rows, not about a third"
            raise HillstromCheckError(msg)
    return {str(k): int(v) for k, v in counts.items()}


def manifest() -> dict[str, object]:
    """The manifest entry: source digest, rows, rows per arm and visit rate per arm."""
    path = fetch("hillstrom", quiet=True)
    frame = pl.read_csv(path, schema=SCHEMA)
    counts = check(frame)
    rates = frame.group_by("segment").agg(pl.col("visit").mean()).sort("segment")
    return {
        "sha256": sha256_of(path),
        "source": "itx v0.1.0 registry: hillstrom",
        "rows": frame.height,
        "rows_per_arm": counts,
        "visit_rate_per_arm": dict(rates.iter_rows()),
    }


def _encode(column: str, categories: tuple[str, ...]) -> pl.Expr:
    mapping = {value: float(index) for index, value in enumerate(categories)}
    return pl.col(column).replace_strict(mapping, return_dtype=pl.Float64).alias(column)
