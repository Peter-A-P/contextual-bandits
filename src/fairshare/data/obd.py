"""The Open Bandit Dataset: three campaigns, two behaviour policies, counts checked.

The zip is converted once into Parquet in the cache (never the working tree). The
Thompson sampling logs' ``click`` column is the on-policy truth, so it is written to a file of
its own and is readable only through :func:`fairshare.ope.truth.load_truth_clicks`, which
refuses until the OPE seal exists and matches its committed hash (PLAN.md section 2.4).
Nothing in this module returns it.
"""

from __future__ import annotations

import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import polars as pl

from fairshare.data.fetch import fetch
from fairshare.data.registry import CAMPAIGNS, POLICIES, derived_dir

Policy = Literal["random", "bts"]
Campaign = Literal["all", "men", "women"]

#: The paper's Table 1 (docs/data.md): records per campaign and behaviour policy.
TABLE_1_RECORDS: dict[tuple[str, str], int] = {
    ("random", "all"): 1_374_327,
    ("bts", "all"): 12_168_084,
    ("random", "men"): 452_949,
    ("bts", "men"): 4_077_727,
    ("random", "women"): 864_585,
    ("bts", "women"): 7_765_497,
}
#: Where the published file (zip VERSION "08/18/2020 Open Bandit Dataset 1.0") does not
#: hold Table 1's count. Every arXiv version, v1 to v5, prints 12,168,084 for the All
#: campaign's Thompson log; the file has 12,357,200 rows (189,116 more, 1.55%), with a
#: contiguous index, seven days and all 80 items. The other five match exactly. Found on the
#: first conversion, 2026-11-07, before the seal and without reading the click column; the
#: file's own count is what is checked, and the difference is stated (docs/data.md).
PUBLISHED_FILE_RECORDS: dict[tuple[str, str], int] = {("bts", "all"): 12_357_200}
#: Items with a non-zero probability of being recommended, per campaign (Table 1).
TABLE_1_ITEMS: dict[str, int] = {"all": 80, "men": 34, "women": 46}
N_POSITIONS = 3
USER_FEATURES = tuple(f"user_feature_{i}" for i in range(4))
TRUTH_COLUMN = "click"


class CountMismatchError(RuntimeError):
    """A converted file's row count differs from the paper's Table 1."""


@dataclass(frozen=True, slots=True)
class ObdPaths:
    """Where one campaign and policy's converted files live in the cache."""

    log: Path
    truth: Path | None
    items: Path


def paths(policy: Policy, campaign: Campaign) -> ObdPaths:
    """The converted files for one campaign and policy."""
    base = derived_dir() / "obd" / policy / campaign
    truth = base / "click.parquet" if policy == "bts" else None
    return ObdPaths(log=base / "log.parquet", truth=truth, items=base / "items.parquet")


def _member(policy: str, campaign: str, name: str) -> str:
    return f"open_bandit_dataset/{policy}/{campaign}/{name}"


def _schema_overrides(n_items: int) -> dict[str, pl.DataType]:
    overrides: dict[str, pl.DataType] = {
        "item_id": pl.Int64(),
        "position": pl.Int64(),
        TRUTH_COLUMN: pl.Int8(),
        "propensity_score": pl.Float64(),
    }
    for name in USER_FEATURES:
        overrides[name] = pl.String()
    for i in range(n_items):
        overrides[f"user-item_affinity_{i}"] = pl.Float32()
    return overrides


def convert(policy: Policy, campaign: Campaign, *, quiet: bool = False) -> dict[str, int]:
    """Convert one campaign and policy from the zip to Parquet, and check its counts.

    Args:
        policy: Behaviour policy.
        campaign: Campaign.
        quiet: Suppress progress output.

    Returns:
        The counts written to the manifest: rows, and the zip member's CRC-32.

    Raises:
        CountMismatchError: If the row count differs from Table 1.
    """
    zip_path = fetch("obd", record=True, quiet=True)
    out = paths(policy, campaign)
    out.log.parent.mkdir(parents=True, exist_ok=True)
    scratch = out.log.parent / f"{campaign}.csv"
    with zipfile.ZipFile(zip_path) as archive:
        info = archive.getinfo(_member(policy, campaign, f"{campaign}.csv"))
        if not quiet:
            print(f"obd {policy}/{campaign}: extracting {info.file_size:,} bytes")
        with archive.open(info) as src, scratch.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 22)
        with archive.open(_member(policy, campaign, "item_context.csv")) as src:
            items = pl.read_csv(src.read()).rename({"": "row"}).drop("row")
    try:
        frame = pl.scan_csv(
            scratch,
            schema_overrides=_schema_overrides(TABLE_1_ITEMS[campaign]),
            infer_schema_length=10_000,
        ).rename({"": "row"})
        if policy == "bts":
            frame.select("row", TRUTH_COLUMN).sink_parquet(_truth_path(out))
            frame.drop(TRUTH_COLUMN).sink_parquet(out.log)
        else:
            frame.sink_parquet(out.log)
    finally:
        scratch.unlink(missing_ok=True)
    items.write_parquet(out.items)
    rows = pl.scan_parquet(out.log).select(pl.len()).collect().item()
    expected = expected_records(policy, campaign)
    if rows != expected:
        msg = f"obd {policy}/{campaign}: {rows:,} rows, expected {expected:,}"
        raise CountMismatchError(msg)
    if items.height != TABLE_1_ITEMS[campaign]:
        msg = f"obd {campaign}: {items.height} items, Table 1 says {TABLE_1_ITEMS[campaign]}"
        raise CountMismatchError(msg)
    return {"rows": rows, "items": items.height, "zip_member_crc32": info.CRC}


def expected_records(policy: str, campaign: str) -> int:
    """The row count a converted file must have: its own where it differs from Table 1."""
    key = (policy, campaign)
    return PUBLISHED_FILE_RECORDS.get(key, TABLE_1_RECORDS[key])


def _truth_path(out: ObdPaths) -> Path:
    if out.truth is None:
        msg = "only the Thompson sampling logs carry a sealed truth column"
        raise ValueError(msg)
    return out.truth


def convert_all(*, quiet: bool = False) -> dict[str, dict[str, int]]:
    """Convert all six files and return their counts, keyed ``policy/campaign``."""
    return {
        f"{policy}/{campaign}": convert(policy, campaign, quiet=quiet)  # type: ignore[arg-type]
        for policy in POLICIES
        for campaign in CAMPAIGNS
    }


def load_log(
    policy: Policy, campaign: Campaign, columns: list[str] | None = None
) -> pl.DataFrame:
    """Load a converted log. For the Thompson logs this never includes ``click``.

    Args:
        policy: Behaviour policy.
        campaign: Campaign.
        columns: Columns to read; all of them when None.

    Returns:
        The log, positions as published (1, 2 and 3).
    """
    out = paths(policy, campaign)
    if policy == "bts" and columns is not None and TRUTH_COLUMN in columns:
        msg = "the Thompson logs' click column is sealed; read it with ope.truth"
        raise PermissionError(msg)
    return pl.read_parquet(out.log, columns=columns)


def load_items(campaign: Campaign) -> pl.DataFrame:
    """The item context for a campaign: ``item_id`` and four item features."""
    return pl.read_parquet(paths("random", campaign).items)
