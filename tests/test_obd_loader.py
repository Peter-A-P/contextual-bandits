"""The Open Bandit Dataset loader: the counts it checks, and what it will not hand out."""

import json

import polars as pl
import pytest

from fairshare.data import obd
from fairshare.data.manifest import manifests_dir


def test_five_files_are_checked_against_table_1_and_one_against_itself():
    differs = {
        key: obd.expected_records(*key) - obd.TABLE_1_RECORDS[key]
        for key in obd.TABLE_1_RECORDS
        if obd.expected_records(*key) != obd.TABLE_1_RECORDS[key]
    }
    assert differs == {("bts", "all"): 189_116}


def test_the_manifest_records_both_counts_where_they_differ():
    manifest = json.loads((manifests_dir() / "obd.json").read_text(encoding="utf-8"))
    entry = manifest["files"]["bts/all"]
    assert entry["rows"] == 12_357_200
    assert entry["table_1_rows"] == 12_168_084
    for key, value in manifest["files"].items():
        policy, campaign = key.split("/")
        assert value["rows"] == obd.expected_records(policy, campaign)
        assert value["items"] == obd.TABLE_1_ITEMS[campaign]


@pytest.mark.slow
@pytest.mark.parametrize("campaign", ["all", "men", "women"])
def test_uniform_logs_have_exact_propensities_at_every_slot(campaign):
    log = obd.load_log("random", campaign, ["item_id", "position", "propensity_score"])
    n_items = obd.TABLE_1_ITEMS[campaign]
    assert log["propensity_score"].min() == pytest.approx(1 / n_items)
    assert log["propensity_score"].max() == pytest.approx(1 / n_items)
    assert sorted(log["position"].unique().to_list()) == [1, 2, 3]
    assert log["item_id"].n_unique() == n_items


@pytest.mark.slow
def test_the_thompson_log_on_disk_has_no_click_column():
    schema = pl.read_parquet_schema(obd.paths("bts", "all").log)
    assert obd.TRUTH_COLUMN not in schema
