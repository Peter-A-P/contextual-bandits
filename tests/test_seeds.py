"""Tuning and reporting seeds never overlap, and each side refuses the other's."""

import pytest

from fairshare.eval.seeds import (
    REPORTING_SEEDS,
    TUNING_SEEDS,
    SeedLeakError,
    check_reporting,
    check_tuning,
)


def test_the_two_sets_are_disjoint_and_the_sizes_the_plan_names():
    assert not set(REPORTING_SEEDS) & set(TUNING_SEEDS)
    assert len(set(REPORTING_SEEDS)) == 200


def test_a_sweep_refuses_a_reporting_seed():
    with pytest.raises(SeedLeakError, match="tuning seeds only"):
        check_tuning([TUNING_SEEDS[0], REPORTING_SEEDS[3]])


def test_a_report_refuses_a_tuning_seed():
    with pytest.raises(SeedLeakError, match="reporting seeds only"):
        check_reporting([TUNING_SEEDS[0]])
    assert check_reporting(REPORTING_SEEDS[:3]) == REPORTING_SEEDS[:3]
