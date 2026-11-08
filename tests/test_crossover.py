"""The crossover: the round from which the learner stays above the fixed test."""

import pytest

from fairshare.eval.crossover import crossover_over_seeds, crossover_round, wilson_interval


def test_the_crossover_is_after_the_last_point_at_or_below():
    fixed = [10, 20, 30, 40, 50]
    learner = [8, 21, 29, 41, 55]  # above at 2, below again at 3, above from 4 on
    assert crossover_round(learner, fixed, grid=500) == 4 * 500


def test_a_learner_above_from_the_start_crosses_at_the_first_point():
    assert crossover_round([2, 3], [1, 2], grid=100) == 100


def test_a_learner_not_above_at_the_end_has_no_crossover():
    assert crossover_round([5, 9], [4, 9], grid=100) is None


def test_the_wilson_interval_matches_a_known_value():
    low, high = wilson_interval(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-4)
    assert high == pytest.approx(0.9433, abs=1e-4)


def test_over_seeds_reports_the_share_that_crossed():
    fixed = {1: [1, 2, 3], 2: [1, 2, 3], 3: [1, 2, 3]}
    learner = {1: [0, 3, 4], 2: [0, 1, 4], 3: [0, 1, 2]}
    out = crossover_over_seeds(learner, fixed, grid=10)
    assert out["share_crossed"] == pytest.approx(2 / 3)
    assert out["median"] == pytest.approx(25.0)
    # Swapped, it is the round from which the fixed test leads for good: seed 3 only.
    back = crossover_over_seeds(fixed, learner, grid=10)
    assert back["share_crossed"] == pytest.approx(1 / 3)
    assert back["median"] == pytest.approx(10.0)
    with pytest.raises(ValueError, match="same seeds"):
        crossover_over_seeds({1: [1]}, {2: [1]}, grid=10)
