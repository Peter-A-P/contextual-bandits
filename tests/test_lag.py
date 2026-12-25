"""Detection lag on hand-built runs whose answer is known."""

from typing import Any

import numpy as np

from fairshare.eval.lag import alarms_in, detection_lag, global_rounds

# Two customers: row 0's best arm moves from 0 to 1, row 1's stays at 0.
BEFORE = np.array([[0.3, 0.2], [0.3, 0.1]])
AFTER = np.array([[0.1, 0.2], [0.3, 0.1]])


def test_the_lag_counts_until_most_affected_decisions_go_to_the_new_best():
    n = 100
    rows = np.zeros(n, dtype=np.int64)
    rows[1::2] = 1  # half the rounds are the unaffected customer
    actions = np.zeros(n, dtype=np.int64)
    actions[60:] = 1  # from round 60 the policy sends arm 1
    regret = np.ones(n)
    out = detection_lag(actions, rows, regret, BEFORE, AFTER, start=40, end=n, k=4)
    # Affected rounds are the even ones; the last four of them are all arm 1 first at 66,
    # and more than half (three of four) first at 64.
    assert out["lag"] == 64 - 40 + 1
    assert not out["censored"]
    assert out["window_regret"] == 25.0
    assert out["affected_share"] == 0.5


def test_a_policy_that_never_switches_is_censored_not_quick():
    n = 100
    rows = np.zeros(n, dtype=np.int64)
    out = detection_lag(
        np.zeros(n, dtype=np.int64), rows, np.ones(n), BEFORE, AFTER, start=40, end=n, k=4
    )
    assert out["lag"] is None
    assert out["censored"]
    assert out["window_regret"] == 60.0


def test_alarms_map_to_the_runs_rounds_and_count_by_period():
    segment_rows = np.array([3, 7, 8, 20, 31])
    assert global_rounds([1, 4], segment_rows) == [3, 20]
    assert alarms_in([3, 20, 50], 0, 21) == 2


def test_over_seeds_the_median_ignores_censored_runs_and_counts_them():
    from fairshare.eval.lag import lag_over_seeds

    lags: list[dict[str, Any]] = [
        {"lag": 100, "censored": False},
        {"lag": 300, "censored": False},
        {"lag": None, "censored": True},
    ]
    out = lag_over_seeds(lags)
    assert out["median"] == 200.0
    assert out["censored_share"] == 1 / 3
    assert lag_over_seeds([{"lag": None, "censored": True}])["median"] is None
