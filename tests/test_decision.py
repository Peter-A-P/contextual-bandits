"""The choice an estimate leads to, and the sample size at which two estimators separate."""

import math
from typing import Any

import numpy as np
import pytest

from fairshare.ope import decision
from fairshare.ope import estimators as est_mod
from fairshare.ope.synthetic import draw_log, make_problem


def _normal(mean: float, sd: float, n: int = 20_000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    return mean + sd * (z - z.mean()) / z.std(ddof=1)


def test_separating_rows_is_the_plug_in_formula():
    reps = _normal(0.01, 0.01)
    out = decision.separating_rows(0.01, reps, n_rows=1000)
    assert out["rows"] == pytest.approx(1000 * 1.959964**2, rel=1e-5)
    assert out["multiple"] == pytest.approx(1.959964**2, rel=1e-5)


def test_a_pair_already_apart_needs_fewer_rows_than_it_has():
    reps = _normal(0.05, 0.01)
    out = decision.separating_rows(0.05, reps, n_rows=1000)
    assert out["multiple"] < 1.0
    low, high = out["range"]
    assert low < out["rows"] < high < math.inf


def test_a_pair_whose_interval_holds_zero_has_no_upper_bound():
    reps = _normal(0.001, 0.01)
    out = decision.separating_rows(0.001, reps, n_rows=1000)
    assert out["multiple"] > 100
    assert out["range"][1] == math.inf
    assert out["range"][0] >= 1000
    assert decision.separating_rows(0.0, reps, n_rows=1000)["rows"] == math.inf


def test_the_bootstrap_spread_shrinks_as_one_over_root_n():
    # The assumption the formula rests on, checked on a synthetic log at n and 4n.
    problem = make_problem(seed=3, skew=0.7)
    estimators = {"ips": est_mod.ips}
    spreads = []
    for n in (4_000, 16_000):
        log = draw_log(problem, n_rows=n, seed=11)
        c = est_mod.components(log.feedback, None)
        spreads.append(np.std(est_mod.bootstrap(c, estimators, n_boot=400, seed=5)["ips"]))
    assert spreads[0] / spreads[1] == pytest.approx(2.0, rel=0.15)


def test_logged_value_is_the_mean_reward_on_the_replicate_rows():
    c = est_mod.Components(
        weight=np.ones(3),
        reward=np.array([1.0, 0.0, 0.0]),
        dm=np.zeros(3),
        residual=np.zeros(3),
    )
    assert decision.logged_value(c, np.ones(3)) == pytest.approx(1 / 3)
    assert decision.logged_value(c, np.array([2.0, 1.0, 0.0])) == pytest.approx(2 / 3)


def _choice(estimate: float) -> dict[str, Any]:
    rng = np.random.default_rng(1)
    noise = rng.normal(0.0, 0.0001, size=(3, 1000))
    return decision.cost_of_choice(
        estimate=estimate,
        estimate_reps=estimate + noise[0],
        baseline=0.005,
        baseline_reps=0.005 + noise[1],
        truth=0.006,
        truth_reps=0.006 + noise[2],
    )


def test_the_right_choice_gives_up_nothing():
    out = _choice(0.0065)
    assert out["chooses"] == "target"
    assert out["correct"] is True
    assert out["given_up"] == 0.0
    assert out["wrong_share"] < 0.01
    assert out["true_lift"] == pytest.approx(0.2)
    assert out["estimated_lift"] == pytest.approx(0.3)


def test_the_wrong_choice_gives_up_the_true_gap():
    out = _choice(0.0045)
    assert out["chooses"] == "logging"
    assert out["correct"] is False
    assert out["given_up"] == pytest.approx(0.001)
    assert out["wrong_share"] > 0.99
    low, high = out["given_up_ci"]
    assert low < 0.001 < high


def test_a_pair_not_yet_apart_never_needs_fewer_rows_than_it_has():
    # A wide interval that still holds zero: its far end alone would say "fewer rows".
    reps = _normal(0.004, 0.01)
    out = decision.separating_rows(0.004, reps, n_rows=1000)
    assert out["range"][0] == 1000
    assert out["rows"] >= 1000
