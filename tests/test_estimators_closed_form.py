"""The closed-form estimator test (PLAN.md section 4): written before any estimate on real data.

A synthetic log whose target value is a finite sum. IPS must be unbiased within its
interval, DR must be exact when handed the true reward model and there is no reward noise,
and the bootstrap interval must cover the truth about as often as it says.
"""

import numpy as np
import pytest

from fairshare.ope import estimators as est_mod
from fairshare.ope.feedback import Float, LoggedFeedback
from fairshare.ope.synthetic import SyntheticLog, draw_log, make_problem

ALL = est_mod.build(tau=np.inf, lam=np.inf)


def _estimates(log: SyntheticLog, qhat: Float | None) -> dict[str, float]:
    return est_mod.point_estimates(est_mod.components(log.feedback, qhat), ALL)


def test_hand_computed_three_row_log():
    # Two actions, three rows; every number below is worked by hand.
    fb = LoggedFeedback(
        action=np.array([0, 1, 0]),
        reward=np.array([1.0, 0.0, 0.0]),
        pscore=np.array([0.5, 0.25, 0.5]),
        target=np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]]),
    )
    qhat = np.array([[0.4, 0.2], [0.4, 0.2], [0.4, 0.2]])
    # w = [2, 2, 0]; w r = [2, 0, 0]; dm = [0.4, 0.3, 0.2]; residual = [0.6, -0.2, -0.4].
    est = est_mod.point_estimates(est_mod.components(fb, qhat), est_mod.build(tau=1.5, lam=1.0))
    assert est["ips"] == pytest.approx(2 / 3)
    assert est["snips"] == pytest.approx(2 / 4)
    assert est["dm"] == pytest.approx(0.9 / 3)
    assert est["dr"] == pytest.approx((0.4 + 1.2 + 0.3 - 0.4 + 0.2) / 3)
    assert est["sndr"] == pytest.approx(0.9 / 3 + (1.2 - 0.4) / 4)
    # tau 1.5 drops the correction on both weight-2 rows: Switch-DR is DM here.
    assert est["switch-dr"] == pytest.approx(0.9 / 3)
    # lam 1: shrunk weight 1 * 2 / (4 + 1) = 0.4 on the first two rows.
    assert est["dr-os"] == pytest.approx((0.4 + 0.4 * 0.6 + 0.3 + 0.4 * -0.2 + 0.2) / 3)


def test_ips_is_unbiased_against_the_closed_form():
    problem = make_problem(seed=10)
    values = np.array(
        [_estimates(draw_log(problem, n_rows=2_000, seed=s), None)["ips"] for s in range(400)]
    )
    se = values.std(ddof=1) / np.sqrt(values.size)
    assert abs(values.mean() - problem.true_value) < 3.5 * se


def test_dr_is_exact_with_the_true_reward_model_and_no_noise():
    problem = make_problem(seed=11)
    log = draw_log(problem, n_rows=5_000, seed=12, deterministic=True)
    est = _estimates(log, log.true_q)
    exact = problem.value_on(log.contexts)
    assert est["dr"] == pytest.approx(exact, abs=1e-12)
    assert est["dm"] == pytest.approx(exact, abs=1e-12)
    assert est["sndr"] == pytest.approx(exact, abs=1e-12)


def test_dr_with_the_true_model_is_unbiased_and_tighter_than_ips():
    problem = make_problem(seed=13)
    runs = [draw_log(problem, n_rows=2_000, seed=s) for s in range(300)]
    dr = np.array([_estimates(r, r.true_q)["dr"] for r in runs])
    ips = np.array([_estimates(r, None)["ips"] for r in runs])
    se = dr.std(ddof=1) / np.sqrt(dr.size)
    assert abs(dr.mean() - problem.true_value) < 3.5 * se
    assert dr.var() < ips.var()


def test_a_wrong_reward_model_biases_dm_but_not_dr():
    problem = make_problem(seed=14)
    runs = [draw_log(problem, n_rows=2_000, seed=s) for s in range(300)]
    dm, dr = [], []
    for r in runs:
        est = _estimates(r, r.true_q * 0.5 + 0.05)  # a badly miscalibrated model
        dm.append(est["dm"])
        dr.append(est["dr"])
    assert abs(np.mean(dm) - problem.true_value) > 0.02
    se = np.std(dr, ddof=1) / np.sqrt(len(dr))
    assert abs(np.mean(dr) - problem.true_value) < 3.5 * se


def _ips_coverage(skew: float, trials: int) -> tuple[float, float]:
    problem = make_problem(seed=15, skew=skew)
    covered, max_weight = 0, 0.0
    for s in range(trials):
        log = draw_log(problem, n_rows=3_000, seed=1_000 + s)
        c = est_mod.components(log.feedback, None)
        reps = est_mod.bootstrap(c, {"ips": est_mod.ips}, n_boot=300, seed=s)["ips"]
        low, high = est_mod.percentile_interval(reps)
        covered += low <= problem.true_value <= high
        max_weight = max(max_weight, float(log.feedback.weight.max()))
    return covered / trials, max_weight


def test_the_ips_bootstrap_interval_covers_the_truth_at_about_its_level():
    # Bounded weights, as on the Open Bandit Dataset's uniform logs (at most 80 there).
    coverage, max_weight = _ips_coverage(skew=0.7, trials=200)
    assert max_weight < 80
    assert 0.90 <= coverage <= 0.99


def test_the_bootstrap_undercovers_when_weights_are_heavy_tailed():
    # Measured while writing this test: logging propensities down to 0.00045 give weights
    # past 300, and the 95% percentile interval covered 72.5% of the time. Kept as a test
    # so the limitation is stated by the code and not only remembered (docs/ope.md).
    coverage, max_weight = _ips_coverage(skew=2.0, trials=120)
    assert max_weight > 200
    assert coverage < 0.85


def test_the_tuned_estimators_reduce_to_dr_and_dm_at_their_limits():
    problem = make_problem(seed=16)
    log = draw_log(problem, n_rows=4_000, seed=17)
    qhat = log.true_q * 0.8
    c = est_mod.components(log.feedback, qhat)
    ones = np.ones(c.n_rows)
    assert est_mod.switch_dr(np.inf)(c, ones) == pytest.approx(est_mod.dr(c, ones))
    assert est_mod.switch_dr(0.0)(c, ones) == pytest.approx(est_mod.dm(c, ones))
    assert est_mod.dr_os(np.inf)(c, ones) == pytest.approx(est_mod.dr(c, ones))
    assert est_mod.dr_os(0.0)(c, ones) == pytest.approx(est_mod.dm(c, ones))


def test_a_model_based_estimator_without_a_model_is_nan_not_a_number():
    problem = make_problem(seed=18)
    est = _estimates(draw_log(problem, n_rows=100, seed=19), None)
    assert np.isnan(est["dm"])
    assert np.isnan(est["dr"])
    assert np.isfinite(est["ips"])
