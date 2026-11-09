"""The shift runs: grid, tuning schedule, choice, and one real run."""

import pytest

from fairshare.env.schedule import SHIFT_SEED
from fairshare.eval.seeds import REPORTING_SEEDS, TUNING_SEEDS, SeedLeakError
from fairshare.sweep import shifts


def test_tuning_never_uses_the_sealed_schedule_or_reporting_seeds():
    assert shifts.TUNING_SHIFT_SEED != SHIFT_SEED
    jobs = shifts.tuning_jobs()
    assert {j[3] for j in jobs} <= set(TUNING_SEEDS)
    assert len(jobs) == sum(len(g) for g in shifts.GRID.values()) * 2 * shifts.N_TUNING_SEEDS
    with pytest.raises(SeedLeakError):
        shifts.reporting_jobs([TUNING_SEEDS[0]])
    assert len(shifts.reporting_jobs(REPORTING_SEEDS[:2])) == len(shifts.SHIFT_POLICIES) * 2 * 2


def test_the_choice_is_the_lowest_mean_regret_per_policy():
    results = [
        {"policy": "discounted-thompson", "params": {"gamma": 0.99}, "regret": r}
        for r in (10.0, 12.0)
    ] + [
        {"policy": "discounted-thompson", "params": {"gamma": 0.999}, "regret": r}
        for r in (9.0, 14.0)
    ]
    choice = shifts.choose(results)
    assert choice["best"]["discounted-thompson"] == {"params": {"gamma": 0.99}, "regret": 11.0}


def test_reporting_runs_refuse_to_start_before_tuning(tmp_path):
    with pytest.raises(FileNotFoundError, match="shifts tune"):
        shifts.tuned_params(tmp_path)
    (tmp_path / "configs").mkdir()
    best = {"discounted-thompson": {"params": {"gamma": 0.99}, "regret": 1.0}}
    shifts.write_choice({"best": best}, tmp_path)
    assert shifts.tuned_params(tmp_path) == {"discounted-thompson": {"gamma": 0.99}}


@pytest.mark.slow
@pytest.mark.parametrize("policy", shifts.SHIFT_POLICIES)
def test_one_short_shift_run_on_real_hillstrom(policy):
    schedule = {
        "seed": 0,
        "n_rounds": 3_000,
        "quiet": {"start": 200, "end": 1_000},
        "fatigue": {"start": 1_000, "window": 500, "fraction": 0.8},
        "swap": {"segment": "Rural", "start": 2_000},
    }
    params = {
        "discounted-thompson": {"gamma": 0.99},
        "sliding-window-ucb": {"window": 500, "c": 0.15},
        "change-detect-thompson": {"threshold": 5.0, "delta": 0.005},
    }.get(policy)
    out = shifts.shift_run(
        policy, "logistic", TUNING_SEEDS[0], params=params, schedule=schedule
    )
    assert out["min_propensity"] > 0
    assert set(out["lags"]) == {"fatigue", "swap"}
    for lag in out["lags"].values():
        assert lag["censored"] or 0 < lag["lag"] <= 3_000
    if policy == "change-detect-thompson":
        assert out["quiet_alarms"] <= len(out["alarms"])


def test_a_grid_point_round_trips_through_its_job_name():
    point = shifts.GRID["change-detect-thompson"][0]
    name = shifts.point_name("change-detect-thompson", point)
    assert name == "change-detect-thompson~delta=0.001~threshold=5"
    assert shifts.parse_point(name) == ("change-detect-thompson", point)
    with pytest.raises(ValueError, match="not a point"):
        shifts.parse_point("discounted-thompson~gamma=0.5")
