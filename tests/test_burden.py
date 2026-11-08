"""The burden ratio: 1.0 is a fair share, and it is computed per seed before averaging."""

import pytest

from fairshare.eval.burden import burden_over_seeds, burden_ratio, customer_share


def _run(seed: int, rural_regret: float) -> dict[str, object]:
    # 1,000 rounds: 200 rural, 800 urban; total regret 100.
    return {
        "seed": seed,
        "regret": {"1000": 100.0},
        "segments": {
            "Rural": {"1000": {"rounds": 200, "regret": rural_regret}},
            "Urban": {"1000": {"rounds": 800, "regret": 100.0 - rural_regret}},
        },
    }


def test_a_segment_paying_its_share_has_a_ratio_of_one():
    assert burden_ratio(_run(0, 20.0), "Rural", 1000) == pytest.approx(1.0)


def test_a_segment_paying_double_its_share_has_a_ratio_of_two():
    run = _run(0, 40.0)
    assert burden_ratio(run, "Rural", 1000) == pytest.approx(2.0)
    assert burden_ratio(run, "Urban", 1000) == pytest.approx(0.75)


def test_runs_with_no_regret_are_left_out_rather_than_counted_as_fair():
    runs = [_run(0, 40.0), {**_run(1, 0.0), "regret": {"1000": 0.0}}]
    out = burden_over_seeds(runs, "Rural", 1000)
    assert out["n_seeds"] == 1
    assert out["mean"] == pytest.approx(2.0)
    assert customer_share(runs, "Rural", 1000) == pytest.approx(0.2)
