"""The job runner: untuned parameters never reach reporting seeds; summaries add up."""

import pytest

from fairshare.eval.seeds import REPORTING_SEEDS, TUNING_SEEDS, SeedLeakError
from fairshare.sweep import runner


def test_reporting_seeds_are_refused_while_untuned(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(runner, "load_config", lambda: {"tuned": False})
    with pytest.raises(runner.UntunedError):
        runner.check_seeds(REPORTING_SEEDS[:2], smoke=False)


def test_reporting_seeds_are_refused_in_a_smoke_run_even_when_tuned(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(runner, "load_config", lambda: {"tuned": True})
    with pytest.raises(runner.UntunedError):
        runner.check_seeds(REPORTING_SEEDS[:2], smoke=True)
    assert runner.check_seeds(REPORTING_SEEDS[:2], smoke=False) == REPORTING_SEEDS[:2]


def test_mixed_seeds_are_refused():
    with pytest.raises(SeedLeakError):
        runner.check_seeds([TUNING_SEEDS[0], REPORTING_SEEDS[0]], smoke=True)


@pytest.mark.slow
def test_a_simulator_job_and_a_replay_job_on_real_hillstrom():
    seed = TUNING_SEEDS[0]
    out = runner.simulate("thompson", "logistic", seed, horizons=(500, 2_000))
    assert out["regret"]["500"] <= out["regret"]["2000"]
    assert out["min_propensity"] > 0
    zips = sum(out["segments"][z]["2000"]["rounds"] for z in ("Rural", "Suburban", "Urban"))
    assert zips == 2_000
    regret = sum(out["segments"][z]["2000"]["regret"] for z in ("Rural", "Suburban", "Urban"))
    assert regret == pytest.approx(out["regret"]["2000"])
    rep = runner.replay_hillstrom("uniform", seed)
    assert rep["kept_share"] == pytest.approx(1 / 3, abs=0.01)
    # Uniform's replay value is the experiment's mean visit rate, about 0.147.
    assert rep["value"] == pytest.approx(0.147, abs=0.01)


def test_jobs_cover_both_models_and_replay():
    jobs = runner.jobs_for(["uniform", "linucb"], ["lightgbm", "logistic"], [1, 2])
    assert len(jobs) == 2 * 2 * 2 + 2 * 2
    assert ("replay", "linucb", "hillstrom", 2) in jobs


def test_staged_jobs_are_skipped_and_collected_in_seed_order(tmp_path):
    import json

    for seed in (10, 2):
        path = runner._job_path(tmp_path / "stage", ("simulate", "uniform", "logistic", seed))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"seed": seed}))
    jobs = [("simulate", "uniform", "logistic", s) for s in (2, 10)]
    assert runner.run_ray(jobs, tmp_path / "stage") == 0  # nothing left to run, Ray not started
    (written,) = runner.collect(tmp_path / "stage", tmp_path / "out")
    assert written.name == "simulate-uniform-logistic.json"
    assert [r["seed"] for r in json.loads(written.read_text())["runs"]] == [2, 10]


def test_obd_replay_runs_on_the_first_seeds_only():
    jobs = runner.jobs_for(["uniform"], ["logistic"], [5, 6, 7], obd_seeds=2)
    assert [j for j in jobs if j[0] == "replay-obd"] == [
        ("replay-obd", "uniform", "all", 5),
        ("replay-obd", "uniform", "all", 6),
    ]


def test_obd_features_are_one_hot_user_features_and_slot():
    import numpy as np
    import polars as pl

    from fairshare.env.obd_replay import features

    log = pl.DataFrame(
        {
            "user_feature_0": ["a", "b", "a"],
            "user_feature_1": ["x", "x", "y"],
            "user_feature_2": ["p", "q", "r"],
            "user_feature_3": ["m", "m", "m"],
            "position": [1, 2, 3],
        }
    )
    x = features(log)
    assert x.shape == (3, 2 + 2 + 3 + 1 + 3)
    assert np.allclose(x.mean(axis=0), 0.0)


@pytest.mark.slow
def test_the_cap_reads_the_zip_code_from_the_columns_the_policy_sees():
    from fairshare.data import hillstrom
    from fairshare.env.simulator import policy_features

    data = hillstrom.load()
    x = policy_features(data)
    names = ("Rural", "Surburban", "Urban")
    got = [names[runner.zip_segment(row)] for row in x[:2_000]]
    assert got == list(data.zip_code[:2_000])
