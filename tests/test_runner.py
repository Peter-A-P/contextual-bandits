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
