"""The sealed shift schedule: its hash, and what it does to the rates."""

import numpy as np
import pytest

from fairshare.env.schedule import (
    CONTROL,
    ScheduleError,
    Shifts,
    committed_hash,
    digest,
    generate,
    load,
)


def test_the_schedule_matches_the_hash_committed_before_any_policy_ran():
    assert digest(generate()) == committed_hash()
    assert load() == generate()


def test_a_changed_schedule_is_refused(tmp_path):
    (tmp_path / "manifests").mkdir()
    (tmp_path / "manifests" / "shift-schedule.sha256").write_text("0" * 64 + "\n")
    with pytest.raises(ScheduleError, match="does not match"):
        load(tmp_path)


def test_the_periods_come_in_order_and_fit_the_run():
    s = generate()
    assert s["quiet"]["start"] < s["quiet"]["end"] == s["fatigue"]["start"]
    assert s["fatigue"]["start"] + s["fatigue"]["window"] < s["swap"]["start"] < s["n_rounds"]
    assert 0.5 <= s["fatigue"]["fraction"] <= 0.8


def test_fatigue_decays_the_effect_linearly_and_the_swap_trades_two_arms():
    schedule = {
        "fatigue": {"start": 10, "window": 10, "fraction": 0.5},
        "swap": {"segment": "Rural", "start": 30},
    }
    # Arm 0 is best for everyone; control is arm 2.
    mu = np.array([[0.30, 0.20, 0.10], [0.30, 0.25, 0.10]])
    zip_type = np.array(["Urban", "Rural"])
    shifts = Shifts.resolve(schedule, mu, zip_type)
    assert shifts.fatigue_arm == 0
    # After fatigue the rural customer's arm 0 is 0.10 + 0.5 * 0.20 = 0.20 < 0.25.
    assert shifts.swap_arms == (1, 0)
    rows = np.array([0, 0, 0, 1, 1])
    rounds = np.array([5, 15, 25, 25, 35])
    out = shifts.at(rounds, mu[rows], rows)
    assert out[0, 0] == pytest.approx(0.30)  # before fatigue
    assert out[1, 0] == pytest.approx(0.10 + 0.75 * 0.20)  # halfway through the window
    assert out[2, 0] == pytest.approx(0.20)  # fatigue done
    assert out[3].tolist() == pytest.approx([0.20, 0.25, 0.10])  # rural, before the swap
    assert out[4].tolist() == pytest.approx([0.25, 0.20, 0.10])  # rural, after
    assert (out[:, CONTROL] == 0.10).all()


def test_the_schedules_suburban_finds_the_sources_surburban():
    schedule = {
        "fatigue": {"start": 10, "window": 10, "fraction": 0.5},
        "swap": {"segment": "Suburban", "start": 30},
    }
    mu = np.array([[0.30, 0.20, 0.10], [0.30, 0.25, 0.10]])
    shifts = Shifts.resolve(schedule, mu, np.array(["Urban", "Surburban"]))
    assert shifts.swap_rows.tolist() == [False, True]
    with pytest.raises(ValueError, match="no customers"):
        Shifts.resolve(schedule, mu, np.array(["Urban", "Rural"]))
