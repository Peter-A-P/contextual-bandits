"""The report replaces only what sits between its markers, and refuses mixed seals."""

from pathlib import Path
from typing import Any

import pytest

from fairshare.report.tables import ope_table, replace_between


def test_only_the_marked_block_is_replaced():
    text = "head\n<!-- t:start -->\nold\n<!-- t:end -->\ntail\n"
    assert (
        replace_between(text, "t", "new")
        == "head\n<!-- t:start -->\nnew\n<!-- t:end -->\ntail\n"
    )


def test_a_readme_without_markers_is_an_error():
    with pytest.raises(ValueError, match="markers"):
        replace_between("no markers here", "t", "x")


def test_results_from_two_seals_are_refused():
    with pytest.raises(ValueError, match="different seals"):
        ope_table([{"seal_sha256": "a"}, {"seal_sha256": "b"}])


def _result(campaign: str, ips_lift: float) -> dict[str, object]:
    from fairshare.report.tables import ESTIMATOR_LABEL

    def choice(lift: float) -> dict[str, object]:
        wrong = lift < 0
        return {
            "estimated_lift": lift,
            "estimated_lift_ci": (lift - 0.05, lift + 0.05),
            "true_lift": 0.3,
            "true_lift_ci": (0.25, 0.35),
            "correct": not wrong,
            "wrong_share": 0.9 if wrong else 0.0,
            "given_up": 0.0015 if wrong else 0.0,
            "given_up_ci": (0.001, 0.002) if wrong else (0.0, 0.0),
        }

    names = list(ESTIMATOR_LABEL)
    pairs = {
        f"{a} vs {b}": {
            "distinguishable": False,
            "separating_rows": {"rows": 5e6, "range": (2e6, None)},
        }
        for i, a in enumerate(names)
        for b in names[i + 1 :]
    }
    return {
        "campaign": campaign,
        "uniform_rows": 1_000_000,
        "logged": {"click_rate": 0.005, "ci": (0.0049, 0.0051)},
        "estimators": {k: {"choice": choice(ips_lift if k == "ips" else 0.2)} for k in names},
        "paired": pairs,
    }


def test_the_choice_table_counts_wrong_choices_and_names_the_worst():
    from fairshare.report.tables import choice_table

    table = choice_table([_result("men", -0.1)])
    row = table.splitlines()[-1]
    assert "6 of 7" in row
    assert "IPS -10.0%" in row
    assert "1.50 (1.00 to 2.00)" in row


def test_the_separation_table_shows_an_unbounded_end():
    from fairshare.report.tables import separation_table

    row = separation_table([_result("women", 0.2)]).splitlines()[-1]
    assert "5.0M (2.0M to unbounded)" in row
    assert "1.0M" in row
    assert "| 7 of 21 |" not in row
    assert "| 21 of 21 |" in row


def test_the_chart_is_an_svg_with_a_dot_per_estimator_and_campaign():
    from fairshare.report.charts import lift_chart

    svg = lift_chart([_result("all", 0.1), _result("men", -0.1)])
    assert svg.startswith("<svg")
    assert svg.count('class="dot"') == 14
    assert "prefers-color-scheme: dark" in svg


def test_empty_markers_are_filled():
    text = "<!-- t:start -->\n<!-- t:end -->\n"
    assert replace_between(text, "t", "new") == "<!-- t:start -->\nnew\n<!-- t:end -->\n"


def test_the_chart_axis_covers_every_interval():
    from fairshare.report.charts import _ticks

    ticks = _ticks(0.0, 0.471)
    assert ticks[0] == 0.0
    assert ticks[-1] >= 0.471
    assert _ticks(-0.02, 0.3)[0] < -0.02


def _runs(tmp_path: Path) -> Path:
    import json

    folder = tmp_path / "results" / "runs"
    folder.mkdir(parents=True)
    quality = {"uniform": 0.10, "thompson": 0.15, "linucb": 0.13}
    for policy, q in quality.items():
        for family in ("lightgbm", "logistic"):
            runs = [
                {
                    "policy": policy,
                    "family": family,
                    "seed": s,
                    "regret": {"10000": 100.0 - 500 * q + s, "50000": 1.0, "200000": 2.0},
                    "reward": {"20000": 20_000 * q},
                }
                for s in range(5)
            ]
            text = json.dumps({"runs": runs})
            (folder / f"simulate-{policy}-{family}.json").write_text(text)
        rep = [{"policy": policy, "seed": s, "value": q, "kept": 21_000} for s in range(5)]
        (folder / f"replay-{policy}-hillstrom.json").write_text(json.dumps({"runs": rep}))
    return tmp_path


def test_the_regret_table_has_a_row_per_policy_and_model(tmp_path):
    from fairshare.report.sim_tables import load_runs, regret_table

    table = regret_table(load_runs(_runs(tmp_path)))
    rows = [line for line in table.splitlines() if line.startswith("| ") and "---" not in line]
    assert len(rows) == 1 + 3 * 2
    assert "| Thompson sampling | LightGBM | 27 (" in table
    assert "5 reporting seeds" in table


def test_matching_rankings_give_a_rank_correlation_of_one(tmp_path):
    from fairshare.report.sim_tables import load_runs, replay_table

    table = replay_table(load_runs(_runs(tmp_path)))
    assert "Spearman rank correlation with the replay +1.00 over 3 policies" in table
    assert "best in replay Thompson sampling, best in the simulator Thompson sampling" in table


def test_the_crossover_table_compares_each_learner_with_the_fixed_test(tmp_path: Path):
    import json

    folder = tmp_path / "results" / "runs"
    folder.mkdir(parents=True)
    curves = {"fixed-test": [1.0, 2.0, 3.0, 4.0], "thompson": [0.5, 1.5, 3.5, 4.5]}
    for policy, curve in curves.items():
        runs = [
            {"policy": policy, "family": "logistic", "seed": s, "expected_reward_grid": curve}
            for s in range(3)
        ]
        (folder / f"simulate-{policy}-logistic.json").write_text(json.dumps({"runs": runs}))
    from fairshare.report.sim_tables import crossover_table, load_runs

    table = crossover_table(load_runs(tmp_path))
    assert (
        "| Thompson sampling | logistic | 1,500 (1,500 to 1,500) | 100% (44% to 100%) of 3 |"
        in table
    )
    # The learner ends ahead on every seed, so the fixed test never takes the lead for good.
    assert table.splitlines()[2].endswith("| never |")


def test_the_burden_table_shows_each_segments_share_and_ratio(tmp_path: Path):
    import json

    from fairshare.report.sim_tables import SEGMENTS, burden_table, load_runs

    folder = tmp_path / "results" / "runs"
    folder.mkdir(parents=True)
    rounds = {"Rural": 40_000, "Suburban": 80_000, "Urban": 80_000}
    rounds |= {"New customers": 100_000, "Returning customers": 100_000}
    regret = {"Rural": 40.0, "Suburban": 30.0, "Urban": 30.0}
    regret |= {"New customers": 50.0, "Returning customers": 50.0}
    runs = [
        {
            "policy": "linucb",
            "family": "logistic",
            "seed": s,
            "regret": {"200000": 100.0},
            "segments": {
                g: {"200000": {"rounds": rounds[g], "regret": regret[g]}} for g in SEGMENTS
            },
        }
        for s in range(3)
    ]
    (folder / "simulate-linucb-logistic.json").write_text(json.dumps({"runs": runs}))
    table = burden_table(load_runs(tmp_path))
    assert "Rural (20% of customers)" in table
    assert "| LinUCB | logistic | 2.00 (2.00 to 2.00) | 0.75 (0.75 to 0.75)" in table


def test_the_cap_table_pairs_each_cap_with_the_uncapped_run(tmp_path: Path):
    import json

    from fairshare.report.sim_tables import SEGMENTS, cap_table, load_runs

    folder = tmp_path / "results" / "runs"
    folder.mkdir(parents=True)

    def run(seed: int, regret: float, cap: float | None) -> dict[str, object]:
        seg = {"200000": {"rounds": 50_000, "regret": regret / 4}, "final_regret_rate": 0.002}
        out: dict[str, object] = {
            "policy": "linear-thompson",
            "family": "logistic",
            "seed": seed,
            "regret": {"200000": regret},
            "segments": dict.fromkeys(SEGMENTS, seg),
        }
        return out if cap is None else {**out, "cap": cap}

    free = [run(s, 100.0 + s, None) for s in range(3)]
    held = [run(s, 130.0 + s, 1.0) for s in range(3)]
    (folder / "simulate-linear-thompson-logistic.json").write_text(json.dumps({"runs": free}))
    (folder / "capped-1.0-linear-thompson-logistic.json").write_text(json.dumps({"runs": held}))
    lines = cap_table(load_runs(tmp_path)).splitlines()
    assert lines[2].startswith(
        "| Linear Thompson sampling | logistic | none | 101 (100 to 102) |  |"
    )
    # The cost is paired by seed: exactly 30 on every seed, so its interval has no width.
    assert lines[3].startswith(
        "| Linear Thompson sampling | logistic | 1 | 131 (130 to 132) | 30 (30 to 30) |"
    )
    assert lines[3].endswith("| 2.0 (2.0 to 2.0) |")


def test_the_shift_table_shows_lag_window_regret_and_alarms(tmp_path: Path):
    import json

    from fairshare.report.sim_tables import load_runs, shift_table

    folder = tmp_path / "results" / "runs"
    folder.mkdir(parents=True)

    def run(seed: int, swap_found: bool) -> dict[str, object]:
        return {
            "policy": "change-detect-thompson",
            "family": "logistic",
            "seed": seed,
            "lags": {
                "fatigue": {"lag": 1_000, "censored": False, "window_regret": 5.0},
                "swap": {
                    "lag": 400 if swap_found else None,
                    "censored": not swap_found,
                    "window_regret": 2.0,
                },
            },
            "quiet_alarms": 1,
            "quiet_rounds": 20_000,
        }

    runs = [run(1, True), run(2, False)]
    (folder / "shift-change-detect-thompson-logistic.json").write_text(
        json.dumps({"runs": runs})
    )
    table = shift_table(load_runs(tmp_path))
    row = table.splitlines()[2]
    assert row.startswith("| Thompson sampling with a change detector | logistic | 1,000")
    assert "| 400 (400 to 400); 50% censored |" in row
    assert row.endswith("| 0.50 (0.50 to 0.50) |")


def test_the_bench_table_refuses_a_run_that_does_not_name_its_machine(tmp_path: Path):
    import json

    from fairshare.report.sim_tables import bench_table

    (tmp_path / "results").mkdir()
    q = {"value": 2.0, "ci": [1.9, 2.1]}
    run = {
        "machine": "c6a.4xlarge",
        "price_usd_hour": 0.25,
        "price_date": "2026-11-08",
        "concurrency": 1,
        "decisions": 100,
        "decisions_per_second": 50.0,
        "decide": {"p50_ms": q, "p99_ms": q},
        "reward": {"p50_ms": q, "p99_ms": q},
        "audit": {"lost": 0, "rewards_sent": 110},
    }
    (tmp_path / "results" / "bench-c1.json").write_text(json.dumps(run))
    assert "| 1 client, 100 decisions | 2.0 (1.9 to 2.1) |" in bench_table(tmp_path)
    (tmp_path / "results" / "bench-c16.json").write_text(json.dumps(run | {"machine": ""}))
    with pytest.raises(ValueError, match="does not name its machine"):
        bench_table(tmp_path)


def test_the_gate_table_reads_the_ledger_and_widens_by_seed(tmp_path):
    import json

    from fairshare.report.sim_tables import gate_table

    def run(seed: int, hits: int) -> dict[str, Any]:
        return {"seed": seed, "visits": [1] * hits + [0] * (10 - hits)}

    runs = {
        ("gate", "fixed-test", "logistic"): {"runs": [run(1000, 2), run(1001, 2)]},
        ("gate", "thompson", "logistic"): {"runs": [run(1000, 3), run(1001, 5)]},
    }
    record = {
        "record_id": "r1",
        "baseline": {"label": "fairshare/fixed-test"},
        "candidate": {"label": "fairshare/thompson"},
        "suites": [
            {
                "suite": "logistic",
                "baseline_accuracy": 0.2,
                "candidate_accuracy": 0.4,
                "difference": 0.2,
                "lo": 0.19,
                "hi": 0.21,
                "delta": 0.005,
                "verdict": "pass",
            }
        ],
    }
    assert gate_table(tmp_path, runs) == ""
    (tmp_path / "results" / "gate").mkdir(parents=True)
    (tmp_path / "results" / "gate" / "ledger.jsonl").write_text(json.dumps(record) + "\n")
    table = gate_table(tmp_path, runs)
    assert "| Thompson sampling | logistic | 20.00% / 40.00% |" in table
    assert "+20.00 (+19.00 to +21.00) points" in table
    assert "+20.00 (+10.00 to +30.00) points" in table
    assert "pass, record r1" in table
