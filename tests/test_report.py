"""The report replaces only what sits between its markers, and refuses mixed seals."""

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
