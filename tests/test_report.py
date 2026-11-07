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
