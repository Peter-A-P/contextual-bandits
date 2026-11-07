"""Shared switches: the tests that need a real download are skipped unless asked for."""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the switch that turns on the tests which need a downloaded dataset."""
    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="run the tests that need a downloaded dataset",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip anything marked slow unless --run-slow was given."""
    if config.getoption("--run-slow"):
        return
    skip = pytest.mark.skip(reason="needs --run-slow (downloads data)")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
