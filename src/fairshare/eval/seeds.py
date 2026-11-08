"""Tuning seeds and reporting seeds, which never overlap.

Sweeps choose each policy's exploration parameters on the tuning seeds only; every reported
number comes from the reporting seeds. A sweep handed a reporting seed, or a report handed a
tuning seed, is refused, so a parameter can never be chosen on the runs it is judged by.
"""

from __future__ import annotations

from collections.abc import Iterable

#: Two hundred reporting seeds (PLAN.md section 2.7).
REPORTING_SEEDS: tuple[int, ...] = tuple(range(1_000, 1_200))
#: Fifty tuning seeds, from a disjoint range.
TUNING_SEEDS: tuple[int, ...] = tuple(range(900_000, 900_050))


class SeedLeakError(ValueError):
    """A seed from the other set was offered."""


def check_tuning(seeds: Iterable[int]) -> tuple[int, ...]:
    """Return ``seeds`` if every one is a tuning seed."""
    out = tuple(seeds)
    stray = sorted(set(out) - set(TUNING_SEEDS))
    if stray:
        msg = f"a sweep may use tuning seeds only; refused {stray[:5]}"
        raise SeedLeakError(msg)
    return out


def check_reporting(seeds: Iterable[int]) -> tuple[int, ...]:
    """Return ``seeds`` if every one is a reporting seed."""
    out = tuple(seeds)
    stray = sorted(set(out) - set(REPORTING_SEEDS))
    if stray:
        msg = f"a reported number may use reporting seeds only; refused {stray[:5]}"
        raise SeedLeakError(msg)
    return out
