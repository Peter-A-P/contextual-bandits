"""Three-arm Hillstrom: 01's source, all three arms, propensity one third, checks that bite."""

import polars as pl
import pytest
from itx.data.hillstrom import SCHEMA

from fairshare.data import hillstrom


def _frame(counts: dict[str, int]) -> pl.DataFrame:
    segment = [name for name, n in counts.items() for _ in range(n)]
    return pl.DataFrame({"segment": segment})


def test_a_short_file_is_refused():
    with pytest.raises(hillstrom.HillstromCheckError, match="rows"):
        hillstrom.check(_frame({"Mens E-Mail": 10}))


def test_an_unbalanced_file_is_refused():
    with pytest.raises(hillstrom.HillstromCheckError, match="third"):
        hillstrom.check(
            _frame({"Mens E-Mail": 30_000, "Womens E-Mail": 17_000, "No E-Mail": 17_000})
        )


def test_the_schema_is_01s():
    assert "segment" in SCHEMA
    assert SCHEMA["spend"] == pl.Float64()


@pytest.mark.slow
def test_the_real_file_has_three_arms_in_thirds_with_known_propensity():
    data = hillstrom.load()
    assert data.context.shape == (64_000, 8)
    assert set(data.arm.tolist()) == {0, 1, 2}
    assert data.propensity.min() == data.propensity.max() == pytest.approx(1 / 3)
    assert set(data.zip_code) == {"Rural", "Surburban", "Urban"}
    # Both emails raise the visit rate over no email, as 01's card records.
    rates = [data.visit[data.arm == a].mean() for a in range(3)]
    assert rates[0] > rates[2]
    assert rates[1] > rates[2]
