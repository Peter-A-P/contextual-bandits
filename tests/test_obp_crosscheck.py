"""The estimators agree with obp's on obp's own sample (PLAN.md section 4).

obp's numbers were computed in its own environment by tools/obp_crosscheck.py and committed
as a fixture of estimates only. Here the same sample, obp's own Bernoulli TS slot
distribution and the same fixed reward model go through fairshare's estimators. The
tolerance is floating point: the arithmetic is the same, so the answers must be.
"""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from fairshare.data.fetch import fetch
from fairshare.ope import estimators as est
from fairshare.ope.feedback import LoggedFeedback
from fairshare.ope.obd_policy import (
    production_priors,
    target_for_rows,
    thompson_slot_distribution,
)

FIXTURE = Path(__file__).parent / "fixtures" / "obp-crosscheck.json"


def _fixed_qhat(position: np.ndarray, n_items: int) -> np.ndarray:
    # tools/obp_crosscheck.py fixed_qhat, at each row's own slot.
    items = np.arange(n_items)
    table = 0.002 + 0.001 * (items[:, None] % 7) + 0.0005 * np.arange(3)[None, :]
    out: np.ndarray = table[:, position - 1].T
    return out


@pytest.fixture(scope="module")
def reference():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.mark.slow
def test_all_seven_estimators_match_obp_on_its_sample(reference):
    path = fetch("obd-sample-random-all-all", quiet=True)
    log = pl.read_csv(path, columns=["item_id", "position", "click", "propensity_score"])
    assert log.height == reference["n_rounds"]
    slots = np.asarray(reference["slot_distribution"])
    position = log["position"].to_numpy()
    feedback = LoggedFeedback(
        action=log["item_id"].to_numpy().astype(np.int64),
        reward=log["click"].cast(pl.Float64).to_numpy(),
        pscore=log["propensity_score"].to_numpy(),
        target=target_for_rows(slots, position),
    )
    comps = est.components(feedback, _fixed_qhat(position, slots.shape[0]))
    ours = est.point_estimates(comps, est.build(tau=reference["tau"], lam=reference["lambda"]))
    for name, theirs in reference["estimates"].items():
        assert ours[name] == pytest.approx(theirs, rel=1e-9, abs=1e-12), name


@pytest.mark.slow
def test_our_thompson_slot_distribution_matches_obps_within_monte_carlo_error(reference):
    theirs = np.asarray(reference["slot_distribution"])
    alpha, beta = production_priors("all")
    ours = thompson_slot_distribution(alpha, beta, n_sim=reference["n_sim"], seed=1)
    # Two independent draws of n_sim impressions: each cell is a proportion, so its
    # difference has standard deviation at most sqrt(2 * 0.25 / n_sim), about 0.0022.
    assert np.max(np.abs(ours - theirs)) < 5 * np.sqrt(0.5 / reference["n_sim"])
