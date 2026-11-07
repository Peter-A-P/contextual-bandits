"""The replicated production policy is a distribution, and the one Thompson sampling gives."""

import numpy as np
import pytest

from fairshare.data.obd import Campaign
from fairshare.ope.obd_policy import (
    production_priors,
    target_for_rows,
    thompson_slot_distribution,
)


def test_each_slot_is_a_distribution_and_each_item_appears_at_most_once():
    rng = np.random.default_rng(0)
    alpha, beta = rng.uniform(1, 50, 10), rng.uniform(100, 5000, 10)
    dist = thompson_slot_distribution(alpha, beta, n_sim=20_000, seed=1, chunk=3_000)
    np.testing.assert_allclose(dist.sum(axis=0), 1.0)
    # An item is in at most one slot per impression, so its three slot shares sum to <= 1.
    assert np.all(dist.sum(axis=1) <= 1.0 + 1e-12)


def test_a_dominant_item_takes_the_first_slot():
    alpha = np.array([900.0, 1.0, 1.0, 1.0])
    beta = np.array([100.0, 1000.0, 1000.0, 1000.0])
    dist = thompson_slot_distribution(alpha, beta, n_sim=5_000, seed=2)
    assert dist[0, 0] == pytest.approx(1.0)
    assert dist[0, 1] == 0.0


def test_two_items_with_equal_priors_split_the_first_slot_evenly():
    dist = thompson_slot_distribution(
        np.array([5.0, 5.0, 1.0, 1.0]),
        np.array([50.0, 50.0, 500.0, 500.0]),
        n_sim=200_000,
        seed=3,
    )
    assert dist[0, 0] == pytest.approx(dist[1, 0], abs=0.01)


def test_rows_get_the_distribution_of_their_own_slot():
    dist = np.array([[0.7, 0.2, 0.1], [0.3, 0.8, 0.9]])
    rows = target_for_rows(dist, np.array([1, 3, 2]))
    np.testing.assert_allclose(rows, [[0.7, 0.3], [0.1, 0.9], [0.2, 0.8]])


@pytest.mark.slow
@pytest.mark.parametrize(("campaign", "n_items"), [("all", 80), ("men", 34), ("women", 46)])
def test_the_production_priors_cover_each_campaigns_items(campaign: Campaign, n_items: int):

    alpha, beta = production_priors(campaign)
    assert alpha.shape == beta.shape == (n_items,)
    assert np.all(alpha > 0)
    assert np.all(beta > 0)
