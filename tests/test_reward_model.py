"""The cross-fitted reward model finds a planted signal, predicts every item, and is seeded."""

import numpy as np
import polars as pl

from fairshare.ope.reward_model import RewardModelSettings, cross_fit, encode

N_ITEMS = 6
SETTINGS = RewardModelSettings(
    n_folds=3,
    fold_seed=0,
    lgb_params={
        "n_estimators": 60,
        "learning_rate": 0.1,
        "num_leaves": 7,
        "min_child_samples": 20,
        "random_state": 0,
        "n_jobs": 1,
        "verbose": -1,
    },
)


def _toy_log(n: int, seed: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    item = rng.integers(0, N_ITEMS, n)
    affinity = rng.random((n, N_ITEMS))
    # The click depends on the affinity for the shown item and on one user feature.
    user0 = rng.integers(0, 3, n)
    p = 0.02 + 0.3 * affinity[np.arange(n), item] * (user0 == 1)
    log = pl.DataFrame(
        {
            **{f"user_feature_{i}": rng.integers(0, 3, n).astype(str) for i in (1, 2, 3)},
            "user_feature_0": user0.astype(str),
            "position": rng.integers(1, 4, n),
            "item_id": item,
            "click": (rng.random(n) < p).astype(np.int8),
            **{f"user-item_affinity_{i}": affinity[:, i] for i in range(N_ITEMS)},
        }
    )
    items = pl.DataFrame(
        {
            "item_id": np.arange(N_ITEMS),
            "item_feature_0": rng.normal(size=N_ITEMS),
            **{f"item_feature_{i}": [f"h{j % 2}" for j in range(N_ITEMS)] for i in (1, 2, 3)},
        }
    )
    return log, items


def test_finds_a_planted_signal_and_predicts_every_item():
    log, items = _toy_log(20_000, seed=1)
    qhat, quality = cross_fit(encode(log, items), SETTINGS)
    assert qhat.shape == (20_000, N_ITEMS)
    assert np.all((qhat >= 0) & (qhat <= 1))
    assert quality["held_out_auc"] > 0.7
    assert quality["held_out_log_loss"] < quality["base_rate_log_loss"]


def test_the_same_seed_gives_the_same_predictions():
    log, items = _toy_log(5_000, seed=2)
    a, _ = cross_fit(encode(log, items), SETTINGS)
    b, _ = cross_fit(encode(log, items), SETTINGS)
    np.testing.assert_array_equal(a, b)
