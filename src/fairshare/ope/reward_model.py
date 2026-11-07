"""The reward model behind DM and the doubly robust family: cross-fitted LightGBM.

One model predicts the click probability of a (user, item, slot) triple. It is trained on
the logged triples and then asked about every item for every row, which is what
``qhat(x, a)`` needs. Cross-fitting: rows are split into folds, and each row's predictions
come from a model that never saw it, so the DR correction is not computed on residuals the
model has memorised. Every hyperparameter here is in the seal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import log_loss, roc_auc_score

from fairshare.ope.feedback import Float, Int

FEATURES = (
    "user_feature_0",
    "user_feature_1",
    "user_feature_2",
    "user_feature_3",
    "position",
    "item_id",
    "item_feature_0",
    "item_feature_1",
    "item_feature_2",
    "item_feature_3",
    "affinity",
)
CATEGORICAL = (
    "user_feature_0",
    "user_feature_1",
    "user_feature_2",
    "user_feature_3",
    "item_id",
    "item_feature_1",
    "item_feature_2",
    "item_feature_3",
)


@dataclass(frozen=True, slots=True)
class RewardModelSettings:
    """The sealed settings of the reward model."""

    n_folds: int
    fold_seed: int
    lgb_params: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        """The settings as they are written into the seal."""
        return {"n_folds": self.n_folds, "fold_seed": self.fold_seed, "lgb": self.lgb_params}


@dataclass(frozen=True, slots=True)
class Encoded:
    """A log encoded for the model: user codes, slot, logged item, label, affinities."""

    users: Int  # (n_rows, 4)
    position: Int  # (n_rows,), 1 to 3
    item: Int  # (n_rows,)
    click: Float  # (n_rows,)
    affinity: Float  # (n_rows, n_items)
    items: Float  # (n_items, 4): item_feature_0 and three category codes


def encode(log: pl.DataFrame, items: pl.DataFrame) -> Encoded:
    """Turn hashed categories into integer codes and gather the affinity matrix.

    Codes are assigned by sorting the distinct hashes, which needs no label, so encoding on
    the whole log leaks nothing across folds.
    """
    users = np.column_stack([_codes(log[f"user_feature_{i}"]) for i in range(4)]).astype(
        np.int64
    )
    n_items = items.height
    affinity = log.select([f"user-item_affinity_{i}" for i in range(n_items)]).to_numpy()
    ordered = items.sort("item_id")
    item_table = np.column_stack(
        [
            ordered["item_feature_0"].cast(pl.Float64).to_numpy(),
            *[_codes(ordered[f"item_feature_{i}"]) for i in (1, 2, 3)],
        ]
    )
    return Encoded(
        users=users,
        position=log["position"].to_numpy().astype(np.int64),
        item=log["item_id"].to_numpy().astype(np.int64),
        click=log["click"].cast(pl.Float64).to_numpy(),
        affinity=affinity.astype(np.float64),
        items=item_table.astype(np.float64),
    )


def _codes(column: pl.Series) -> Int:
    values = column.cast(pl.String).to_numpy()
    _, inverse = np.unique(values, return_inverse=True)
    out: Int = inverse.astype(np.int64)
    return out


def design(data: Encoded, rows: Int, item: Int) -> Float:
    """The feature matrix for the given rows paired with the given items (same length)."""
    out: Float = np.column_stack(
        [
            data.users[rows].astype(np.float64),
            data.position[rows].astype(np.float64),
            item.astype(np.float64),
            data.items[item],
            data.affinity[rows, item],
        ]
    )
    return out


def cross_fit(
    data: Encoded, settings: RewardModelSettings, *, chunk: int = 50_000
) -> tuple[Float, dict[str, float]]:
    """Cross-fitted ``qhat`` for every row and every item, and the model's held-out quality.

    Returns:
        ``qhat`` of shape (n_rows, n_items), and held-out log loss and AUC on the logged
        triples, pooled over folds, beside the log loss of predicting the base rate.
    """
    n_rows, n_items = data.affinity.shape
    rng = np.random.default_rng(settings.fold_seed)
    fold = rng.integers(0, settings.n_folds, size=n_rows)
    qhat = np.empty((n_rows, n_items))
    held_out = np.empty(n_rows)
    all_rows = np.arange(n_rows)
    categorical = [FEATURES.index(name) for name in CATEGORICAL]
    for k in range(settings.n_folds):
        train = all_rows[fold != k]
        test = all_rows[fold == k]
        model = lgb.LGBMClassifier(**settings.lgb_params)
        model.fit(
            design(data, train, data.item[train]),
            data.click[train],
            categorical_feature=categorical,
        )
        held_out[test] = _click_probability(model, design(data, test, data.item[test]))
        for start in range(0, test.size, chunk):
            rows = test[start : start + chunk]
            pairs_rows = np.repeat(rows, n_items)
            pairs_items = np.tile(np.arange(n_items), rows.size)
            pred = _click_probability(model, design(data, pairs_rows, pairs_items))
            qhat[rows] = pred.reshape(rows.size, n_items)
    base = float(data.click.mean())
    quality = {
        "held_out_log_loss": float(log_loss(data.click, held_out)),
        "base_rate_log_loss": float(log_loss(data.click, np.full(n_rows, base))),
        "held_out_auc": float(roc_auc_score(data.click, held_out)),
        "mean_prediction": float(held_out.mean()),
        "click_rate": base,
    }
    return qhat, quality


def _click_probability(model: lgb.LGBMClassifier, features: Float) -> Float:
    """The positive class's probability, as a dense float array."""
    out: Float = np.asarray(model.predict_proba(features), dtype=np.float64)[:, 1]
    return out
