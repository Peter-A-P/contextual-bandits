"""Replay of the learning policies on the Open Bandit Dataset's uniform-random logs.

The actions are the campaign's items (80 on All), each logged with probability exactly one
over the number of items at every slot, so rejection-sampling replay applies and keeps about
one row in 80. What a policy sees is the user's four categorical features one-hot (their
codes carry no meaning, PLAN.md section 2.1) and the slot one-hot, standardised. The
user-item affinity columns are left out: they are 80 more columns of unclear provenance, and
the policies' comparison does not need them.

Rows are offered in an order drawn from the seed, as on Hillstrom, so the interval over seeds
covers row order and the policy's own randomness on the same logged impressions.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np
import polars as pl

from fairshare.data import obd
from fairshare.env.replay import replay
from fairshare.ope.feedback import Float, Int
from fairshare.policies.registry import make

USER_FEATURES = ("user_feature_0", "user_feature_1", "user_feature_2", "user_feature_3")


@dataclass(frozen=True, slots=True)
class UniformLog:
    """One campaign's uniform log, as replay reads it."""

    contexts: Float
    actions: Int
    rewards: Float
    pscores: Float
    n_items: int


def features(log: pl.DataFrame) -> Float:
    """User features and slot, one-hot, standardised."""
    blocks = []
    for column in (*USER_FEATURES, "position"):
        codes = log[column].cast(pl.Utf8).cast(pl.Categorical).to_physical().to_numpy()
        blocks.append(np.eye(int(codes.max()) + 1)[codes])
    x = np.hstack(blocks).astype(np.float64)
    sd = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


@cache
def uniform_log(campaign: obd.Campaign = "all") -> UniformLog:
    """The campaign's uniform log; its propensities are checked by ``replay`` itself."""
    log = obd.load_log("random", campaign)
    return UniformLog(
        contexts=features(log),
        actions=log["item_id"].to_numpy().astype(np.int64),
        rewards=log["click"].cast(pl.Float64).to_numpy(),
        pscores=log["propensity_score"].to_numpy().astype(np.float64),
        n_items=int(log["item_id"].n_unique()),
    )


def replay_obd(
    policy: str,
    seed: int,
    *,
    campaign: obd.Campaign = "all",
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Replay one policy on one campaign's uniform log, rows in an order drawn from ``seed``."""
    data = uniform_log(campaign)
    order = np.random.default_rng(seed).permutation(data.actions.size)
    result = replay(
        make(policy, data.n_items, data.contexts.shape[1], seed, params),
        data.contexts[order],
        data.actions[order],
        data.rewards[order],
        data.pscores[order],
    )
    return {
        "policy": policy,
        "campaign": campaign,
        "seed": seed,
        "value": result.value,
        "kept": result.kept,
        "kept_share": result.kept_share,
    }
