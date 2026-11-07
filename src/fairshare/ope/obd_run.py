"""Estimator error against truth on the Open Bandit Dataset, one campaign at a time.

Every setting is read from the verified seal; nothing here has a default that could be
changed after the truth is seen. The steps, per campaign:

1. The uniform-random log, with the production Bernoulli TS policy's distribution over
   items at each row's slot as the target (``obd_policy``).
2. The cross-fitted reward model's ``qhat`` for every item on every row.
3. The seven estimates, and bootstrap replicates over rows, all seven on the same rows.
4. The truth: the Thompson log's own click rate, with its replicates.
5. Relative error ``(estimate - truth) / truth`` per replicate pair, and its interval.
6. What the estimates lead to (``decision``): each estimator's choice between the target and
   the uniform policy that logged the data, the reward that choice gives up, and for each
   pair of estimators the rows at which they would separate. Neither has a setting.

The reward model is fitted once; the bootstrap resamples rows with ``qhat`` fixed, so the
intervals do not include the model's own refitting variance (docs/ope.md).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from fairshare.data import obd
from fairshare.data.fetch import fetch, sha256_of
from fairshare.data.registry import repo_root
from fairshare.ope import decision, seal, truth
from fairshare.ope import estimators as est
from fairshare.ope.feedback import LoggedFeedback
from fairshare.ope.obd_policy import (
    production_priors,
    target_for_rows,
    thompson_slot_distribution,
)
from fairshare.ope.reward_model import RewardModelSettings, cross_fit, encode


def results_dir() -> Path:
    """Committed result summaries (aggregates only; no row of the dataset)."""
    return repo_root() / "results"


def run_campaign(campaign: obd.Campaign) -> dict[str, Any]:
    """Run the sealed protocol on one campaign and return its summary."""
    settings = seal.verify()
    target_cfg = settings["target_policy"]
    prior_digest = sha256_of(fetch("obp-prior-bts", quiet=True))
    if prior_digest != target_cfg["prior_file_sha256"]:
        msg = "the prior file is not the one the seal names"
        raise seal.SealError(msg)

    log = obd.load_log("random", campaign)
    items = obd.load_items(campaign)
    alpha, beta = production_priors(campaign)
    slots = thompson_slot_distribution(
        alpha, beta, n_sim=target_cfg["n_sim"], seed=target_cfg["seed"]
    )
    position = log["position"].to_numpy()
    feedback = LoggedFeedback(
        action=log["item_id"].to_numpy().astype(np.int64),
        reward=log["click"].cast(float).to_numpy(),
        pscore=log["propensity_score"].to_numpy(),
        target=target_for_rows(slots, position),
    )

    rm = settings["reward_model"]
    model = RewardModelSettings(rm["n_folds"], rm["fold_seed"], rm["lgb"])
    qhat, quality = cross_fit(encode(log, items), model)

    estimators = est.build(tau=settings["switch_dr_tau"], lam=settings["dr_os_lambda"])
    comps = est.components(feedback, qhat)
    points = est.point_estimates(comps, estimators)
    boot = settings["bootstrap"]
    # The logging policy's own value rides along on the same rows; each replicate draws its
    # row counts once, so adding it leaves the estimators' replicates as they were.
    reps = est.bootstrap(
        comps,
        {**estimators, "logged": decision.logged_value},
        n_boot=boot["n_boot"],
        seed=boot["seed"],
    )
    logged_reps = reps.pop("logged")
    logged = decision.logged_value(comps, np.ones(comps.n_rows))

    clicks = truth.load_truth_clicks(campaign)
    true_value, true_reps = truth.on_policy_value(
        clicks, n_boot=boot["n_boot"], seed=boot["truth_seed"]
    )

    level = boot["level"]
    rows: dict[str, Any] = {}
    for name in estimators:
        rel = reps[name] / true_reps - 1.0
        rows[name] = {
            "estimate": points[name],
            "estimate_ci": est.percentile_interval(reps[name], level),
            "relative_error": points[name] / true_value - 1.0,
            "relative_error_ci": est.percentile_interval(rel, level),
            "abs_relative_error": abs(points[name] / true_value - 1.0),
            "choice": decision.cost_of_choice(
                points[name], reps[name], logged, logged_reps, true_value, true_reps, level
            ),
        }
    weight = feedback.weight
    return {
        "campaign": campaign,
        "seal_sha256": seal.digest(settings),
        "uniform_rows": feedback.n_rows,
        "uniform_clicks": int(feedback.reward.sum()),
        "truth_rows": int(clicks.size),
        "truth": {"click_rate": true_value, "ci": est.percentile_interval(true_reps, level)},
        "logged": {"click_rate": logged, "ci": est.percentile_interval(logged_reps, level)},
        "weights": {
            "max": float(weight.max()),
            "p99": float(np.percentile(weight, 99)),
            "effective_sample_share": float(
                weight.sum() ** 2 / (weight**2).sum() / weight.size
            ),
        },
        "reward_model": quality,
        "estimators": rows,
        "paired": _paired(points, reps, true_value, true_reps, feedback.n_rows, level),
    }


def _paired(
    points: dict[str, float],
    reps: dict[str, np.ndarray],
    true_value: float,
    true_reps: np.ndarray,
    n_rows: int,
    level: float,
) -> dict[str, dict[str, Any]]:
    """For each pair of estimators, the difference in absolute error and its interval.

    Both are computed on the same bootstrap rows and the same truth replicate, so the
    difference is paired. An interval that contains zero means the two cannot be told apart;
    ``separating_rows`` is the uniform log size at which they would be.
    """
    names = list(reps)
    out: dict[str, dict[str, Any]] = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            diff = np.abs(reps[a] / true_reps - 1.0) - np.abs(reps[b] / true_reps - 1.0)
            point = abs(points[a] / true_value - 1.0) - abs(points[b] / true_value - 1.0)
            low, high = est.percentile_interval(diff, level)
            out[f"{a} vs {b}"] = {
                "difference": point,
                "ci": (low, high),
                "distinguishable": not low <= 0.0 <= high,
                "separating_rows": decision.separating_rows(point, diff, n_rows, level),
            }
    return out


def write_result(summary: dict[str, Any]) -> Path:
    """Write ``results/ope-<campaign>.json``."""
    path = results_dir() / f"ope-{summary['campaign']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_strict(summary), indent=2, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    return path


def _strict(value: object) -> object:
    """Unbounded values (an infinite separating sample size) as null, so the file is JSON."""
    if isinstance(value, float) and math.isinf(value):
        return None
    if isinstance(value, dict):
        return {k: _strict(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_strict(v) for v in value]
    return value
