"""The target policy on the Open Bandit Dataset: ZOZOTOWN's production Bernoulli TS.

The protocol is the dataset authors' (PLAN.md section 2.4): estimate the value of the
Bernoulli Thompson sampling policy from the uniform-random logs, and compare it with the
click rate that policy earned on its own logs. The policy is replicated as obp does it: each
impression draws ``theta_i ~ Beta(alpha_i, beta_i)`` for every item from the production
priors and shows the three largest in order, so slot ``k`` gets the ``k``-th largest. Its
distribution over items at each slot has no closed form, so it is computed by a Monte Carlo
draw whose size and seed are sealed. It does not depend on the user, so one matrix of shape
(n_items, 3) serves every row.
"""

from __future__ import annotations

import numpy as np
import yaml

from fairshare.data.fetch import fetch
from fairshare.data.obd import N_POSITIONS, Campaign
from fairshare.ope.feedback import Float


def production_priors(campaign: Campaign) -> tuple[Float, Float]:
    """The Beta prior parameters ``(alpha, beta)`` for a campaign, from obp's file."""
    path = fetch("obp-prior-bts", record=True, quiet=True)
    priors = yaml.safe_load(path.read_text(encoding="utf-8"))
    entry = priors[campaign]
    return np.asarray(entry["alpha"], dtype=np.float64), np.asarray(entry["beta"], np.float64)


def thompson_slot_distribution(
    alpha: Float,
    beta: Float,
    *,
    n_sim: int,
    seed: int,
    chunk: int = 100_000,
) -> Float:
    """The probability that each item is shown in each slot, by Monte Carlo.

    Args:
        alpha: Beta prior ``alpha`` per item.
        beta: Beta prior ``beta`` per item.
        n_sim: Number of simulated impressions (sealed).
        seed: Seed of the draw (sealed).
        chunk: Impressions simulated per batch, to bound memory.

    Returns:
        Shape (n_items, 3); each column sums to one.
    """
    rng = np.random.default_rng(seed)
    n_items = alpha.shape[0]
    counts = np.zeros((n_items, N_POSITIONS))
    done = 0
    while done < n_sim:
        size = min(chunk, n_sim - done)
        theta = rng.beta(alpha, beta, size=(size, n_items))
        top = np.argsort(-theta, axis=1)[:, :N_POSITIONS]
        for slot in range(N_POSITIONS):
            counts[:, slot] += np.bincount(top[:, slot], minlength=n_items)
        done += size
    out: Float = counts / n_sim
    return out


def target_for_rows(slot_distribution: Float, position: np.ndarray) -> Float:
    """The target's distribution over items on each row, at the row's slot (1, 2 or 3)."""
    out: Float = slot_distribution[:, position - 1].T
    return out
