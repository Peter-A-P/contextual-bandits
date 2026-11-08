"""One job is one policy on one seed: on the simulator under one outcome model, or in replay.

A job returns a small summary, never the rounds: cumulative regret and reward at each
horizon, and per customer segment the rounds and the regret, which the burden analysis reads
(PLAN.md section 2.3). The local driver runs jobs one after another for tests and smoke runs;
reported runs go through Ray on the rented machine (``ray_driver``), with the same job
function, so the two cannot disagree.

Reporting seeds are refused while ``configs/policies.yaml`` says the parameters are
untuned, so an untuned run cannot become a reported number by accident.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np

from fairshare.data import hillstrom
from fairshare.env.replay import replay
from fairshare.env.simulator import (
    SIMULATOR_SEED,
    Family,
    Simulator,
    expected_visit_rates,
    policy_features,
)
from fairshare.eval.regret import HORIZONS, cumulative_at
from fairshare.eval.seeds import REPORTING_SEEDS, check_reporting, check_tuning
from fairshare.policies.registry import load_config, make


class UntunedError(RuntimeError):
    """Reporting seeds were asked for while the parameters are untuned."""


@dataclass(frozen=True, slots=True)
class Segments:
    """Customer segments per Hillstrom row (customer segments, not protected classes)."""

    labels: dict[str, np.ndarray]

    @classmethod
    def of(cls, data: hillstrom.Hillstrom) -> Segments:
        """Zip code and new-versus-returning, as the source records them."""
        zip_code = np.asarray(data.zip_code)
        return cls(
            {
                "Rural": zip_code == "Rural",
                "Suburban": zip_code == "Surburban",
                "Urban": zip_code == "Urban",
                "New customers": data.newbie == 1,
                "Returning customers": data.newbie == 0,
            }
        )


@cache
def _world(family: Family) -> tuple[Simulator, Segments]:
    data = hillstrom.load()
    mu = expected_visit_rates(data, family, seed=SIMULATOR_SEED)
    return Simulator(policy_features(data), mu), Segments.of(data)


@cache
def _hillstrom() -> tuple[hillstrom.Hillstrom, np.ndarray]:
    data = hillstrom.load()
    return data, policy_features(data)


def check_seeds(seeds: Sequence[int], *, smoke: bool) -> tuple[int, ...]:
    """Tuning seeds always; reporting seeds only with tuned parameters, never as a smoke."""
    if set(seeds) <= set(REPORTING_SEEDS):
        if smoke or not load_config()["tuned"]:
            msg = "reporting seeds need tuned parameters (configs/policies.yaml) and no smoke"
            raise UntunedError(msg)
        return check_reporting(seeds)
    return check_tuning(seeds)


def simulate(
    policy: str,
    family: Family,
    seed: int,
    *,
    horizons: Sequence[int] = HORIZONS,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one policy for ``max(horizons)`` rounds on one seed; return its summary."""
    sim, segments = _world(family)
    n_features = sim.features.shape[1]
    run = sim.run(make(policy, 3, n_features, seed, params), max(horizons), seed=seed)
    reward = np.cumsum(run.rewards)
    by_segment = {}
    for name, member in segments.labels.items():
        hit = member[run.rows]
        by_segment[name] = {
            str(h): {
                "rounds": int(hit[:h].sum()),
                "regret": float(run.regret[:h][hit[:h]].sum()),
            }
            for h in horizons
        }
    return {
        "policy": policy,
        "family": family,
        "seed": seed,
        "regret": {str(h): v for h, v in cumulative_at(run.regret, horizons).items()},
        "reward": {str(h): float(reward[h - 1]) for h in horizons},
        "segments": by_segment,
        "min_propensity": float(run.propensities.min()),
    }


def replay_hillstrom(
    policy: str, seed: int, *, params: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Replay one policy on Hillstrom's real responses, rows in an order drawn from ``seed``."""
    data, x = _hillstrom()
    order = np.random.default_rng(seed).permutation(data.arm.size)
    result = replay(
        make(policy, 3, x.shape[1], seed, params),
        x[order],
        data.arm[order],
        data.visit[order],
        data.propensity[order],
    )
    return {
        "policy": policy,
        "seed": seed,
        "value": result.value,
        "kept": result.kept,
        "kept_share": result.kept_share,
    }


def run_local(
    policies: Sequence[str],
    families: Sequence[Family],
    seeds: Sequence[int],
    *,
    horizons: Sequence[int] = HORIZONS,
    smoke: bool = True,
) -> list[dict[str, Any]]:
    """Every simulator job in turn, on this machine; for tests and smoke runs."""
    check_seeds(seeds, smoke=smoke)
    return [
        simulate(p, f, s, horizons=horizons) for p in policies for f in families for s in seeds
    ]
