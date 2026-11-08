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

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from fairshare.data import hillstrom
from fairshare.data.registry import derived_dir, repo_root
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

#: Rounds between points of the cumulative expected reward kept for the crossover.
GRID = 500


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


def cached_rates(data: hillstrom.Hillstrom, family: Family) -> np.ndarray:
    """The simulator's expected rates, fitted once per machine and kept in the derived cache.

    Without this every Ray worker refits the outcome models at startup, sixteen at once with
    LightGBM's eight threads each. The file is keyed by family and seed and holds nothing
    but the 64,000 by 3 predictions, which the fit reproduces exactly (docs/simulator.md).
    """
    path = derived_dir() / "simulator" / f"{family}-{SIMULATOR_SEED}.npy"
    if path.exists():
        return np.asarray(np.load(path), dtype=np.float64)
    mu = expected_visit_rates(data, family, seed=SIMULATOR_SEED)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f".{os.getpid()}.tmp.npy")
    np.save(partial, mu)
    partial.replace(path)
    return mu


@cache
def _world(family: Family) -> tuple[Simulator, Segments]:
    data = hillstrom.load()
    return Simulator(policy_features(data), cached_rates(data, family)), Segments.of(data)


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
        # Cumulative expected reward every GRID rounds, for the crossover with the fixed test.
        "expected_reward_grid": np.cumsum(run.expected)[GRID - 1 :: GRID].round(4).tolist(),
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


def _job_path(staging: Path, job: tuple[str, str, str, int]) -> Path:
    kind, policy, family, seed = job
    return staging / kind / policy / family / f"{seed}.json"


def _run_job(job: tuple[str, str, str, int], horizons: tuple[int, ...]) -> dict[str, Any]:
    kind, policy, family, seed = job
    if kind == "simulate":
        return simulate(policy, family, seed, horizons=horizons)  # type: ignore[arg-type]
    if kind == "replay-obd":
        from fairshare.env.obd_replay import replay_obd

        return replay_obd(policy, seed, campaign=family)  # type: ignore[arg-type]
    return replay_hillstrom(policy, seed)


def jobs_for(
    policies: Sequence[str],
    families: Sequence[Family],
    seeds: Sequence[int],
    *,
    obd_seeds: int = 0,
) -> list[tuple[str, str, str, int]]:
    """Every simulator and Hillstrom replay job, and OBD replay on the first ``obd_seeds``.

    OBD replay on the All campaign's 1.37 million uniform rows costs about a hundred times a
    Hillstrom replay, so it runs on fewer seeds, which its table says.
    """
    sim = [("simulate", p, f, s) for p in policies for f in families for s in seeds]
    rep = [("replay", p, "hillstrom", s) for p in policies for s in seeds]
    obd = [("replay-obd", p, "all", s) for p in policies for s in seeds[:obd_seeds]]
    return sim + rep + obd


def run_ray(
    jobs: Sequence[tuple[str, str, str, int]],
    staging: Path,
    *,
    horizons: Sequence[int] = HORIZONS,
) -> int:
    """Run the jobs not already in ``staging`` as Ray tasks, one CPU each; return how many ran.

    Each finished job is written to its own file as it completes, so a run stopped by the
    watchdog, the lifetime cap or a spot interruption resumes where it stopped.
    """
    import ray

    todo = [j for j in jobs if not _job_path(staging, j).exists()]
    if not todo:
        return 0
    # Fit each outcome model once here, so the workers read it from the cache.
    for family in sorted({j[2] for j in todo if j[0] == "simulate"}):
        _world(family)
    ray.init(ignore_reinit_error=True, include_dashboard=False)
    remote = ray.remote(num_cpus=1)(_run_job)
    pending = {remote.remote(j, tuple(horizons)): j for j in todo}
    while pending:
        done, _ = ray.wait(list(pending), num_returns=1)
        job = pending.pop(done[0])
        path = _job_path(staging, job)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(ray.get(done[0])), encoding="utf-8")
    return len(todo)


def collect(staging: Path, out: Path) -> list[Path]:
    """Combine the staged job files into one results file per policy and environment."""
    written = []
    for kind_dir in sorted(p for p in staging.iterdir() if p.is_dir()):
        for policy_dir in sorted(p for p in kind_dir.iterdir() if p.is_dir()):
            for family_dir in sorted(p for p in policy_dir.iterdir() if p.is_dir()):
                runs = [
                    json.loads(f.read_text(encoding="utf-8"))
                    for f in sorted(family_dir.glob("*.json"), key=lambda f: int(f.stem))
                ]
                name = f"{kind_dir.name}-{policy_dir.name}-{family_dir.name}.json"
                path = out / name
                path.parent.mkdir(parents=True, exist_ok=True)
                text = json.dumps(
                    {"commit": _commit(), "config": load_config(), "runs": runs}, indent=1
                )
                path.write_text(text + "\n", encoding="utf-8", newline="\n")
                written.append(path)
    return written


def _commit() -> str:
    marker = repo_root() / "COMMIT"
    if marker.exists():
        return marker.read_text(encoding="utf-8").strip()
    import subprocess

    done = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
        cwd=repo_root(),
    )
    return done.stdout.strip() or "unknown"
