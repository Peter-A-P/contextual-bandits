"""The shift runs: each non-stationary policy through the sealed schedule (PLAN.md 2.5).

The forgetting parameters are chosen on the tuning seeds under a **tuning schedule**, drawn
from ``TUNING_SHIFT_SEED`` by the same generator as the sealed one, so no parameter is
chosen on the schedule it is reported on. The grid is small and fixed here, written before
the tuning ran. The reporting runs use the sealed schedule (``schedule.load``, which checks
its committed hash) on the reporting seeds.

The context-free policies run as one copy per zip code type (``remedies.BySegment``);
stationary linear Thompson sampling with its swept ``v`` runs beside them for reference.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from fairshare.data.registry import repo_root
from fairshare.env.schedule import Shifts, generate, load
from fairshare.env.simulator import FAMILIES, Family
from fairshare.eval.lag import alarms_in, detection_lag, global_rounds
from fairshare.eval.seeds import TUNING_SEEDS, check_reporting, check_tuning
from fairshare.policies.base import Policy
from fairshare.policies.nonstationary import (
    ChangeDetectThompson,
    DiscountedThompson,
    SlidingWindowUCB,
)
from fairshare.policies.registry import make
from fairshare.policies.remedies import BySegment
from fairshare.policies.thompson import BernoulliThompson

TUNING_SHIFT_SEED = 20261115
N_TUNING_SEEDS = 5

#: Each tunable policy's grid, fixed before the tuning ran. The first grid stopped at gamma
#: 0.9995, threshold 50 and delta 0.005, and the choices sat on those edges (2026-11-09), so
#: the grid was widened and the tuning rerun before any reporting run was kept. Gamma 1.0
#: is stationary Thompson sampling, so the grid can say that forgetting does not pay.
GRID: dict[str, list[dict[str, float]]] = {
    "discounted-thompson": [
        {"gamma": g} for g in (0.99, 0.995, 0.998, 0.999, 0.9995, 0.9998, 0.9999, 1.0)
    ],
    "sliding-window-ucb": [
        {"window": w, "c": c} for w in (1_000, 3_000, 10_000) for c in (0.05, 0.15, 0.5)
    ],
    "change-detect-thompson": [
        {"threshold": t, "delta": d}
        for t in (5.0, 15.0, 50.0, 150.0, 500.0)
        for d in (0.001, 0.002, 0.005, 0.02)
    ],
}
#: In the order the README lists them.
SHIFT_POLICIES = (
    "thompson",
    "discounted-thompson",
    "sliding-window-ucb",
    "change-detect-thompson",
    "linear-thompson",
)
CONFIG = Path("configs") / "shifts.yaml"


def _context_free(name: str, params: dict[str, Any]) -> Callable[[int], Policy]:
    def build(seed: int) -> Policy:
        if name == "thompson":
            return BernoulliThompson(3, seed=seed)
        if name == "discounted-thompson":
            return DiscountedThompson(3, seed=seed, gamma=float(params["gamma"]))
        if name == "sliding-window-ucb":
            return SlidingWindowUCB(
                3, seed=seed, window=int(params["window"]), c=float(params["c"])
            )
        if name == "change-detect-thompson":
            return ChangeDetectThompson(
                3,
                seed=seed,
                delta=float(params["delta"]),
                threshold=float(params["threshold"]),
            )
        msg = f"unknown shift policy {name!r}"
        raise ValueError(msg)

    return build


def shift_run(
    policy: str,
    family: Family,
    seed: int,
    *,
    params: dict[str, Any] | None = None,
    schedule: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One policy through ``schedule`` (the sealed one by default) on one seed."""
    from fairshare.sweep.runner import ZIP_COLUMNS, _hillstrom, _world, zip_segment

    sim, _ = _world(family)
    sched = schedule if schedule is not None else load()
    zip_type = np.asarray(_hillstrom()[0].zip_code)
    shifts = Shifts.resolve(sched, sim.mu, zip_type)
    p = dict(params or {})
    if policy == "linear-thompson":
        n_features = sim.features.shape[1]
        policy_obj: Any = make(policy, 3, n_features, seed, p or None)
    else:
        policy_obj = BySegment(_context_free(policy, p), zip_segment, 3, seed=seed)
    n = int(sched["n_rounds"])
    run = sim.run(policy_obj, n, seed=seed, shifts=shifts)

    every = np.arange(sim.mu.shape[0])
    f, s = sched["fatigue"], sched["swap"]

    def rates(t: int) -> np.ndarray:
        return shifts.at(np.full(every.size, t), sim.mu, every)

    before_fatigue, after_fatigue = rates(f["start"] - 1), rates(s["start"] - 1)
    after_swap = rates(n - 1)
    lags = {
        "fatigue": detection_lag(
            run.actions,
            run.rows,
            run.regret,
            before_fatigue,
            after_fatigue,
            start=f["start"],
            end=s["start"],
        ),
        "swap": detection_lag(
            run.actions,
            run.rows,
            run.regret,
            after_fatigue,
            after_swap,
            start=s["start"],
            end=n,
        ),
    }
    q = sched["quiet"]
    out: dict[str, Any] = {
        "policy": policy,
        "family": family,
        "seed": seed,
        "schedule_seed": sched["seed"],
        "params": p,
        "regret": float(run.regret.sum()),
        "quiet_regret_rate": float(run.regret[q["start"] : q["end"]].mean()),
        "lags": lags,
        "min_propensity": float(run.propensities.min()),
    }
    if policy == "change-detect-thompson":
        seg = np.argmax(sim.features[run.rows][:, ZIP_COLUMNS], axis=1)
        alarms: list[int] = []
        for k, copy in enumerate(policy_obj.copies):
            alarms += global_rounds(copy.alarms, np.flatnonzero(seg == k))
        out["alarms"] = sorted(alarms)
        out["quiet_alarms"] = alarms_in(alarms, q["start"], q["end"])
        out["quiet_rounds"] = q["end"] - q["start"]
    return out


def point_name(name: str, point: dict[str, float]) -> str:
    """A grid point as a job name, e.g. ``discounted-thompson~gamma=0.999``."""
    return "~".join([name, *(f"{k}={v:g}" for k, v in sorted(point.items()))])


def parse_point(job_name: str) -> tuple[str, dict[str, float]]:
    """The policy and grid point a job name stands for."""
    name, *pairs = job_name.split("~")
    point = {k: float(v) for k, v in (p.split("=") for p in pairs)}
    if point not in [{k: float(v) for k, v in g.items()} for g in GRID[name]]:
        msg = f"{job_name!r} is not a point of the grid"
        raise ValueError(msg)
    return name, point


def tuning_jobs(n_seeds: int = N_TUNING_SEEDS) -> list[tuple[str, str, str, int]]:
    """Every grid point on the tuning seeds under both models."""
    seeds = check_tuning(TUNING_SEEDS[:n_seeds])
    return [
        ("shift-tune", point_name(name, point), family, seed)
        for name, grid in GRID.items()
        for point in grid
        for family in FAMILIES
        for seed in seeds
    ]


def reporting_jobs(seeds: Sequence[int]) -> list[tuple[str, str, str, int]]:
    """Every shift policy on the reporting seeds under both models, sealed schedule."""
    chosen = check_reporting(seeds)
    return [("shift", p, f, s) for p in SHIFT_POLICIES for f in FAMILIES for s in chosen]


def run_shift_job(job: tuple[str, str, str, int], horizons: tuple[int, ...]) -> dict[str, Any]:
    """A Ray job: a grid point under the tuning schedule, or a tuned policy under the seal."""
    kind, policy, family, seed = job
    if kind == "shift-tune":
        name, point = parse_point(policy)
        return shift_run(
            name,
            family,  # type: ignore[arg-type]
            seed,
            params=point,
            schedule=generate(TUNING_SHIFT_SEED),
        )
    params = tuned_params()[policy] if policy in GRID else None
    return shift_run(policy, family, seed, params=params)  # type: ignore[arg-type]


def choose(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Each policy's grid point with the lowest mean regret over seeds and both models."""
    by_point: dict[tuple[str, str], list[float]] = {}
    for r in results:
        key = (r["policy"], json.dumps(r["params"], sort_keys=True))
        by_point.setdefault(key, []).append(r["regret"])
    scores = {k: float(np.mean(v)) for k, v in by_point.items()}
    best: dict[str, Any] = {}
    for (name, params), score in sorted(scores.items()):
        if name not in best or score < best[name]["regret"]:
            best[name] = {"params": json.loads(params), "regret": score}
    return {
        "schedule_seed": TUNING_SHIFT_SEED,
        "grid": [
            {"policy": k[0], "params": json.loads(k[1]), "regret": v} for k, v in scores.items()
        ],
        "best": best,
    }


def write_choice(choice: dict[str, Any], root: Path | None = None) -> None:
    """``results/shift-sweep.json`` and the chosen parameters in ``configs/shifts.yaml``."""
    import yaml

    base = root if root is not None else repo_root()
    (base / "results").mkdir(exist_ok=True)
    (base / "results" / "shift-sweep.json").write_text(
        json.dumps(choice, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    body = {
        "tuned": True,
        "schedule_seed": TUNING_SHIFT_SEED,
        "policies": {k: v["params"] for k, v in choice["best"].items()},
    }
    header = (
        "# Forgetting parameters for the shift runs, chosen by fairshare shifts tune on the\n"
        "# tuning seeds under the tuning schedule (never the sealed one). Do not hand-edit.\n"
    )
    (base / CONFIG).write_text(
        header + yaml.safe_dump(body, sort_keys=False), encoding="utf-8", newline="\n"
    )


def tuned_params(root: Path | None = None) -> dict[str, dict[str, Any]]:
    """The chosen parameters; refused until the tuning has run."""
    import yaml

    base = root if root is not None else repo_root()
    path = base / CONFIG
    if not path.exists():
        msg = "configs/shifts.yaml is missing: run fairshare shifts tune first"
        raise FileNotFoundError(msg)
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not data.get("tuned"):
        msg = "configs/shifts.yaml is not tuned"
        raise RuntimeError(msg)
    return dict(data["policies"])
