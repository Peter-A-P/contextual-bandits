"""The sweep: each policy's exploration parameters, chosen on the tuning seeds only.

Ray Tune runs the trials, with Optuna's TPE sampler choosing them (seeded). A trial's score
is the policy's mean cumulative regret at ``TUNING_HORIZON`` rounds over ``N_TUNING_SEEDS``
tuning seeds under **both** outcome models, so one parameter set serves both and neither
model's quirks pick it alone. The seeds pass through ``check_tuning``, so a reporting seed
cannot reach a sweep.

The best parameters go into ``configs/policies.yaml`` with ``tuned: true`` and the sweep's
name; every trial goes into ``results/sweep.json``. Uniform random, the fixed test (sized by
formula) and Bernoulli Thompson sampling (no exploration parameter) are not swept.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import yaml

from fairshare.data.registry import repo_root
from fairshare.env.simulator import FAMILIES, Family
from fairshare.eval.seeds import TUNING_SEEDS, check_tuning
from fairshare.policies.registry import config_path, load_config

TUNING_HORIZON = 50_000
N_TUNING_SEEDS = 5
SWEEP_SEED = 20261113

#: Each swept policy's parameters: name to (low, high), searched on a log scale.
SPACES: dict[str, dict[str, tuple[float, float]]] = {
    "epsilon-greedy": {"epsilon": (0.002, 0.3)},
    "linear-thompson": {"v": (0.005, 1.0)},
    "linucb": {"alpha": (0.005, 2.0)},
    "neural-linear": {"v": (0.005, 1.0)},
    # The first sweep's best was at 0.002, the bottom of its range, so the range was widened.
    "vowpal-wabbit": {"epsilon": (0.0002, 0.3)},
}
#: Trials per policy; neural-linear's are about ten times as long, so it gets fewer.
TRIALS: dict[str, int] = {
    "epsilon-greedy": 30,
    "linear-thompson": 30,
    "linucb": 30,
    "neural-linear": 16,
    "vowpal-wabbit": 30,
}


def to_params(policy: str, sampled: dict[str, float]) -> dict[str, Any]:
    """What the sampler proposes, as the policy's constructor arguments."""
    if policy == "vowpal-wabbit":
        return {"explore": f"--epsilon {sampled['epsilon']:.6g}"}
    return dict(sampled)


def objective(
    policy: str,
    params: dict[str, Any],
    *,
    seeds: Sequence[int] | None = None,
    families: Sequence[Family] = FAMILIES,
    horizon: int = TUNING_HORIZON,
    simulate: Callable[..., dict[str, Any]] | None = None,
) -> float:
    """Mean cumulative regret at ``horizon`` over tuning seeds and both outcome models."""
    if simulate is None:
        from fairshare.sweep.runner import simulate as run_one

        simulate = run_one
    chosen = check_tuning(seeds if seeds is not None else TUNING_SEEDS[:N_TUNING_SEEDS])
    key = str(horizon)
    scores = [
        float(simulate(policy, f, s, horizons=(horizon,), params=params)["regret"][key])
        for f in families
        for s in chosen
    ]
    return sum(scores) / len(scores)


def run_sweep(
    policies: Sequence[str],
    storage: Path,
    name: str,
    *,
    trials: dict[str, int] | None = None,
    horizon: int = TUNING_HORIZON,
    n_seeds: int = N_TUNING_SEEDS,
) -> dict[str, Any]:
    """Run the Ray Tune sweep for ``policies``; return every trial and the best per policy.

    ``trials``, ``horizon`` and ``n_seeds`` are overridden only for a smoke run, whose result
    is never written to the config.
    """
    import optuna
    from ray import tune
    from ray.tune.search.optuna import OptunaSearch

    out: dict[str, Any] = {
        "name": name,
        "horizon": horizon,
        "seeds": list(TUNING_SEEDS[:n_seeds]),
        "families": list(FAMILIES),
        "policies": {},
    }
    seeds = TUNING_SEEDS[:n_seeds]
    # Fit both outcome models once here, so the trials read them from the cache.
    from fairshare.sweep.runner import _world

    for family in FAMILIES:
        _world(family)
    counts = trials if trials is not None else TRIALS
    for i, policy in enumerate(policies):
        space = {k: tune.loguniform(lo, hi) for k, (lo, hi) in SPACES[policy].items()}

        def trainable(config: dict[str, float], policy: str = policy) -> None:
            score = objective(policy, to_params(policy, config), seeds=seeds, horizon=horizon)
            tune.report({"regret": score})

        search = OptunaSearch(
            metric="regret",
            mode="min",
            sampler=optuna.samplers.TPESampler(seed=SWEEP_SEED + i),
        )
        tuner = tune.Tuner(
            trainable,
            param_space=space,
            tune_config=tune.TuneConfig(search_alg=search, num_samples=counts[policy]),
            run_config=tune.RunConfig(name=f"{name}-{policy}", storage_path=str(storage)),
        )
        grid = tuner.fit()
        done = [
            {"config": r.config, "regret": r.metrics["regret"]}
            for r in (grid[j] for j in range(len(grid)))
            if r.metrics and "regret" in r.metrics and math.isfinite(r.metrics["regret"])
        ]
        best = min(done, key=lambda t: t["regret"])
        out["policies"][policy] = {
            "trials": done,
            "best": best,
            "params": to_params(policy, best["config"]),
        }
    return out


def write_sweep(result: dict[str, Any], root: Path | None = None) -> None:
    """Merge a sweep into ``results/sweep.json`` and the tuned parameters into the config.

    A sweep of some policies replaces those policies' entries and keeps the others, each
    entry naming the sweep it came from. The config is marked tuned once every swept policy
    has an entry.
    """
    base = root if root is not None else repo_root()
    path = base / "results" / "sweep.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    merged: dict[str, Any] = {"policies": {}}
    if path.exists():
        merged = json.loads(path.read_text(encoding="utf-8"))
    for policy, entry in result["policies"].items():
        merged["policies"][policy] = {
            **entry,
            "sweep": result["name"],
            "horizon": result.get("horizon"),
            "seeds": result.get("seeds"),
            "families": result.get("families"),
        }
    merged = {"policies": merged["policies"]}
    path.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8", newline="\n")
    cfg_file = base / "configs" / "policies.yaml" if root is not None else config_path()
    config = load_config(cfg_file)
    for policy, entry in merged["policies"].items():
        config["policies"][policy] = entry["params"]
    config["tuned"] = set(merged["policies"]) >= set(SPACES)
    config["sweep"] = sorted({e["sweep"] for e in merged["policies"].values()})
    header = cfg_file.read_text(encoding="utf-8").split("\ntuned:")[0]
    body = yaml.safe_dump(config, sort_keys=False)
    cfg_file.write_text(header + "\n" + body, encoding="utf-8", newline="\n")
