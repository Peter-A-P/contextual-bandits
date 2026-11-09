"""The 03 release gate's paired comparison of each learning policy against the fixed test.

Project 03's gate decides on graded boolean outcomes paired by item id (its
``docs/gate-adapter.md``). Here an item is one customer contact: a seed and a round, and its
outcome is whether that customer visited. Two policies on the same seed meet the same
customers and the same luck (``Simulator.run``), so an item is paired across the two sides.
``GATE_ROUNDS`` are 1,000 rounds of the 200,000 drawn once from ``GATE_SEED``, so the items
are spread over the whole run, learning period and all, on every reporting seed.

``fairshare gate run`` collects the visits on the rented machine; ``fairshare gate export``
writes the gate's spec and one side file per policy; the gate itself runs from 03's own
repository, which this one does not depend on.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from fairshare.env.simulator import FAMILIES, Family
from fairshare.eval.seeds import REPORTING_SEEDS, check_reporting

GATE_SEED = 20261118
N_GATE_ROUNDS = 1_000
HORIZON = 200_000
#: Non-inferiority margin in percentage points of visit rate, fixed before the runs.
DELTA_POINTS = 0.5
BASELINE = "fixed-test"
CANDIDATES = ("linear-thompson", "thompson")
GATE_ROUNDS: tuple[int, ...] = tuple(
    int(r)
    for r in np.sort(
        np.random.default_rng(GATE_SEED).choice(HORIZON, size=N_GATE_ROUNDS, replace=False)
    )
)


def gate_job(job: tuple[str, str, str, int], horizons: tuple[int, ...]) -> dict[str, Any]:
    """One policy's visits at ``GATE_ROUNDS`` on one seed (a Ray job)."""
    from fairshare.policies.registry import make
    from fairshare.sweep.runner import _world

    _, policy, family, seed = job
    sim, _ = _world(family)
    run = sim.run(make(policy, 3, sim.features.shape[1], seed), HORIZON, seed=seed)
    rounds = np.asarray(GATE_ROUNDS)
    return {
        "policy": policy,
        "family": family,
        "seed": seed,
        "gate_rounds": GATE_SEED,
        "visits": run.rewards[rounds].astype(int).tolist(),
    }


def jobs(seeds: tuple[int, ...] = REPORTING_SEEDS) -> list[tuple[str, str, str, int]]:
    """The baseline and every candidate on every reporting seed under both models."""
    chosen = check_reporting(seeds)
    return [
        ("gate", p, f, s) for p in (BASELINE, *CANDIDATES) for f in FAMILIES for s in chosen
    ]


def side(policy: str, runs: dict[Family, list[dict[str, Any]]], commit: str) -> dict[str, Any]:
    """One side file in the gate's ``SideFile`` shape; one suite per outcome model."""
    suites = {}
    for family, rs in runs.items():
        outcomes = {
            f"{r['seed']}-{t}": bool(v)
            for r in rs
            for t, v in zip(GATE_ROUNDS, r["visits"], strict=True)
        }
        suites[family] = {
            "suite": family,
            "outcomes": outcomes,
            "ungradeable_items": 0,
            "calls": len(outcomes),
            "latency_p50_ms": 0.0,
            "cost_usd": 0.0,
            "uncosted_calls": 0,
        }
    return {
        "label": f"fairshare/{policy}",
        "source": {"commit": commit, "simulator": "Hillstrom semi-synthetic, both models"},
        "suites": suites,
    }


def spec(candidate: str) -> str:
    """The gate's eval spec for one candidate against the fixed test."""
    lines = [
        "version: 1",
        f"name: fairshare-{candidate}-vs-{BASELINE}",
        f"delta_points: {DELTA_POINTS}",
        "suites:",
    ]
    for family in FAMILIES:
        lines += [f"  - key: {family}", f"    source: {{kind: outcomes_file, block: {family}}}"]
    return "\n".join(lines) + "\n"


def export(runs_dir: Path, out: Path) -> list[Path]:
    """The spec per candidate and the side file per policy, from the collected gate runs.

    The collected runs (``results/runs/gate-*.json``) are committed; the side files they make
    are about 6 MB each and are written to ``out``, which is not.
    """
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for policy in (BASELINE, *CANDIDATES):
        runs: dict[Family, list[dict[str, Any]]] = {}
        commit = ""
        for family in FAMILIES:
            data = json.loads((runs_dir / f"gate-{policy}-{family}.json").read_text("utf-8"))
            runs[family] = data["runs"]
            commit = data["commit"]
        path = out / f"side-{policy}.json"
        text = json.dumps(side(policy, runs, commit))
        path.write_text(text, encoding="utf-8", newline="\n")
        written.append(path)
    for candidate in CANDIDATES:
        path = out / f"spec-{candidate}.yaml"
        path.write_text(spec(candidate), encoding="utf-8", newline="\n")
        written.append(path)
    return written
