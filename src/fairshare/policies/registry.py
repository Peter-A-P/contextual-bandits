"""Every policy by name, built from a parameter file.

``configs/policies.yaml`` holds each policy's exploration parameters and says whether they
were tuned. Until the sweep has run on the tuning seeds (PLAN.md section 2.7) they are the
untuned defaults written there, and anything run with them is a smoke run, not a result.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from fairshare.data.registry import repo_root
from fairshare.policies.abtest import FixedTest
from fairshare.policies.base import Policy
from fairshare.policies.egreedy import EpsilonGreedy
from fairshare.policies.linucb import LinUCB
from fairshare.policies.thompson import BernoulliThompson, LinearThompson
from fairshare.policies.uniform import Uniform

Builder = Callable[[int, int, int, dict[str, Any]], Policy]


def _neural(k: int, d: int, seed: int, p: dict[str, Any]) -> Policy:
    from fairshare.policies.neural import NeuralLinearThompson

    return NeuralLinearThompson(k, d, seed=seed, **p)


def _vw(k: int, d: int, seed: int, p: dict[str, Any]) -> Policy:
    from fairshare.policies.vw import VowpalWabbit

    return VowpalWabbit(k, d, seed=seed, **p)


#: Name to builder, in the order the README's tables list them.
BUILDERS: dict[str, Builder] = {
    "uniform": lambda k, d, s, p: Uniform(k, seed=s),
    "fixed-test": lambda k, d, s, p: FixedTest(k, seed=s, **p),
    "epsilon-greedy": lambda k, d, s, p: EpsilonGreedy(k, d, seed=s, **p),
    "thompson": lambda k, d, s, p: BernoulliThompson(k, seed=s, **p),
    "linear-thompson": lambda k, d, s, p: LinearThompson(k, d, seed=s, **p),
    "linucb": lambda k, d, s, p: LinUCB(k, d, seed=s, **p),
    "neural-linear": _neural,
    "vowpal-wabbit": _vw,
}


def config_path() -> Path:
    """The committed parameter file."""
    return repo_root() / "configs" / "policies.yaml"


def load_config(path: Path | None = None) -> dict[str, Any]:
    """The parameter file, checked to name every policy and nothing else."""
    config: dict[str, Any] = yaml.safe_load((path or config_path()).read_text("utf-8"))
    names = set(config["policies"])
    if names != set(BUILDERS):
        msg = f"configs name {sorted(names ^ set(BUILDERS))} differently from the registry"
        raise ValueError(msg)
    return config


def make(
    name: str,
    n_actions: int,
    n_features: int,
    seed: int,
    params: dict[str, Any] | None = None,
) -> Policy:
    """Build one policy; ``params`` defaults to the parameter file's entry."""
    if params is None:
        params = dict(load_config()["policies"][name] or {})
    return BUILDERS[name](n_actions, n_features, seed, params)
