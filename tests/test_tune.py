"""The sweep: tuning seeds only, both outcome models in every score, and what it writes."""

import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml

from fairshare.data.registry import repo_root
from fairshare.eval.seeds import REPORTING_SEEDS, TUNING_SEEDS, SeedLeakError
from fairshare.policies.registry import BUILDERS
from fairshare.sweep import tune


def _fake(calls: list[tuple[str, str, int]]) -> Callable[..., dict[str, Any]]:
    def simulate(
        policy: str, family: str, seed: int, *, horizons: Sequence[int], params: dict[str, Any]
    ) -> dict[str, Any]:
        calls.append((policy, family, seed))
        regret = params["v"] * 100 + (10 if family == "lightgbm" else 0)
        return {"regret": {str(horizons[0]): regret}}

    return simulate


def test_the_score_averages_both_outcome_models_over_tuning_seeds():
    calls: list[tuple[str, str, int]] = []
    score = tune.objective("linear-thompson", {"v": 0.1}, simulate=_fake(calls))
    assert score == pytest.approx(15.0)
    assert {c[1] for c in calls} == {"lightgbm", "logistic"}
    assert {c[2] for c in calls} == set(TUNING_SEEDS[: tune.N_TUNING_SEEDS])


def test_a_reporting_seed_never_reaches_a_sweep():
    with pytest.raises(SeedLeakError):
        tune.objective(
            "linear-thompson", {"v": 0.1}, seeds=REPORTING_SEEDS[:1], simulate=_fake([])
        )


def test_every_swept_policy_exists_and_every_space_is_positive():
    assert set(tune.SPACES) <= set(BUILDERS)
    assert set(tune.TRIALS) == set(tune.SPACES)
    for space in tune.SPACES.values():
        for low, high in space.values():
            assert 0 < low < high


def test_vowpal_wabbit_gets_its_epsilon_as_a_flag():
    assert tune.to_params("vowpal-wabbit", {"epsilon": 0.01}) == {"explore": "--epsilon 0.01"}


def test_writing_a_full_sweep_marks_the_config_tuned_and_keeps_the_header(tmp_path: Path):
    (tmp_path / "configs").mkdir()
    shutil.copy(repo_root() / "configs" / "policies.yaml", tmp_path / "configs")
    result = {
        "name": "sweep-test",
        "policies": {
            p: {"params": tune.to_params(p, {k: lo for k, (lo, _) in s.items()})}
            for p, s in tune.SPACES.items()
        },
    }
    tune.write_sweep(result, root=tmp_path)
    text = (tmp_path / "configs" / "policies.yaml").read_text()
    assert text.startswith("# Each policy's exploration parameters")
    config = yaml.safe_load(text)
    assert config["tuned"] is True
    assert config["sweep"] == ["sweep-test"]
    assert config["policies"]["linucb"] == {"alpha": 0.005}
    assert config["policies"]["fixed-test"] == {"n_per_arm": 2221}
    assert (tmp_path / "results" / "sweep.json").exists()


def test_a_partial_sweep_leaves_the_config_untuned(tmp_path: Path):
    (tmp_path / "configs").mkdir()
    shutil.copy(repo_root() / "configs" / "policies.yaml", tmp_path / "configs")
    tune.write_sweep(
        {"name": "partial", "policies": {"linucb": {"params": {"alpha": 0.3}}}}, root=tmp_path
    )
    config = yaml.safe_load((tmp_path / "configs" / "policies.yaml").read_text())
    assert config["tuned"] is False


def test_a_later_partial_sweep_replaces_only_its_own_policies(tmp_path: Path):
    (tmp_path / "configs").mkdir()
    shutil.copy(repo_root() / "configs" / "policies.yaml", tmp_path / "configs")
    full = {
        "name": "first",
        "policies": {
            p: {"params": tune.to_params(p, {k: lo for k, (lo, _) in s.items()})}
            for p, s in tune.SPACES.items()
        },
    }
    tune.write_sweep(full, root=tmp_path)
    tune.write_sweep(
        {"name": "second", "policies": {"linucb": {"params": {"alpha": 0.3}}}}, root=tmp_path
    )
    config = yaml.safe_load((tmp_path / "configs" / "policies.yaml").read_text())
    assert config["tuned"] is True
    assert config["sweep"] == ["first", "second"]
    assert config["policies"]["linucb"] == {"alpha": 0.3}
    assert config["policies"]["linear-thompson"] == {"v": 0.005}
