"""Every policy: propensities that are true probabilities, determinism by seed, and learning."""

from collections.abc import Callable

import numpy as np
import pytest

from fairshare.policies.abtest import FixedTest, sample_size_per_arm
from fairshare.policies.base import Decision, Policy, draw
from fairshare.policies.egreedy import EpsilonGreedy
from fairshare.policies.linear import RidgeArms
from fairshare.policies.linucb import LinUCB
from fairshare.policies.thompson import BernoulliThompson, LinearThompson
from fairshare.policies.uniform import Uniform

K, D = 3, 4

FACTORIES: dict[str, Callable[[int], Policy]] = {
    "uniform": lambda s: Uniform(K, seed=s),
    "fixed-test": lambda s: FixedTest(K, n_per_arm=100, seed=s),
    "egreedy": lambda s: EpsilonGreedy(K, D, epsilon=0.1, seed=s),
    "linucb": lambda s: LinUCB(K, D, alpha=1.0, seed=s),
    "bernoulli-ts": lambda s: BernoulliThompson(K, seed=s),
    "linear-ts": lambda s: LinearThompson(K, D, v=0.5, seed=s),
}
try:
    from fairshare.policies.neural import NeuralLinearThompson

    FACTORIES["neural-linear-ts"] = lambda s: NeuralLinearThompson(
        K, D, v=0.5, seed=s, first_fit=100, epochs=5
    )
except ImportError:  # torch is in the policies extra
    pass
try:
    from fairshare.policies.vw import VowpalWabbit

    FACTORIES["vowpal-wabbit"] = lambda s: VowpalWabbit(K, D, seed=s)
except ImportError:  # Vowpal Wabbit is in the policies extra
    pass
LEARNERS = [name for name in FACTORIES if name != "uniform"]


def _world(seed: int) -> tuple[np.ndarray, np.random.Generator]:
    rng = np.random.default_rng(seed)
    # Action 2 is best for every context; action 0 worst.
    return np.array([0.2, 0.4, 0.7]), rng


def _run(policy: Policy, rounds: int, seed: int) -> list[Decision]:
    means, rng = _world(seed)
    out = []
    for _ in range(rounds):
        x = rng.normal(size=D)
        d = policy.act(x)
        out.append(d)
        policy.update(x, d.action, float(rng.random() < means[d.action]))
    return out


@pytest.mark.parametrize("name", list(FACTORIES))
def test_every_decision_carries_the_probability_of_its_choice(name: str):
    for d in _run(FACTORIES[name](1), rounds=300, seed=2):
        assert d.probabilities.shape == (K,)
        assert d.probabilities.sum() == pytest.approx(1.0, abs=1e-12)
        assert (d.probabilities >= 0).all()
        assert 0.0 < d.propensity <= 1.0
        assert d.propensity == d.probabilities[d.action]


@pytest.mark.parametrize("name", list(FACTORIES))
def test_the_same_seed_gives_the_same_decisions(name: str):
    first = [d.action for d in _run(FACTORIES[name](7), rounds=200, seed=3)]
    second = [d.action for d in _run(FACTORIES[name](7), rounds=200, seed=3)]
    assert first == second


@pytest.mark.parametrize("name", LEARNERS)
def test_a_learning_policy_finds_the_best_action(name: str):
    decisions = _run(FACTORIES[name](11), rounds=1500, seed=4)
    late = [d.action for d in decisions[-500:]]
    assert np.mean(np.array(late) == 2) > 0.7


def test_the_stated_distribution_is_the_one_drawn_from():
    # The propensity is exact only if actions really come from the stated distribution.
    rng = np.random.default_rng(0)
    p = np.array([0.1, 0.6, 0.3])
    actions = np.array([draw(p, rng).action for _ in range(20_000)])
    freq = np.bincount(actions, minlength=3) / actions.size
    assert freq == pytest.approx(p, abs=0.012)


def test_a_distribution_that_does_not_sum_to_one_is_refused():
    with pytest.raises(ValueError, match="distribution"):
        draw(np.array([0.5, 0.4]), np.random.default_rng(0))


def test_epsilon_greedy_keeps_every_action_at_least_epsilon_over_k():
    policy = EpsilonGreedy(K, D, epsilon=0.3, seed=0)
    for d in _run(policy, rounds=200, seed=5):
        assert d.probabilities.min() >= 0.3 / K - 1e-12


def test_the_ridge_update_matches_a_direct_solve():
    rng = np.random.default_rng(9)
    model = RidgeArms(n_actions=1, n_features=D, ridge=2.0)
    xs = rng.normal(size=(50, D))
    ys = rng.normal(size=50)
    for x, y in zip(xs, ys, strict=True):
        model.update(model.features(x), 0, float(y))
    design = np.column_stack([xs, np.ones(50)])
    theta = np.linalg.solve(design.T @ design + 2.0 * np.eye(D + 1), design.T @ ys)
    probe = model.features(rng.normal(size=D))
    assert model.mean(probe)[0] == pytest.approx(probe @ theta, rel=1e-9)


def test_thompson_refuses_too_few_draws_to_state_a_propensity():
    with pytest.raises(ValueError, match="n_draws"):
        BernoulliThompson(K, seed=0, n_draws=1)


def test_the_sample_size_matches_the_textbook_value():
    # 0.10 against 0.15 at alpha 0.05 and 80% power: 686 per arm (Fleiss, without the
    # continuity correction).
    assert sample_size_per_arm(0.10, 0.15) == 686
    assert sample_size_per_arm(0.15, 0.10) == 686
    assert sample_size_per_arm(0.10, 0.15, power=0.9) > 686


def test_the_fixed_test_explores_uniformly_then_commits_to_the_best_observed_arm():
    policy = FixedTest(K, n_per_arm=200, seed=0)
    decisions = _run(policy, rounds=1200, seed=6)
    assert all(d.propensity == pytest.approx(1 / K) for d in decisions[:600])
    assert policy.committed == 2
    assert all(d.action == 2 and d.propensity == 1.0 for d in decisions[601:])


def test_vowpal_wabbit_learns_a_best_action_that_depends_on_the_context():
    vw = pytest.importorskip("fairshare.policies.vw")
    policy = vw.VowpalWabbit(2, 1, seed=0)
    rng = np.random.default_rng(0)
    hits = []
    for _ in range(4000):
        x = rng.normal(size=1)
        d = policy.act(x)
        best = int(x[0] > 0)
        policy.update(x, d.action, float(rng.random() < (0.8 if d.action == best else 0.2)))
        hits.append(d.action == best)
    assert np.mean(hits[-1000:]) > 0.8


def test_the_registry_builds_every_policy_from_the_committed_file():
    from fairshare.policies.registry import BUILDERS, load_config, make

    config = load_config()
    assert config["tuned"] in (True, False)
    for name in BUILDERS:
        policy = make(name, K, D, seed=0)
        assert isinstance(policy, Policy)
        assert policy.act(np.zeros(D)).probabilities.sum() == pytest.approx(1.0)


def test_the_fixed_test_in_the_file_is_sized_from_hillstroms_two_best_arms():
    import json

    from fairshare.data.registry import repo_root
    from fairshare.policies.registry import load_config

    rates = json.loads((repo_root() / "manifests" / "hillstrom.json").read_text())
    visit = sorted(rates["visit_rate_per_arm"].values(), reverse=True)
    expected = sample_size_per_arm(visit[0], visit[1])
    assert load_config()["policies"]["fixed-test"]["n_per_arm"] == expected
