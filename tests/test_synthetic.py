"""The synthetic log is right before any estimator is judged against it."""

import numpy as np
import pytest

from fairshare.ope.feedback import LoggedFeedback
from fairshare.ope.synthetic import draw_log, make_problem


def test_the_closed_form_value_matches_running_the_target_policy():
    # Independent of every estimator: act with the target policy itself and average.
    problem = make_problem(seed=0)
    rng = np.random.default_rng(1)
    n = 400_000
    contexts = rng.choice(problem.context_prob.size, size=n, p=problem.context_prob)
    cumulative = np.cumsum(problem.target[contexts], axis=1)
    actions = np.minimum((rng.random(n)[:, None] > cumulative).sum(1), cumulative.shape[1] - 1)
    rewards = rng.random(n) < problem.mean_reward[contexts, actions]
    se = rewards.std() / np.sqrt(n)
    assert abs(rewards.mean() - problem.true_value) < 4 * se


def test_logged_propensities_are_the_logging_policy_and_the_actions_follow_it():
    problem = make_problem(seed=2)
    log = draw_log(problem, n_rows=200_000, seed=3)
    fb = log.feedback
    np.testing.assert_allclose(fb.pscore, problem.logging[log.contexts, fb.action])
    # The empirical action frequency in the most common context matches the logging policy.
    top = np.bincount(log.contexts).argmax()
    in_top = log.contexts == top
    freq = np.bincount(fb.action[in_top], minlength=problem.logging.shape[1]) / in_top.sum()
    np.testing.assert_allclose(freq, problem.logging[top], atol=0.01)


def test_target_and_logging_differ_so_the_test_has_teeth():
    problem = make_problem(seed=4)
    log = draw_log(problem, n_rows=50_000, seed=5)
    behaviour_value = float(np.mean(np.sum(problem.logging * problem.mean_reward, 1)))
    assert abs(problem.true_value - behaviour_value) > 0.01
    assert log.feedback.weight.max() > 3


def test_a_decision_without_a_usable_propensity_is_refused():
    with pytest.raises(ValueError, match="propensity"):
        LoggedFeedback(
            action=np.array([0, 1]),
            reward=np.array([1.0, 0.0]),
            pscore=np.array([0.5, 0.0]),
            target=np.full((2, 2), 0.5),
        )
