"""A synthetic log whose target-policy value is known in closed form.

Contexts are drawn from a finite set with known probabilities, so the value of any policy is
a finite sum, ``V = sum_c p(c) sum_a pi(a|c) mu(c, a)``, rather than something estimated.
This is what the estimator tests are judged against (PLAN.md section 4, "Tests that matter").
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fairshare.ope.feedback import Float, Int, LoggedFeedback


@dataclass(frozen=True, slots=True)
class SyntheticProblem:
    """A finite contextual bandit with known logging and target policies.

    Attributes:
        context_prob: Shape (n_contexts,); the distribution contexts are drawn from.
        mean_reward: Shape (n_contexts, n_actions); the expected reward ``mu(c, a)``.
        logging: Shape (n_contexts, n_actions); the logging policy, strictly positive.
        target: Shape (n_contexts, n_actions); the policy to evaluate.
    """

    context_prob: Float
    mean_reward: Float
    logging: Float
    target: Float

    @property
    def true_value(self) -> float:
        """The target policy's expected reward per round, in closed form."""
        per_context = np.sum(self.target * self.mean_reward, axis=1)
        return float(np.dot(self.context_prob, per_context))

    def value_on(self, contexts: Int) -> float:
        """The target's value averaged over a given draw of contexts, also exact."""
        return float(np.mean(np.sum(self.target[contexts] * self.mean_reward[contexts], 1)))


def make_problem(
    *, n_contexts: int = 20, n_actions: int = 5, seed: int, skew: float = 2.0
) -> SyntheticProblem:
    """Draw a problem with a skewed logging policy and a different, sharper target.

    Args:
        n_contexts: Size of the context set.
        n_actions: Number of actions.
        seed: Seed for the draw.
        skew: How far the logging policy is from uniform; larger means larger weights.

    Returns:
        The problem, with click-like mean rewards between 0.01 and 0.3.
    """
    rng = np.random.default_rng(seed)
    context_prob = rng.dirichlet(np.ones(n_contexts))
    mean_reward = rng.uniform(0.01, 0.3, size=(n_contexts, n_actions))
    logging = _softmax(skew * rng.normal(size=(n_contexts, n_actions)))
    target = _softmax(4.0 * mean_reward / mean_reward.max(axis=1, keepdims=True) * 3.0)
    return SyntheticProblem(context_prob, mean_reward, logging, target)


@dataclass(frozen=True, slots=True)
class SyntheticLog:
    """A draw from a problem: the feedback, its contexts, and the true mean rewards."""

    feedback: LoggedFeedback
    contexts: Int
    true_q: Float


def draw_log(
    problem: SyntheticProblem, *, n_rows: int, seed: int, deterministic: bool = False
) -> SyntheticLog:
    """Log ``n_rows`` decisions under the logging policy.

    Args:
        problem: The problem to draw from.
        n_rows: Number of logged rounds.
        seed: Seed for contexts, actions and rewards.
        deterministic: Make each reward equal its mean instead of a Bernoulli draw, so that
            an estimator handed the true reward model has nothing left to estimate.

    Returns:
        The log, with ``true_q`` the true ``mu(c, a)`` on each row for every action.
    """
    rng = np.random.default_rng(seed)
    contexts = rng.choice(problem.context_prob.shape[0], size=n_rows, p=problem.context_prob)
    logging = problem.logging[contexts]
    cumulative = np.cumsum(logging, axis=1)
    action = (rng.random(n_rows)[:, None] > cumulative).sum(axis=1)
    action = np.minimum(action, logging.shape[1] - 1).astype(np.int64)
    rows = np.arange(n_rows)
    mean = problem.mean_reward[contexts, action]
    reward = mean.copy() if deterministic else (rng.random(n_rows) < mean).astype(np.float64)
    feedback = LoggedFeedback(
        action=action,
        reward=reward,
        pscore=logging[rows, action],
        target=problem.target[contexts],
    )
    return SyntheticLog(feedback, contexts.astype(np.int64), problem.mean_reward[contexts])


def _softmax(logits: Float) -> Float:
    shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
    out: Float = shifted / shifted.sum(axis=1, keepdims=True)
    return out
