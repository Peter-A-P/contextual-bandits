# Policies

Every policy implements one interface (`fairshare.policies.base`):

- `act(context) -> Decision`, where a `Decision` is the action, its propensity, and the
  whole distribution over actions it was drawn from;
- `update(context, action, reward)`, called with the reward of an action the policy took.

A policy that cannot state the probability of its choice does not implement the interface.
The action is always drawn from the stated distribution by `base.draw`, which refuses a
distribution that does not sum to one, so the logged propensity is the true probability of
the choice, not an estimate of it. A test draws twenty thousand actions from a stated
distribution and checks the frequencies, and another checks every policy's every decision.

Each policy draws from its own seeded generator; the same seed and the same rewards give
the same decisions, which a test checks for every policy.

## The policies so far

| Policy | Module | What it does | Its propensity |
|---|---|---|---|
| Uniform random | `uniform.py` | Every action with probability one over the number of actions | Exactly `1 / K` |
| Epsilon-greedy | `egreedy.py` | The best per-action ridge estimate with probability `1 - epsilon`, uniform otherwise | `1 - epsilon` shared by the tied best, plus `epsilon / K` on every action; never below `epsilon / K` |
| LinUCB (disjoint) | `linucb.py` | The highest `mean + alpha * sqrt(x^T A^-1 x)` per action (Li, Chu, Langford and Schapire, 2010) | One, or one over the tied actions. Its own log is the least evaluable afterwards: an action it never takes has no support |
| Bernoulli Thompson sampling | `thompson.py` | Beta posterior per action, context ignored | See below |
| Linear Thompson sampling | `thompson.py` | Gaussian posterior per action on a ridge model; the score at `x` is normal with mean `x^T A^-1 b` and variance `v^2 x^T A^-1 x`, drawn directly | See below |

The linear policies share `linear.py`: per-action ridge regression with an intercept, the
inverse of `A` kept and updated by Sherman-Morrison, checked against a direct solve.

## Thompson sampling's propensity

Textbook Thompson sampling takes one posterior draw per action and plays the winner. The
probability of that choice has no closed form. Here each decision takes `n_draws` posterior
draws (256 by default, at least 100), states how often each action wins across them, and
then samples the action from that distribution. That is a different randomised policy from
the textbook one, but a fully specified one, and its propensities are exact. As `n_draws`
grows it converges to the textbook policy; at 256 the two choose with the same probabilities
to within a few percentage points. An action that wins none of the draws has probability
zero on that decision, which off-policy evaluation of a later policy has to respect.

Still to come in week 2: the fixed A/B test that commits, neural-linear Thompson sampling,
and Vowpal Wabbit's `--cb_explore_adf`.
