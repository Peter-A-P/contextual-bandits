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
the same decisions, which a test checks for every policy. That test caught the first
neural-linear draft taking its initial weights from torch's global generator before seeding
it; the weights now come from the seed inside `torch.random.fork_rng`, and torch runs on one
thread.

## The policies so far

| Policy | Module | What it does | Its propensity |
|---|---|---|---|
| Uniform random | `uniform.py` | Every action with probability one over the number of actions | Exactly `1 / K` |
| Fixed test, then commit | `abtest.py` | Uniform for `n_per_arm * K` played rounds, then the arm with the highest observed mean for everyone. `n_per_arm` comes from the two-proportion formula at alpha 0.05 and 80% power for the two rates it is sized to tell apart; on Hillstrom those are the best two arms' observed visit rates. No correction for three arms | `1 / K` while testing, then one |
| Epsilon-greedy | `egreedy.py` | The best per-action ridge estimate with probability `1 - epsilon`, uniform otherwise | `1 - epsilon` shared by the tied best, plus `epsilon / K` on every action; never below `epsilon / K` |
| LinUCB (disjoint) | `linucb.py` | The highest `mean + alpha * sqrt(x^T A^-1 x)` per action (Li, Chu, Langford and Schapire, 2010) | One, or one over the tied actions. Its own log is the least evaluable afterwards: an action it never takes has no support |
| Bernoulli Thompson sampling | `thompson.py` | Beta posterior per action, context ignored | See below |
| Linear Thompson sampling | `thompson.py` | Gaussian posterior per action on a ridge model; the score at `x` is normal with mean `x^T A^-1 b` and variance `v^2 x^T A^-1 x`, drawn directly | See below |

| Neural-linear Thompson sampling | `neural.py` | A small network (two hidden layers, 32 and 16 wide) learns a representation; a Bayesian linear head per action on it is sampled as in linear Thompson sampling (Riquelme, Tucker and Snoek, 2018). Retrained on everything seen at rounds that double from 500, after which the head is rebuilt from the whole history in the new representation | As Thompson sampling, below |

The linear policies share `linear.py`: per-action ridge regression with an intercept, the
inverse of `A` kept and updated by Sherman-Morrison, checked against a direct solve.

## Thompson sampling's propensity

Textbook Thompson sampling takes one posterior draw per action and plays the winner. The
probability of that choice has no closed form. Here each decision takes `n_draws` posterior
draws (256 by default, at least 100), states how often each action wins across them, and
then samples the action from that distribution. That is a different randomised policy from
the textbook one, but a fully specified one, and its propensities are exact. As `n_draws`
grows it converges to the textbook policy. At 256 draws each stated probability is a
frequency whose standard error is at most about three percentage points (`sqrt(0.25 / 256)`)
around the textbook policy's. An action that wins none of the draws has probability
zero on that decision, which off-policy evaluation of a later policy has to respect.

Still to come in week 2: Vowpal Wabbit's `--cb_explore_adf`.

## Replay on real responses

`fairshare.env.replay` is the rejection-sampling replay of Li, Chu, Langford and Wang
(2011). The policy sees the uniform log in order and chooses on every row; a row is kept
only when its choice agrees with the logged action, and only then does it see the reward
and learn. Because the log was uniform, the kept rows are an unbiased sample of what the
policy would have met, and about one row in K is kept (a third on Hillstrom). A log whose
propensities are not all `1 / K` is refused. The toy test replays a fixed policy with a
known value of 0.55 on 60,000 rows and checks the value within three standard errors and
the kept share within a percentage point of a third.
