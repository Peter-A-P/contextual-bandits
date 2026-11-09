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

| Vowpal Wabbit | `vw.py` | `--cb_explore_adf -q sa` with epsilon 0.05 by default: a shared line of context features, one line per action, context crossed with action. The industrial baseline; reported runs call it in a Linux container | VW's probability mass function, renormalised in double precision and drawn from by `base.draw` |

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

Vowpal Wabbit needs `-q sa`: without the cross, its only action feature is the action's
name, so it can learn one best action for everyone but nothing contextual. A test checks
that it learns a best action that flips with the sign of the context.

## Replay on real responses

`fairshare.env.replay` is the rejection-sampling replay of Li, Chu, Langford and Wang
(2011). The policy sees the uniform log in order and chooses on every row; a row is kept
only when its choice agrees with the logged action, and only then does it see the reward
and learn. Because the log was uniform, the kept rows are an unbiased sample of what the
policy would have met, and about one row in K is kept (a third on Hillstrom). A log whose
propensities are not all `1 / K` is refused. The toy test replays a fixed policy with a
known value of 0.55 on 60,000 rows and checks the value within three standard errors and
the kept share within a percentage point of a third.

## Tuning: the sweep

`fairshare sweep tune` (`fairshare.sweep.tune`) chooses each policy's exploration parameter
on the rented machine with Ray Tune, Optuna's TPE sampler choosing the trials (seeded,
20261113 plus the policy's position). A trial's score is the policy's mean cumulative regret
at 50,000 rounds over five tuning seeds under **both** outcome models, so one parameter
serves both and neither model picks it alone. Every seed passes `check_tuning`, so no
reporting seed can reach a sweep.

| Policy | Parameter | Range searched (log scale) | Trials |
|---|---|---|---|
| Epsilon-greedy | `epsilon` | 0.002 to 0.3 | 30 |
| Linear Thompson sampling | `v` | 0.005 to 1 | 30 |
| LinUCB | `alpha` | 0.005 to 2 | 30 |
| Neural-linear Thompson | `v` | 0.005 to 1 | 16 |
| Vowpal Wabbit | `--epsilon` | 0.0002 to 0.3 (first swept from 0.002; its best sat at that edge) | 30 |

Uniform random has no parameter, the fixed test is sized by formula, and Bernoulli Thompson
sampling has a fixed Beta(1, 1) prior, so none of the three is swept. The best values go into
`configs/policies.yaml` with `tuned: true` and the sweep's name, and every trial into
`results/sweep.json`. The runner refuses reporting seeds until the file says `tuned: true`.

## The cap on a segment's burden

`fairshare.policies.capped.Capped` wraps any policy. It keeps each customer segment's running
rounds and regret; when a customer's segment is carrying more than `cap` times its fair share
of the regret so far (its burden ratio), it plays the mode of the inner policy's stated
distribution instead of letting it explore, with propensity one (or one over the ties), and
the inner policy still learns from the round. It applies after 1,000 rounds, before which the
ratios are noise. Only the simulator knows each round's regret, so it reports it to the
wrapper (`observe_regret`); a deployed cap would need an estimate, which is deferred.

The toy test: two segments of 20% and 80% with opposite best emails. Uncapped, linear Thompson
sampling leaves the small segment carrying 2.3 times its share over 20,000 rounds; at a cap of
1.5 it carries 1.50, and at 1.0 it carries 1.00. On the toy the cap also lowers total regret,
which is a property of the toy, not a claim.

### What the cap did on Hillstrom (rejected, 2026-11-08)

Run for linear Thompson sampling and LinUCB at caps of 1.5, 1.25 and 1.0, 200 reporting seeds
under both outcome models (the cap table in the README). It failed in both of the ways it
could:

- Under linear Thompson sampling every cap raised total regret (by 41 to 118 visits over 200k
  rounds, paired intervals above zero), raised the rural burden ratio from 1.16 to between
  1.25 and 1.31, and raised the rural customers' regret per round over the last tenth of the
  run from 4.6 to about 6.8 per 1,000 under LightGBM and from 1.6 to between 3.0 and 4.1
  under logistic. On the toy, the small segment's burden came from exploration it did not
  need; on Hillstrom it comes from the learner not yet knowing the smallest segment, and
  holding a segment to the current guess stops the learner from finding out.
- Under LinUCB the cap is inert, identical to the uncapped run on every seed: LinUCB's stated
  distribution already puts all its mass on one action (its exploration is in the bonus, not
  in randomness), so "play the mode" is what it does anyway.

A wrapper that changes only whether a segment may explore cannot help a policy that explores
by optimism, and hurts one that explores by sampling when the burden comes from too little
knowledge. Any remedy has to give the burdened segment more information, not less.

### The remedies run instead

`fairshare.policies.remedies` holds two, run for linear Thompson sampling on the reporting
seeds under both outcome models with the swept `v`, not retuned:

- `BySegment`: one independent copy of the policy per zip code type, each seeded from the
  run's seed and its segment (`segment_seed`) and learning only from its own customers. It
  needs no regret signal, so unlike the cap it could be deployed as it is. On the two-segment
  toy it lowers both the small segment's burden and total regret.
- `Floor`: one model, and while a segment carries more than its fair share (trigger 1.0,
  after 1,000 rounds of warm-up) its distribution is mixed with uniform at a share of 5% or
  20%: `(1 - epsilon) * inner + epsilon / 3`. Every action then has propensity at least
  `epsilon / 3`, and the stated distribution is the one drawn from. It reads the simulator's
  regret, as the cap does.

Both floors and the trigger were chosen before the runs, not swept.

Result (2026-11-08, 200 reporting seeds, both outcome models; the remedy table in the
README): both remedies are rejected with the cap.

- One model per zip code type raised regret by about 220 visits over 200k rounds and the
  rural burden ratio from 1.16 to 1.43 (LightGBM) and 1.52 (logistic). The shared model
  pools what all three segments teach it, and the rural copy, alone with 15% of the
  customers, learns more slowly.
- The 5% floor raised regret by 93 and 95 visits and the rural burden to 1.24 and 1.31; the
  20% floor by 612 and 573 visits. The trigger feeds itself: forced exploration is regret in
  that segment, so the segment stays over its share and the floor stays on, and the final
  regret includes the floor's own exploration. A floor that switches off after a fixed
  budget of exploration would avoid that loop; it was not run.

## Non-stationary policies and the shift runs

`fairshare.policies.nonstationary`, run by `fairshare shifts tune` and `fairshare shifts run`
(`fairshare.sweep.shifts`) through the sealed schedule in `fairshare.env.schedule`:

| Policy | How it forgets | Parameters |
|---|---|---|
| Thompson sampling, stationary | It does not | none |
| Discounted Thompson sampling | Every count decays by `gamma` each round | `gamma` |
| Sliding-window UCB | Only the last `window` rounds count | `window`, `c` |
| Thompson sampling with a change detector | A two-sided Page-Hinkley test per arm restarts every posterior when it fires | `delta`, `threshold` |

All four are context-free and run as one copy per zip code type (`remedies.BySegment`).
Stationary linear Thompson sampling runs beside them as the reference. The grid for each
parameter is fixed in `fairshare.sweep.shifts.GRID`; the choice is the grid point with the
lowest mean regret over five tuning seeds under both outcome models, under a tuning schedule
drawn from seed 20261115, never the sealed one (20261114). The chosen values go to
`configs/shifts.yaml` and every grid point to `results/shift-sweep.json`.

The sealed schedule: a quiet period from round 20,000 to the start of fatigue, in which any
detector restart is a false alarm; fatigue of the email best for the most customers, whose
effect over no email decays linearly by the drawn fraction over the drawn window; then, in one
zip code type, the best and second-best arms trade places. Its hash is in
`manifests/shift-schedule.sha256`, committed before any policy ran on it.

