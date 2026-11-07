# Architecture

The figures behind [PLAN.md](../PLAN.md), drawn before the first line of code so the design
cannot be shaped to fit the result. Three views: the system, the three environments and the
claim each carries, and one decision through the cap and into the log. Nothing in them is
measured yet; the module names are the plan's.

## The system

![The Open Bandit Dataset and the Hillstrom email experiment are fetched with checksums and their licences quoted; the estimator settings are sealed before the on-policy truth is read; every policy sits behind one interface that records a propensity with each decision; the replay, the simulator and the off-policy estimators produce outcomes that one evaluator bootstraps; sweeps run on a rented Linux spot instance with a watchdog; the gate, the report and the static site follow.](architecture/system.svg)

Two public datasets, never committed, come in: the Open Bandit Dataset's 26 million logged
recommendations and the Hillstrom email experiment (`docs/data.md`). The fetch step checks
checksums and row counts and quotes the licences (`fairshare.data`); Hillstrom's URL, checksum
and schema are imported from project 01's `itx` package at `v0.1.0`, so both projects read
the same file. The OPE seal hashes the estimator settings before the on-policy truth column
can be read (`fairshare.ope.seal`). Every policy, from Thompson sampling and LinUCB to the
neural-linear policy, Vowpal Wabbit and the capped wrapper, implements one interface that
returns an action and its propensity (`fairshare.policies`); exploration parameters are swept
with Ray Tune and Optuna on a rented Linux spot instance that a watchdog terminates when idle
(`fairshare.sweep`). Three environments score the policies (`fairshare.ope`,
`fairshare.env`), one evaluator computes regret, the burden by segment, the detection lag and
the crossover with bootstrap intervals and paired deltas (`fairshare.eval`), and the outcomes
in `runs/` feed the online decision loop (FastAPI and Redis, with the propensity log, the
reward join and its latency; `fairshare.online`), the 03 gate's paired comparisons, and the
report and static site at bandits.peterparker.ca (`fairshare.report`, `fairshare.site`).

## Three environments

![The Open Bandit Dataset's uniform-random and Thompson sampling logs give the estimator error against on-policy truth, behind the seal; Hillstrom's randomised arms give a replay on real responses; the simulator fitted to Hillstrom under two outcome models gives exact regret, the burden by segment with the cap, the crossover and the detection lag after a sealed shift schedule; the replay checks the simulator's ranking of policies.](architecture/environments.svg)

Each environment carries a claim the others cannot. On the Open Bandit Dataset, the Thompson
sampling policy's value is estimated from the uniform-random logs, whose propensities are
exact, and compared with the click rate it earned on its own logs: the estimator error against
truth, for seven estimators per campaign, with the settings sealed first (`fairshare.ope`).
Hillstrom's three randomised arms (men's email, women's email, no email) give a replay reward
on real responses, scored only where the random assignment agrees with the policy
(`fairshare.env.replay`). The simulator fits two outcome models to Hillstrom, a LightGBM
T-learner and a logistic model, which give every customer a known expected reward under each
arm (`fairshare.env.simulator`); from those come exact regret and the crossover with a fixed
A/B test, the burden by segment with and without the cap, the cap's cost and each segment's
final policy quality, and the detection lag after a sealed shift schedule
(`fairshare.env.schedule`). The ranking check compares the simulator's ranking of policies
with the replay's, so a result the simulator alone produces is caught.

## One decision

![A customer's context reaches the base policy, which proposes a message with its probability; the cap wrapper checks the segment's running regret against its share and, over the cap, sends the current best estimate instead; the decision and its propensity are written to the log; the reward arrives later and is joined by decision id; the log is what any later off-policy evaluation reads.](architecture/one-decision.svg)

A customer's context (recency, purchase history, zip code type, new or returning, channel)
reaches the base policy, which proposes a message and its probability (`fairshare.policies`).
The cap wrapper checks the customer's segment: if its running regret per member is over the
stated multiple of the population's, it sends the current best estimate instead
(`fairshare.policies.capped`). The decision, with the message and its propensity, is written
to the decision log with an id (`fairshare.online.store`); the reward, a visit within two
weeks, arrives later and is joined by that id, and the update step moves the posterior and
the segment's regret (`fairshare.online.join`). Because every row carries its propensity, any
other policy can be evaluated later from the same log (`fairshare.ope`).
