# Architecture

Three figures of the repository as built: the system, the three environments and the claim
each carries, and one decision through the online loop into the log. The numbers they
produce are in the README, written by `fairshare report`.

## The system

![The Open Bandit Dataset and the Hillstrom email experiment are fetched with checksums and their licences quoted; the estimator settings are sealed before the on-policy truth is read; every policy sits behind one interface that records a propensity with each decision; the replay, the simulator and the off-policy estimators produce outcomes that one evaluator bootstraps; sweeps run on a rented Linux spot instance with a watchdog; the online loop, the 03 gate, the report and the site follow.](architecture/system.svg)

Two public datasets, never committed, come in: the Open Bandit Dataset's 26 million logged
recommendations and the Hillstrom email experiment (`docs/data.md`). The fetch step checks
checksums and row counts and quotes the licences; Hillstrom's URL, checksum and schema are
imported from project 01's `itx` package at `v0.1.0`, so both projects read the same file. The
OPE seal hashes the estimator settings before the on-policy truth column can be read. Every
policy, from Thompson sampling and LinUCB to the neural-linear policy, Vowpal Wabbit and the
forgetting policies for shifts, implements one interface that returns an action and its
propensity; parameters are tuned with Ray Tune and Optuna on tuning seeds and every reporting run is a Ray
task on a rented Linux spot instance that a watchdog powers off when idle. Three environments
score the policies, one evaluator computes regret, the burden by segment, the detection lag
and the crossover with bootstrap intervals over seeds, and the per-seed outcomes in
`results/runs/` feed the 03 gate's paired comparison and the report, which writes the README's
tables and the site's numbers. The online decision loop serves the chosen policy with its
propensity log.

Where it lives: `fairshare.data`, `fairshare.ope.seal`, `fairshare.policies`,
`fairshare.sweep`, `fairshare.ope`, `fairshare.env`, `fairshare.eval`, `fairshare.gate`,
`fairshare.online`, `fairshare.report`.

## Three environments

![The Open Bandit Dataset's uniform-random and Thompson sampling logs give the estimator error against on-policy truth, behind the seal; Hillstrom's randomised arms give a replay on real responses; the simulator fitted to Hillstrom under two outcome models gives exact regret, the burden by segment with the cap and two remedies, the crossover and the detection lag after a sealed shift schedule; the replay checks the simulator's ranking of policies.](architecture/environments.svg)

Each environment carries a claim the others cannot. On the Open Bandit Dataset, the Thompson
sampling policy's value is estimated from the uniform-random logs, whose propensities are
exact, and compared with the click rate it earned on its own logs: the estimator error against
truth, for seven estimators per campaign, with the settings sealed first. Hillstrom's three
randomised arms (men's email, women's email, no email) give a replay reward on real responses,
scored only where the random assignment agrees with the policy. The simulator fits two outcome
models to Hillstrom, a LightGBM T-learner and a logistic model, which give every customer a
known expected visit rate under each email; from those come exact regret and the crossover
with a fixed A/B test, the burden by segment for the plain policies, the cap and the two
remedies with what each costs, and the detection lag after a sealed shift schedule. The ranking
check compares the simulator's ranking of policies with the replay's, so a result only the
simulator produces is caught.

Where it lives: `fairshare.ope`, `fairshare.env.replay`, `fairshare.env.simulator`,
`fairshare.env.schedule`, `fairshare.eval`.

## One decision

![A request with a customer's context reaches the service, which reads linear Thompson sampling's statistics from Redis, draws 256 posterior samples from a random stream seeded by the decision id, and samples a message from the share of draws each message wins; the decision is written to the log with its propensity and the statistics' version; the reward arrives later, is joined by decision id exactly once, and updates the statistics in one optimistic transaction; the audit checks every propensity and every join before the log is used to evaluate any other policy.](architecture/one-decision.svg)

A `POST /decide` request carries a customer's twelve features. The service reads linear
Thompson sampling's statistics from Redis, draws 256 posterior samples from a random stream
seeded by the service seed and the decision id, and sends the message sampled from the share
of draws each message wins; that share is the propensity. The decision is written to the log
with the context, the message, the propensity, every message's probability and the version of
the statistics it used, so it can be recomputed later. The reward, a visit or not, arrives
through `POST /reward`, is joined by decision id exactly once (a second reward for one decision
is refused), and updates the statistics in one optimistic Redis transaction. Before the log is
trusted for evaluating any other policy, the audit checks that every propensity matches its
distribution and that every reward sent was joined once.

Where it lives: `fairshare.online.service`, `fairshare.online.store`, `fairshare.online.join`,
`fairshare.ope`.
