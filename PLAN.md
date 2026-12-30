# Plan: Learn Which Message Works, While Sending It

**Written:** 2026-11-07, before the first line of code. **Status:** approved 2026-11-07; every measurement
done and the results site built 2026-11-09; the title settled and the repository public
2026-12-25; the site live at bandits.peterparker.ca and `v0.1.0` released 2026-12-29, and
logged as shipped on peterparker.ca the same day. Section 11 is complete.
**Build:** four weeks of evenings and weekends plus one of slack; the weeks in section 6 are
relative, not dated, and start when the plan is approved. **Package:** `fairshare`
(section 13). **Repository:** `contextual-bandits`.
**Fed by:** 01 (the Hillstrom source, its checksum and schema, the known-propensity
discipline, and the uplift framing: 01 decides who to treat, this decides what to send), 03
(the gate runs the paired comparisons, with intervals from 02's conventions), 09 (the sealed
regime schedule, carried over as the sealed shift schedule here), 15 and 17 (the spot
instance and pod watchdog lessons). 04 only if a model is ever called, and none is in the
plan. **Feeds:** a later ranking project (an off-policy evaluation library tested against
truth, and a decision log that records propensities), 13 (the policy layer that would choose
among its message variants, deferred), 01 (the "who, then what" composition, deferred).

This is the portfolio's first project that learns a policy from its own outcomes. 01 decides
who to target from a finished experiment; this one decides which of several messages to send
each person while the experiment is still running, and publishes three things the textbook
regret curve leaves out: how wrong the offline estimate of a policy is when the truth is
known, who pays for the learning, and how long a learner takes to notice that the world has
changed.

---

## 1. What this produces

An organisation that sends one of several messages (a reminder, an offer, an outreach letter)
can learn which works for whom while it sends them, instead of running a fixed A/B test and
then committing. This project measures what that buys, on a real randomised email experiment
and on 26 million real logged recommendations: the reward a learning policy earns against a
fixed split and the sample size at which it starts to win, how far the standard off-policy
estimators are from the truth when the truth is known, which customer segments bear the cost
of exploration and what it costs to cap their share, and how many rounds each policy takes to
notice a sealed, unannounced change in which message works.

The numbers a stranger can check:

| Number | What it shows |
|---|---|
| Cumulative regret and mean reward per round for each policy (uniform, fixed A/B then commit, epsilon-greedy, Thompson sampling, linear Thompson sampling, LinUCB, a neural-linear Thompson policy, Vowpal Wabbit's contextual bandit) on the Hillstrom semi-synthetic simulator, at horizons of 10,000, 50,000 and 200,000 rounds, with 95% intervals over 200 seeds; the same policies' replay reward on Hillstrom's real randomised arms, with bootstrap intervals | Does learning while sending beat a fixed split, by how much, and does the simulator's ranking of policies agree with the replay on the real data |
| The crossover: the number of rounds after which each learning policy's cumulative reward exceeds a fixed A/B test sized for 80% power, with an interval over seeds | The sample size at which a bandit is worth its complexity; below it, run the A/B test |
| Estimator error against truth on the Open Bandit Dataset: the value of the Bernoulli Thompson sampling policy estimated from the uniform-random logs by IPS, self-normalised IPS, the direct method, doubly robust, self-normalised doubly robust, switch doubly robust and doubly robust with optimistic shrinkage, against that policy's own on-policy click rate, per campaign (All, Men's, Women's), as relative error with a bootstrap interval; estimator settings frozen and hashed before the truth is read | How far an offline estimate of a policy's value is from what the policy actually earned, measured rather than assumed; and whether the estimators can be told apart at all at this sample size |
| The cost of the wrong estimator: the policy each estimator would have chosen among the candidates, and the reward given up by that choice against the choice the truth makes | What picking IPS over doubly robust costs in clicks, in one chart |
| Who pays for exploration: each segment's share of cumulative regret against its share of the population (zip code type Rural, Suburban, Urban; new or returning customer; purchase channel), as a burden ratio with an interval, for every policy on the simulator | Whether the learning cost falls evenly or lands on one segment |
| The capped policy: the same burden ratios under a per-segment regret cap at 1.5, 1.25 and 1.0 times the population rate, the total reward the cap costs against the uncapped policy (paired, same seeds), and each segment's final policy quality (the reward of the policy it ends with) | What fairness of exploration costs in total, and whether protecting a segment from exploration leaves it with a worse learned message |
| Detection lag after sealed regime shifts: rounds from each shift to the point where most of the affected segment's decisions go to the new best message, and the regret paid inside that window, for stationary Thompson sampling, discounted Thompson sampling, sliding-window UCB and Thompson sampling with a change detector, with intervals over seeds; the shift schedule committed as a hash before any policy runs | How long a learner keeps sending the message that stopped working, and which design notices first |
| Decision latency p50 and p99 of the online loop (context in, message and propensity out, reward joined later) under a stated load, on a named rented machine | Whether this sits inside a send pipeline, and that the log it writes carries the propensities later evaluation needs |

Every number carries a 95% interval, every simulator number states the outcome model behind
it, and every price carries its date.

## 2. Design decisions

### 2.1 Three environments, each carrying a claim

| Environment | What it is | What it carries | What it cannot carry |
|---|---|---|---|
| **Open Bandit Dataset (OBD)**, real logs | ZOZOTOWN fashion recommendations, three campaigns (All items, Men's, Women's), three slots per impression, each campaign logged under both a uniform-random policy and a Bernoulli Thompson sampling policy, with the logging propensities recorded | Estimator error against truth: one policy's value estimated from the other policy's logs and compared with what it earned on its own logs. The replay reward of the learning policies on the uniform-random logs | Regret (the counterfactual click is never observed) and segment analysis (user features are anonymised codes with no meaning) |
| **Hillstrom replay**, real randomised experiment | 64,000 customers randomised equally into a men's email, a women's email or no email, with visit, conversion and spend over two weeks | The replay reward of each policy on real responses, by the rejection-sampling method: a policy's choice is scored only on the rounds where the random assignment agrees, so each pass keeps about a third of the rounds | Exact regret (the best arm for a person is not observed) |
| **Hillstrom simulator**, semi-synthetic | Outcome models fitted to Hillstrom per arm (LightGBM T-learner on 01's base learner with four settings made more conservative, since 01's own scored worse than the base rate out of fold (docs/simulator.md, 2026-11-07), and a logistic model as the second), giving each customer a known expected visit rate under each email; customers drawn from the empirical rows | Exact regret, the burden ratio by segment, the cap's cost, the crossover sample size, and the sealed regime shifts | Any claim that does not hold under both outcome models. Every simulator number is reported under both, and the replay is the check that the simulator's ranking of policies is not an artefact |

The simulator is the honesty risk of the whole project, so it is never the only evidence: a
policy ranking the simulator produces is reported beside the replay ranking on real
responses, and a result that flips between the two outcome models is reported as flipping.

### 2.2 Policies are written here, behind one interface

Every policy implements `act(context) -> (action, propensity)` and `update(context, action,
reward)`, and every decision records its propensity, which is the single property that makes
the log evaluable later. Uniform random and a fixed A/B test that commits after a sample sized
for 80% power to detect the effect it observes are the two incumbents. Epsilon-greedy,
Bernoulli Thompson sampling, linear Thompson sampling, LinUCB and a neural-linear Thompson
policy (a small network learns a representation, a Bayesian linear head on top supplies the
posterior) are written in NumPy and PyTorch on CPU. Vowpal Wabbit's `--cb_explore_adf` is the
industrial baseline, called through its Python bindings in a Linux container. RLlib is not
used for policies: its contextual-bandit algorithms lived in `rllib_contrib`, which a Ray pull
request of November 2024 removed (checked 2026-11-07, section 3.1); pinning an old Ray for
them would freeze the rest of the stack. Ray's job here is the sweeps (section 2.7).

### 2.3 Who pays for exploration, and what a cap costs

Regret is not spread evenly. A segment whose response differs most between messages loses
most while the policy is still unsure, and a small segment is explored for longer because its
posterior narrows more slowly. The burden ratio for a segment is its share of cumulative
regret over its share of the population; 1.0 means it paid its share. The segments are
customer segments the data records (zip code type, new or returning, purchase channel), not
protected classes; the data has none, and the README says so in the caption of the table.
They stand for the question a public body would ask of an outreach programme: does the rural
caseload pay for the learning that benefits everyone.

The capped policy wraps any base policy: when a segment's running regret per member passes a
stated multiple of the population's, the wrapper sends that segment the current best estimate
greedily until the ratio falls back. Three caps are run (1.5, 1.25 and 1.0) and three numbers
come out of each: the burden ratios, the total reward the cap costs against the uncapped
policy on the same seeds, and each segment's final policy quality. The third is the trap the
plan names in advance: exploring a segment less can leave it with a worse message for good, so
the cost of the cap may move from the learning period to the long run rather than vanish.
Running regret per member uses the simulator's known expected rewards; the cap therefore runs
on the simulator only, and the README says that a deployed cap would need an estimate of
regret, which is listed as deferred.

Amended 2026-11-08, after the capped runs: the cap failed. Under linear Thompson sampling it
raised the rural burden ratio (1.16 to about 1.27), cost 41 to 118 visits over 200k rounds,
and roughly doubled the rural customers' late regret; under LinUCB it was inert, since
LinUCB's decision is already its mode (docs/policies.md). The burden comes from learning the
smallest segment too little, so two remedies that give it more information are run for
linear Thompson sampling instead, under both outcome models on the reporting seeds: one
model per zip code type (no regret signal needed, so deployable as is), and a uniform floor
of 5% or 20% mixed into a segment's distribution while it carries more than its fair share.
The floors and the trigger were set before the runs and not tuned. The same three numbers
come out of each: the burden ratios, the paired cost, and the final policy quality.

### 2.4 Estimator error is measured against truth, and the settings are sealed first

OBD is the rare dataset where off-policy evaluation can be checked: each campaign ran both
policies on comparable traffic, so the Thompson policy's value can be estimated from the
uniform logs and compared with the click rate it earned on its own logs. The dataset's authors
published this protocol; this project replicates it, adds intervals and the newer estimators,
and adds the cost-of-choice chart. Before the truth column is read, the estimator settings
(the reward model and its hyperparameters for DM and the DR family, the switch threshold, the
shrinkage parameter, the bootstrap seed) are written to `manifests/ope-seal.json` and its hash
committed; the loader refuses to return the on-policy logs' click column until the seal
exists, and the report prints the seal's hash beside the table. That stops the estimators
being tuned to the answer.

**The outcome accepted in advance:** click rates are around half a percent, so the intervals
may overlap and the estimators may be indistinguishable at this sample size. If they are,
the headline says so, and the number becomes the sample size at which they would separate,
computed from the observed variances.

### 2.5 Sealed regime shifts

The simulator runs a schedule of shifts that the policies are not told about: message fatigue
(one arm's effect decays by a stated fraction over a stated window), a swap (the best and
second-best arm trade places in one segment), and a quiet period with no shift, which measures
false alarms. The schedule is generated from a seed, written to `manifests/shift-schedule.json`
and committed as a hash before any policy runs, as 09 sealed its regime schedule; the
schedule file itself is committed after the runs, and a test checks it against the hash.
Detection lag is the number of rounds from a shift until more than half of the affected
segment's decisions go to the new best arm, reported with the regret paid in that window and
the false-alarm rate in the quiet period.

Amended 2026-11-08, before any shift run: the four policies are context-free, so each runs as
one copy per zip code type, which lets the swap in one segment be seen by that segment's copy;
stationary linear Thompson sampling with its swept parameter runs beside them for reference.
Their forgetting parameters (discount, window and exploration constant, detector tolerance
and threshold) are chosen on a fixed grid on the tuning seeds under a second schedule drawn
from its own seed by the same generator, so nothing is tuned on the sealed schedule. The lag
is counted among the customers whose best arm the shift changes, over their last 200
decisions; a policy that never gets there is reported as censored.

### 2.6 The crossover with a fixed A/B test

The incumbent practice is a fixed test, then commitment. For each learning policy the
crossover is the first round after which its cumulative reward stays above the fixed test's
on the same seeds, with an interval over seeds.

Amended 2026-11-08, after the first reporting runs: the fixed test spends its whole sample
(6,663 rounds) sending the three emails uniformly, so every learner is ahead of it from the
first 500 rounds on every seed, and the crossover as first defined is always the first grid
point. The question that separates the policies is the reverse one: whether the committed
fixed test catches up, on what share of seeds, and from which round. The README reports
both directions, the share of seeds on which the learner is still ahead at 200k rounds
(Wilson interval) and the median round from which the fixed test leads for good. Where the
fixed test catches up it is the better tool, and it also gives cleaner inference: the README states that the arm means a
bandit reports are biased by its own adaptive sampling, and that a team needing an unbiased
effect estimate should run the test.

### 2.7 Sweeps run on a rented CPU machine, not the laptop

Ray Tune with Optuna's search algorithm sweeps each policy's exploration parameters on the
simulator's tuning seeds, which are never used for a reported number; Ray's core runs the 200
reporting seeds in parallel. Ray's Windows support is beta and single-node, so the sweeps run
on one rented Linux spot instance (compute-optimised, 32 vCPU class, as 15 rented), in a
container, with a watchdog that terminates it when idle. The laptop runs tests and small
smoke runs only, and nothing timed is reported from it.

### 2.8 The online loop exists to log propensities

A small decision service (FastAPI, with Redis holding the policy's sufficient statistics and
the decision log) takes a context and returns a message and its propensity; a reward arrives
later and is joined by decision id. Its purpose is to show the shape a production loop must
have for any later evaluation to be honest, and to put one latency number on it. It runs in
Docker on the rented machine for the measurement; the demo is static and does not call it.

### 2.9 Out of scope, on purpose

- Any model-written message. A simulator cannot say how a person would respond to text it has
  never seen, so a generated arm would get a made-up reward; deferred, with 13 (section 12).
- Full reinforcement learning (sequences of actions with state). One decision per person per
  round is the problem the data supports.
- Slate optimisation across OBD's three slots as one decision. Slots are evaluated per slot,
  as the dataset's authors do.
- Protected attributes or any claim about discrimination in law. The segments are what the
  data records.
- A live deployment that sends anything to anyone.

## 3. Data

| Source | Size | What it gives | Access and terms |
|---|---|---|---|
| Open Bandit Dataset (Saito, Aihara, Matsutani and Narita, NeurIPS Datasets and Benchmarks 2021; ZOZO Research, research.zozo.com/data.html) | About 26 million logged impressions over 7 days: on the All campaign about 1.37 million under uniform random and 12.2 million under Bernoulli Thompson sampling (from the paper's statistics table), Men's and Women's campaigns separately; 80, 34 and 46 items; 3 slots; logging propensities recorded | Estimator error against truth; replay reward of learning policies on the uniform logs | CC BY 4.0 per the paper's terms-of-use section, which also describes it as for non-commercial research. The stricter reading is followed: research use, no redistribution, results and code published. Quoted in `docs/data.md` before the first fetch. A small sample ships in the Open Bandit Pipeline repository and is used for tests only |
| Hillstrom MineThatData email challenge (Kevin Hillstrom, 2008) | 64,000 customers, 12 columns, 3.8 MB; three equal randomised arms (Mens E-Mail, Womens E-Mail, No E-Mail); visit, conversion and spend | The replay, the simulator, the segments (zip code type Urban, Suburban, Rural; newbie; channel) | No formal licence; published for public use as a modelling challenge, with attribution. Not redistributed: the loader fetches it from the original URL and checks the SHA-256 that 01 recorded (`0e589332...`), so both projects provably read the same file. The source spells Suburban as `Surburban`; kept, as 01 does |

Nothing raw is committed. Loaders verify recorded checksums, check the row counts against the
paper's statistics table and 01's card, and write a manifest to `manifests/`. Hillstrom's
three-arm loader is new (01's keeps two arms by design, for a binary treatment), but its URL,
checksum, schema and encodings are imported from 01's `itx` package at its `v0.1.0` tag so the
two cannot drift.

### 3.1 Checked on 2026-11-07, before writing this plan

| Claim | Found | Consequence |
|---|---|---|
| OBD logs both policies per campaign with propensities | Confirmed: uniform random and Bernoulli Thompson sampling, per campaign, propensities in the logs; the Thompson policy's propensities are the authors' Monte Carlo estimates | The estimator-error table is possible as planned; the Monte Carlo propensities are named in the caption |
| OBD size and licence | About 26 million records over 7 days; CC BY 4.0, with the paper's own gloss "for non-commercial research purposes" | Followed the stricter reading; no redistribution |
| OBD user features | Anonymised codes | No segment analysis on OBD; segments come from Hillstrom only |
| Hillstrom fields and arms | Three equal randomised arms; zip code type Urban, Suburban, Rural; distributed by TensorFlow Datasets and scikit-uplift as well as the original URL | As planned; the original URL with 01's checksum is the source of record |
| RLlib still ships contextual bandits | Its LinUCB and linear Thompson sampling lived in `rllib_contrib`, which a pull request opened 2024-11-05 removes; maintainers advise pinning an old Ray to keep them. Which release dropped them was not confirmed | Policies written here; Ray used for Tune and parallel seeds only |
| Vowpal Wabbit Python wheels and maintenance | Still releasing on PyPI (9.11.x, a release with publish attestations dated 2026-09-23). Rechecked on PyPI's JSON API the same day, after the plan was written: 9.11.7, 9.11.8 and 9.11.9 all publish CPython 3.13 wheels for Windows (win_amd64), Linux (manylinux_2_28 x86_64 and aarch64) and macOS | Python 3.13 for this repository, as the rest of the portfolio uses; VW pinned to 9.11. The first reading (3.13 wheels not confirmed, so 3.12) was wrong and would have broken the `itx` dependency, which declares `requires-python >=3.13,<3.14` at `v0.1.0` |
| Open Bandit Pipeline (`obp`) maintenance | The official package's latest release could not be confirmed (a third-party snapshot lists 0.5.7); an unofficial fork `sb-obp` exists | `obp` is used as a cross-check of the estimators in a test, not as a dependency of the reported numbers; the estimators are written here and tested against it on the sample |
| Ray on Windows | Beta, single node, not for production | Sweeps on a Linux spot instance |
| OBD row counts against Table 1 (checked on the first conversion, after this plan was written) | Five of six files match to the row. The All campaign's Thompson log has 12,357,200 rows against Table 1's 12,168,084 (+189,116, 1.55%), in every arXiv version; the zip is "Open Bandit Dataset 1.0" of 2020-08-18. No gap, all seven days, all 80 items | The loader checks that file against its own committed count; `docs/data.md` states the difference, and the truth table states it beside the All campaign's on-policy click rate |

## 4. Methods and architecture

See `docs/architecture.md` for the diagrams. The package:

```
fairshare/
  data/       fetch.py (checksummed downloads), obd.py (per campaign and policy; refuses the
              on-policy click column until the OPE seal exists), hillstrom.py (three arms, URL,
              checksum and schema imported from itx), segments.py, manifest.py
  policies/   base.py (the act/update protocol; every decision carries its propensity),
              uniform.py, abtest.py (fixed test sized for power, then commit), egreedy.py,
              thompson.py (Bernoulli and linear), linucb.py, neural.py (neural-linear Thompson),
              vw.py (Vowpal Wabbit cb_explore_adf), nonstationary.py (discounted Thompson,
              sliding-window UCB, restart on a Page-Hinkley change detector), capped.py (the
              per-segment regret cap as a wrapper around any policy)
  env/        replay.py (rejection-sampling replay on uniform logs), simulator.py (fitted
              outcome models with known expected rewards; two model families), schedule.py
              (the sealed shift schedule and its hash)
  ope/        estimators.py (IPS, SNIPS, DM, DR, SNDR, switch-DR, DR-OS), seal.py, truth.py
              (on-policy value with its interval), error.py, choice.py (the cost of the wrong
              estimator)
  eval/       regret.py, burden.py (burden ratio by segment), lag.py (detection lag, false
              alarms), crossover.py, bootstrap.py (over seeds for the simulator, over rounds
              for the replay and OPE), paired.py (deltas refuse mismatched seeds or rounds)
  online/     service.py (FastAPI decision endpoint), store.py (Redis state and the decision
              log), join.py (reward join by decision id), bench.py (p50, p99 under load)
  sweep/      tune.py (Ray Tune with Optuna on tuning seeds only), runner.py (Ray tasks for the
              reporting seeds), watchdog.py (terminates an idle instance)
  gate/       outcomes files and specs for the 03 gate
  report/     tables, the regret and burden figures, the estimator-error chart, the site's JSON
  site/       the static explorer built by fairshare site
  cli.py      fairshare data fetch | seal | ope | replay | simulate | sweep | burden | shifts |
              crossover | serve | bench | gate | report | site
tests/        estimators on a synthetic log whose policy value is known in closed form (IPS
              unbiased, DR exact when the reward model is exact); estimators agree with obp on
              its sample to a stated tolerance; replay on a toy log recovers a known policy value
              and keeps the expected share of rounds; the seal refuses the truth column without a
              seal and with a changed one; the shift schedule matches its committed hash; regret
              arithmetic on a two-arm toy with known means; the capped wrapper holds every
              segment's ratio under the cap on a toy; every policy's propensities sum to one and
              every logged decision carries one; the online loop's reward join drops nothing on a
              replayed log; determinism by seed for every policy
docs/         architecture.md, data.md (licences quoted, counts, the checks above), policies.md,
              ope.md (each estimator and its assumptions), simulator.md (both outcome models, the
              calibration against held-out Hillstrom), rejected.md
```

### Tests that matter

The closed-form estimator test, written in week 1 before the first estimate on real data: a
synthetic log with known logging and target policies, on which IPS must be unbiased within its
interval and DR must be exact when handed the true reward model. The seal test: the OBD loader
refuses the on-policy click column with no seal and with a seal whose hash differs from the
committed one. The replay test on a toy log with a known answer. The propensity test, across
every policy. The schedule hash test. The capped-wrapper test. Determinism by seed, so that
every simulator number reproduces from one command.

## 5. Interfaces with the rest of the portfolio

| Project | What crosses the line |
|---|---|
| 01 | `itx` at `v0.1.0` is a dependency for Hillstrom's URL, checksum, schema and encodings. The simulator's T-learner follows 01's LightGBM recipe. 01's question is who to treat; this project's is what to send; the composition is deferred |
| 03 | The gate's `outcomes_file` adapter: paired per-seed outcomes for each learning policy against the fixed A/B test on the simulator, and per-round doubly robust contributions on OBD's uniform logs for each candidate policy against the logging policy, each with a stated delta. Amended 2026-11-09: 03's adapter takes graded booleans paired by item id (its docs/gate-adapter.md), so an item is one customer contact (a reporting seed and one of 1,000 rounds drawn once from seed 20261118) and its outcome is the visit; the same seed gives both sides the same customers and luck, so items pair. Linear Thompson sampling and Thompson sampling each go against the fixed test, one suite per outcome model, at a margin of 0.5 points fixed before the runs. OBD's doubly robust contributions are real-valued, not booleans, so that comparison is not passed through 03 and stays in `fairshare.ope` |
| 02 | Interval and paired-delta conventions, through 03 |
| 09 | The sealed-schedule idea, reused for the shift schedule. Nothing from 09's internal design |
| 04 | Not in the plan. Any future model-written message goes through `boundary` |
| 13 | Deferred: 13's message variants as arms, once a way to reward unseen text honestly exists |
| A ranking project | `fairshare.ope` as a versioned interface, tested against truth, and the decision-log shape with propensities |

## 6. Week by week

Relative weeks of evenings and weekends, in order; the build starts when the plan is approved.

| Week | Built | Done when |
|---|---|---|
| 1 | Licences quoted in `docs/data.md`; checksummed loaders for OBD (all three campaigns, both policies) and three-arm Hillstrom, row counts checked against the paper and 01's card; **the closed-form estimator test, before the first estimate**; the seven estimators; the seal and the loader that refuses without it; the seal committed; truth computed; the estimator-error table per campaign; the cost-of-choice chart | The estimator-error table in the README with intervals and the seal's hash beside it |
| 2 | The policy interface and every policy; the propensity test; the replay evaluator and its toy test; replay reward of every policy on Hillstrom and on OBD's uniform logs; the simulator under both outcome models, calibrated against held-out Hillstrom; the instance watchdog, then the first rented sweep; regret curves at three horizons over 200 seeds; the simulator-against-replay ranking check | Regret and replay tables in the README; the simulator's ranking compared with the replay's |
| 3 | Segments and the burden ratio for every policy; the capped wrapper and its test; caps at 1.5, 1.25 and 1.0 with the cost of each and the final policy quality per segment; the crossover against the fixed A/B test | The who-pays table, the cap's cost and the crossover in the README with intervals |
| 4 | The shift schedule sealed and hashed; the non-stationary policies; detection lag, regret in the window and false alarms; the online loop with the reward join and its latency on the rented machine; the 03 gate; `fairshare report` writes every table; the static site; `docs/rejected.md`; `v0.1.0`; repository public; the site live; the status flip logged on peterparker.ca | Every number in section 1 in the README with its interval; the site live |
| slack | One week | |

First to drop if behind: the neural-linear policy, then Vowpal Wabbit (the README says the
industrial baseline was not run), then the online loop's latency number (the loop and its
propensity log stay), then the Men's and Women's campaigns on OBD (All stays). None is in the
definition of done. Not droppable: the estimator-error table with its seal, the regret and
replay tables, the who-pays table with the cap's cost and the final policy quality, the
crossover, and the detection lag.

## 7. Cost

Prices as of 2026-11-07, from what 15 recorded on 2026-10-17 and 10-24: an AWS
compute-optimised spot instance of the 32 vCPU class (m6a.8xlarge) at about US$0.50 an hour,
plus its disk. No GPU is needed (the neural-linear policy is small and trains on CPU) and no
model vendor is called. The site is on the Azure Static Web Apps free tier.

| Item | Basis | US$ | CA$ |
|---|---|---:|---:|
| Simulator sweeps and reporting seeds | Ray Tune on tuning seeds, then 200 reporting seeds for about ten policies at three horizons under two outcome models, the burden runs at three caps, and the shift runs: about 10 instance hours | 5.00 | 6.75 |
| OBD estimation and replay | Seven estimators with bootstrap, three campaigns, and replay of every learning policy on the uniform logs; about 2 instance hours | 1.00 | 1.35 |
| Online loop benchmark | The same instance, about 1 hour | 0.50 | 0.70 |
| Disk and a snapshot for one month | | 1.50 | 2.00 |
| An instance left running (16 lost about US$15 to idle pods) | The watchdog from week 2; a reserve of | 1.00 | 1.35 |
| Demo site | Azure Static Web Apps free tier | 0 | 0 |
| **Total** | | **9.00** | **about 12** |

Expected range **CA$5 to 25**. The top of the range is the sweeps running three times as long as
estimated, which is what happened to 15's first estimate. If they run over, the 200 reporting
seeds go to 100 first (wider intervals, stated), then the second outcome model's sweeps are
narrowed to the policies the first model ranks top. Actual spend is recorded next to this
estimate when the bills arrive, never by editing the estimate.

The hard stop, set on 2026-11-07, is an AWS budget of US$30 a month (CA$40 at 1.35) on the
rented machine's spot and disk usage, alerting at 50, 80 and 100 percent, behind the watchdog,
the 12-hour lifetime cap and a spot price cap of US$0.60 an hour (docs/machines.md).

## 8. Handover and reuse

`fairshare` v0.1.0 at the end of week 4. `fairshare.ope` (seven estimators, the seal, the
truth comparison) and `fairshare.policies` (one interface, every decision with its propensity)
are dataset-agnostic: a third environment is a loader and a segment map. A ranking project
starts from the estimators and the decision-log shape; 13 starts from the policy interface if
its variants are ever made arms; 01 and this project compose through the simulator, which
already takes a "treated or not" mask.

## 9. Risks

| Risk | Handling |
|---|---|
| The simulator produces the result | Two outcome model families; every simulator number reported under both; the policy ranking checked against the replay on real responses; a result that flips is reported as flipping. `docs/simulator.md` shows the calibration against held-out Hillstrom |
| The estimators are indistinguishable on OBD | Accepted in advance (section 2.4); the headline becomes the sample size at which they would separate |
| Hillstrom is small for a bandit: the replay keeps about a third of 64,000 rounds per pass | Replay intervals by bootstrap over rounds; the replay is the check on the simulator's ranking, not the source of regret numbers |
| OBD's licence wording (CC BY 4.0 and "non-commercial research") | Stricter reading: no redistribution, no derived dataset, results and code published; quoted in `docs/data.md` before the first fetch |
| Hillstrom has no formal licence | As 01: fetched from the original URL, never redistributed, attribution in the README |
| The segments read as protected classes | The caption says they are customer segments the data records; no claim about discrimination is made; section 2.9 |
| The cap needs regret, which a deployment cannot observe | Said in the README; an estimated-regret cap is deferred |
| Ray on Windows; Vowpal Wabbit wheels | Sweeps in a Linux container on the rented instance; Python 3.13, VW pinned to 9.11, whose 3.13 wheels were confirmed on PyPI (section 3.1) |
| `obp` is not maintained | Not a dependency of any reported number; used in one cross-check test on its sample |
| The Thompson policy's propensities on OBD are Monte Carlo estimates | Named in the caption; the uniform-random logs (exact propensities) carry the estimates, the Thompson logs carry only the truth |
| An instance left running | The watchdog terminates an instance idle for thirty minutes, written before the first rental |
| The laptop tempts a shortcut | Tests and smoke runs only; nothing timed or reported comes from it |
| Employer boundary (Rule G) | A retail email experiment and fashion recommendations, public data and public problem statements only; outreach in the public sector is named as the shape of the question, not modelled on any programme. If the build drifts toward an internal design, stop and raise it |

## 10. Candidates for the rejected approach

1. **Plain IPS is good enough to choose a policy offline.** Expected: unbiased within its
   interval on OBD, but with an interval so wide on the Men's and Women's campaigns that it
   cannot rank the candidates, and the cost-of-choice chart shows the reward lost when it is
   trusted anyway; the doubly robust family narrows the interval at the price of a reward
   model.
2. **Equalising the burden of exploration is nearly free.** Expected: the 1.0 cap costs little
   total reward over the horizon, but the smallest segment (rural, about a sixth of the
   customers) ends with a worse learned message than uncapped, because it was explored less;
   the cost moves from the learning period to the long run.
3. **A neural policy beats linear Thompson sampling on tabular contexts.** Expected: worse
   regret for the first tens of thousands of rounds and level after, at many times the
   compute; on seven features the representation has nothing to learn that a linear model
   misses.

A fourth is measured as a by-product: stationary Thompson sampling adapting to a shift.
Expected: its detection lag grows with the time since the experiment started, because its
posterior has narrowed. Whichever produces the clearest evidence becomes `docs/rejected.md`.

## 11. Definition of done

- [x] OBD (three campaigns, both policies) and three-arm Hillstrom fetched by loaders with checksums, counts checked, licences quoted in `docs/data.md`, the 2026-11-07 checks recorded
- [x] The closed-form estimator test passing; seven estimators; the seal committed before the truth was read, its hash in the README
- [x] The estimator-error table per campaign with intervals, and the cost-of-choice chart
- [x] Every policy behind one interface, every decision with its propensity, the propensity test passing
- [x] Regret at three horizons on the simulator under both outcome models, 200 seeds, intervals; replay reward on Hillstrom and on OBD's uniform logs; the simulator-against-replay ranking check
- [x] The crossover against a fixed A/B test sized for power, per policy, with intervals
- [x] The burden ratio by segment for every policy; caps at 1.5, 1.25 and 1.0 with the cost of each and the final policy quality per segment
- [x] The sealed shift schedule with its hash test; detection lag, regret in the window and false alarms per non-stationary policy
- [x] The online loop with propensity logging and the reward join; its latency on a named rented machine
- [x] The 03 gate's paired comparisons
- [x] The static site live with the regret, burden and estimator-error figures
- [x] One rejected approach documented with evidence (`docs/rejected.md`)
- [x] Repository public, `v0.1.0` tagged
- [x] The status flip logged on peterparker.ca

## 12. Deferred

| Deferred | Kept so the door stays open |
|---|---|
| Model-written message variants (13's drafts as arms, through 04) | The policy interface takes any arm set; what is missing is an honest reward for unseen text, which a simulator cannot supply |
| "Who, then what": 01 chooses who is treated, this chooses the message | The simulator takes a treated mask; one run with 01's ranking as the mask |
| A cap on estimated rather than known regret, as a deployment would need | `capped.py` takes the regret source as an argument |
| Slate decisions across OBD's three slots | Per-slot propensities are kept in the loader's output |
| A live deployment on real traffic | The online loop and its propensity log are the shape it would take |
| A write-up: "who pays for the experiment" | The burden table, the cap's cost and the final policy quality are its three figures |

## 13. Name

**Learn Which Message Works, While Sending It**, from the portfolio's reserve list of
2026-10-31; a working title until Peter kept it as final on 2026-12-25. It names the outcome
and the mechanism. It does not carry a magnitude or the who-pays finding, and the portfolio's
naming test was not run on it. Repository `contextual-bandits` (searchable, plain). Package
`fairshare` (it names the cap, which is the part of the project nobody else publishes beside
a regret curve), demo `bandits.peterparker.ca`. The package and demo names were provisional
only in case the title changed, so they stay too.
