# Learn Which Message Works, While Sending It

An organisation that sends one of several messages can learn which works for whom while it
sends them, instead of running a fixed A/B test and then committing. This project measures
what that buys, on a real randomised email experiment and on 26 million real logged
recommendations: how much a learning policy earns against a fixed split and the sample size at
which it starts to win, how far the standard off-policy estimators are from the truth when the
truth is known, which customer segments pay for the exploration and what it costs to cap their
share, and how long each policy takes to notice that the message that worked has stopped
working.

Most bandit write-ups stop at a regret curve. This one adds the three things a team deciding
whether to run one needs to know: whether the offline estimate it will be shown before launch
can be trusted, whether the learning cost lands on one group of people, and how long the
learner keeps sending the wrong message after the world changes.

## Result

The first table is measured; the others are the tables the rest of the build fills. The plan
was written before the first line of code ([PLAN.md](PLAN.md)), and every table is written by
`fairshare report` from `results/`, never by hand.

**How wrong is the offline estimate?** Open Bandit Dataset: the Thompson sampling policy's
value estimated from the uniform-random logs, against the click rate it earned on its own logs.
Estimator settings sealed before the truth was read; the seal's hash is printed here.

<!-- ope-table:start -->
OPE seal `8b97312329783147dd741fcf2cfd91766bf3ee8488fd3aa9ae9671611bf52ee7` ([manifests/ope-seal.json](manifests/ope-seal.json)), committed before any Thompson sampling click was read.

| Campaign | Estimator | Estimated click rate (95% CI) | On-policy click rate (95% CI) | Relative error (95% CI) |
|---|---|---|---|---|
| All | IPS | 0.469% (0.440% to 0.501%) | 0.495% (0.491% to 0.499%) | -5.2% (-11.4% to +1.2%) |
| All | SNIPS | 0.469% (0.440% to 0.501%) | 0.495% (0.491% to 0.499%) | -5.3% (-11.4% to +1.1%) |
| All | DM | 0.468% (0.468% to 0.468%) | 0.495% (0.491% to 0.499%) | -5.5% (-6.2% to -4.8%) |
| All | DR | 0.468% (0.438% to 0.499%) | 0.495% (0.491% to 0.499%) | -5.6% (-11.7% to +0.8%) |
| All | SNDR | 0.468% (0.438% to 0.499%) | 0.495% (0.491% to 0.499%) | -5.6% (-11.7% to +0.8%) |
| All | Switch-DR | 0.466% (0.449% to 0.485%) | 0.495% (0.491% to 0.499%) | -5.9% (-9.4% to -2.1%) |
| All | DR-OS | 0.466% (0.451% to 0.482%) | 0.495% (0.491% to 0.499%) | -5.9% (-9.0% to -2.6%) |
| Men's | IPS | 0.601% (0.556% to 0.647%) | 0.674% (0.666% to 0.682%) | -10.9% (-17.6% to -4.1%) |
| Men's | SNIPS | 0.612% (0.567% to 0.659%) | 0.674% (0.666% to 0.682%) | -9.2% (-16.1% to -2.4%) |
| Men's | DM | 0.615% (0.615% to 0.616%) | 0.674% (0.666% to 0.682%) | -8.8% (-9.8% to -7.7%) |
| Men's | DR | 0.613% (0.568% to 0.658%) | 0.674% (0.666% to 0.682%) | -9.1% (-16.0% to -2.4%) |
| Men's | SNDR | 0.613% (0.567% to 0.659%) | 0.674% (0.666% to 0.682%) | -9.1% (-16.1% to -2.3%) |
| Men's | Switch-DR | 0.593% (0.556% to 0.630%) | 0.674% (0.666% to 0.682%) | -12.1% (-17.7% to -6.6%) |
| Men's | DR-OS | 0.611% (0.580% to 0.642%) | 0.674% (0.666% to 0.682%) | -9.4% (-13.9% to -4.8%) |
| Women's | IPS | 0.641% (0.603% to 0.682%) | 0.638% (0.632% to 0.643%) | +0.5% (-5.2% to +7.2%) |
| Women's | SNIPS | 0.641% (0.603% to 0.682%) | 0.638% (0.632% to 0.643%) | +0.4% (-5.3% to +7.0%) |
| Women's | DM | 0.637% (0.636% to 0.637%) | 0.638% (0.632% to 0.643%) | -0.2% (-1.0% to +0.7%) |
| Women's | DR | 0.635% (0.598% to 0.676%) | 0.638% (0.632% to 0.643%) | -0.4% (-6.1% to +6.1%) |
| Women's | SNDR | 0.635% (0.598% to 0.676%) | 0.638% (0.632% to 0.643%) | -0.4% (-6.1% to +6.1%) |
| Women's | Switch-DR | 0.645% (0.610% to 0.678%) | 0.638% (0.632% to 0.643%) | +1.0% (-4.5% to +6.5%) |
| Women's | DR-OS | 0.636% (0.611% to 0.660%) | 0.638% (0.632% to 0.643%) | -0.4% (-4.2% to +3.7%) |

- All: 1,374,327 uniform-random rows (4,768 clicks) against 12,357,200 Thompson sampling rows; largest weight 19.6, effective sample 16% of rows; reward model held-out AUC 0.683. Of the 21 pairs of estimators, 0 can be told apart by the paired interval of their absolute errors.
- Men's: 452,949 uniform-random rows (2,321 clicks) against 4,077,727 Thompson sampling rows; largest weight 10.7, effective sample 25% of rows; reward model held-out AUC 0.652. Of the 21 pairs of estimators, 4 can be told apart by the paired interval of their absolute errors.
- Women's: 864,585 uniform-random rows (4,163 clicks) against 7,765,497 Thompson sampling rows; largest weight 12.6, effective sample 20% of rows; reward model held-out AUC 0.659. Of the 21 pairs of estimators, 0 can be told apart by the paired interval of their absolute errors.
- The All campaign's Thompson sampling log has 12,357,200 rows where the paper's Table 1 says 12,168,084; the paper's own click rate for it is 0.50% (0.496% to 0.504%). See docs/data.md.
<!-- ope-table:end -->

What it says, read on 2026-11-07. On the Women's campaign every estimator lands within about
1% of the truth. On All they sit about 5% low, and on Men's about 9 to 12% low with every
interval excluding zero, IPS included, which is unbiased if its inputs are right. When the
estimators err together like that, the error is coming from what they share rather than from
the choice between them: the target is the production policy *replicated* from its starting
priors, and the policy that wrote the Thompson logs updated as the week went on. The choice of
estimator barely matters at this sample size. Of 21 pairs, none can be told apart on All or
Women's and four on Men's. That outcome was accepted in advance (PLAN.md section 2.4), and the
sample size at which they would separate is below. DM's narrow interval
is not precision: the bootstrap holds the reward model fixed (docs/ope.md).

**Would the estimate have deployed the better policy?** On OBD the two policies with an
on-policy truth are uniform random and Thompson sampling. Each estimator deploys Thompson
sampling when its estimate beats the uniform log's own click rate; a wrong choice gives up
the true gap between the two (docs/ope.md).

![Each estimator's estimated lift of Thompson sampling over uniform random, with its 95% interval, against the true lift (solid line, with its interval shaded) and zero (dashed), per campaign](docs/figures/cost-of-choice.svg)

<!-- choice-table:start -->
| Campaign | Uniform random click rate (95% CI) | True lift of Thompson sampling (95% CI) | Lowest estimated lift of the seven (95% CI) | Highest estimated lift (95% CI) | Estimators choosing the better policy | Largest share of replicates choosing wrongly | Clicks given up per 1,000 impressions, worst estimator (95% CI) |
|---|---|---|---|---|---|---|---|
| All | 0.347% (0.337% to 0.357%) | +42.8% (+38.5% to +47.1%) | DR-OS +34.4% (+30.8% to +38.2%) | IPS +35.3% (+27.2% to +43.8%) | 7 of 7 | 0.0% | 0.00 (0.00 to 0.00) |
| Men's | 0.512% (0.493% to 0.532%) | +31.6% (+26.5% to +37.2%) | Switch-DR +15.7% (+9.7% to +22.2%) | DM +20.1% (+15.6% to +24.8%) | 7 of 7 | 0.0% | 0.00 (0.00 to 0.00) |
| Women's | 0.482% (0.467% to 0.496%) | +32.5% (+28.4% to +36.9%) | DR +32.0% (+24.9% to +39.1%) | Switch-DR +33.9% (+27.6% to +40.4%) | 7 of 7 | 0.0% | 0.00 (0.00 to 0.00) |
<!-- choice-table:end -->

**How much data would tell the estimators apart?** The uniform-random rows at which a pair's
paired interval of absolute error would exclude zero, from the observed spread (docs/ope.md).
The range puts each end of the difference's interval in place of the difference; it is a
plug-in range, not a coverage-guaranteed interval. All 21 pairs are in `results/`.

<!-- separation-table:start -->
| Campaign | Uniform rows | Pairs apart now | Pairs apart within 10 times the rows | IPS vs DR (range) | IPS vs SNIPS (range) | DM vs DR (range) | DR vs DR-OS (range) |
|---|---|---|---|---|---|---|---|
| All | 1.4M | 0 of 21 | 4 of 21 | 3.8M (1.4M to unbounded) | 1.2B (1.4M to unbounded) | 22.2B (1.4M to unbounded) | 179.1M (1.4M to unbounded) |
| Men's | 453k | 4 of 21 | 9 of 21 | 100k (50k to 325k) | 57k (35k to 112k) | 150.3M (453k to unbounded) | 67.7M (453k to unbounded) |
| Women's | 865k | 0 of 21 | 0 of 21 | 404.9M (1.4M to unbounded) | 85.7M (865k to unbounded) | 230.5M (865k to unbounded) | 2.5B (865k to unbounded) |
<!-- separation-table:end -->

What these say, read on 2026-11-07. Every estimator, on every campaign, would have deployed
the better policy, in every bootstrap replicate: the true lift of Thompson sampling over
uniform random is 32 to 43%, far from zero. What they get wrong is the size of the gain. On
Men's the seven put it at 16 to 20% against a true 32%, and no estimator's interval reaches
the true value; a team sizing a launch on the offline number would expect between half and
two thirds of the extra clicks it got. On All they put it at about 35% against 43%. On
Women's they are right. The separating sample sizes say the same from the other side. On
All the seven estimators' relative errors span less than one percentage point (-5.9% to
-5.2%), and on Women's under 1.5 points; only the doubly robust pairs against IPS and SNIPS
on All would separate within about three times the rows, and the rest would need tens of
millions to billions of uniform-random impressions. Men's, where the errors span three
points, has four pairs apart now and nine within ten times its rows. On this data the choice
of estimator is not where most of the error is; the replication of the target policy is.

**Does learning while sending beat a fixed split?** Hillstrom semi-synthetic simulator, 200
seeds, under two outcome models; replay on Hillstrom's real randomised arms beside it.

<!-- regret-table:start -->
<!-- regret-table:end -->

**Does the simulator rank the policies as real responses do?** Replay on Hillstrom's
randomised arms (rejection sampling, about a third of rows kept) beside the simulator's visit
rate over a comparable number of rounds, under each outcome model.

<!-- replay-table:start -->
<!-- replay-table:end -->

**And on real recommendation logs?** Replay on the Open Bandit Dataset's All campaign uniform
log (80 items, about one row in 80 kept), with the parameters tuned on the Hillstrom
simulator, which were not chosen for this data.

<!-- obd-replay-table:start -->
<!-- obd-replay-table:end -->

**From when does learning beat the fixed test?** The round from which each policy's
cumulative expected visits stay above the fixed A/B test's (sized for 80% power, then
committed), on the same customers and the same luck. Below it, the fixed test is the better
tool, and it also gives the cleaner estimate: a bandit's reported arm means are biased by its
own adaptive sampling, so a team that needs an unbiased effect should run the test.

<!-- crossover-table:start -->
<!-- crossover-table:end -->

**Who pays for the learning?** Each segment's share of regret over its share of customers (1.0
is its fair share), uncapped and under a per-segment cap, with what the cap costs. The segments
are customer segments the data records, not protected classes.

<!-- burden-table:start -->
<!-- burden-table:end -->

Under the cap, for the policy the cap is run on:

| Segment | Share of customers | Burden ratio, uncapped | Burden ratio, cap 1.0 | Final policy quality, uncapped | Final policy quality, cap 1.0 |
|---|---|---|---|---|---|
| Rural | | | | | |
| Suburban | | | | | |
| Urban | | | | | |
| New customers | | | | | |
| Returning customers | | | | | |

**How long until it notices?** Rounds from a sealed, unannounced shift until most of the
affected segment gets the new best message.

| Policy | Detection lag, fatigue | Detection lag, swap | Regret in the window | False alarms, quiet period |
|---|---|---|---|---|
| Thompson sampling, stationary | | | | |
| Discounted Thompson sampling | | | | |
| Sliding-window UCB | | | | |
| Thompson sampling with a change detector | | | | |

**The decision loop's latency** and the cost of each run follow in the same shape, each with its
interval and its price date.

## What this does not do

It does not send anything to anyone. The email experiment is a published 2008 retail test and
the recommendations are a published log; regret, the burden by segment and the shifts are
measured on a simulator fitted to the email experiment, which is why every simulator number is
reported under two outcome models and checked against a replay on the real responses. The
segments are zip code type, new or returning, and purchase channel, not protected attributes,
and no claim about discrimination is made. The cap on a segment's share of the learning cost
uses regret the simulator knows and a deployment would have to estimate. And it does not use a
language model to write messages: a simulator cannot say how a person would answer text it has
never seen, so generated messages are left out on purpose.

## How it works

Every policy sits behind one interface and records the probability of every choice it makes,
which is what lets a log be evaluated later. Three environments carry different claims: the
Open Bandit Dataset's paired random and Thompson sampling logs give the estimator error against
truth, Hillstrom's randomised arms give a replay on real responses, and a simulator fitted to
Hillstrom gives exact regret, the burden by segment and the sealed shifts. The design, the
seals, the cap and the cost arithmetic are in [PLAN.md](PLAN.md); the figures are in
[docs/architecture.md](docs/architecture.md).

## Part of a portfolio

One of twenty projects on [peterparker.ca](https://peterparker.ca), each of which ends in a
measured result a stranger can reproduce from its repository with one command. This one reads
its email data exactly as
[Spend It Where It Changes the Outcome](https://github.com/Peter-A-P/intervention-targeting-engine)
does, which decides who to treat where this decides what to send, and runs its paired
comparisons through [AI Release Gate](https://github.com/Peter-A-P/ai-release-gate).

## How this was built

The design, the methodology and the judgement calls are Peter Parker's. AI coding assistants
were used for implementation. Every number in this repository is reproducible with one command,
and the plan was written before the first line of code so that the result could not be shaped
to fit.
