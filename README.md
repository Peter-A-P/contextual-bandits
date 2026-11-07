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

Nothing is measured yet. The plan was written before the first line of code
([PLAN.md](PLAN.md)); these are the tables the build fills, by `fairshare report`.

**How wrong is the offline estimate?** Open Bandit Dataset: the Thompson sampling policy's
value estimated from the uniform-random logs, against the click rate it earned on its own logs.
Estimator settings sealed before the truth was read; the seal's hash is printed here.

<!-- ope-table:start -->
| Campaign | Estimator | Estimated click rate | On-policy click rate | Relative error (95% CI) |
|---|---|---|---|---|
| All | IPS, SNIPS, DM, DR, SNDR, switch-DR, DR-OS | | | |
| Men's | IPS, SNIPS, DM, DR, SNDR, switch-DR, DR-OS | | | |
| Women's | IPS, SNIPS, DM, DR, SNDR, switch-DR, DR-OS | | | |
<!-- ope-table:end -->

**Does learning while sending beat a fixed split?** Hillstrom semi-synthetic simulator, 200
seeds, under two outcome models; replay on Hillstrom's real randomised arms beside it.

| Policy | Regret at 10k rounds | at 50k | at 200k | Replay reward on real arms | Crossover with a fixed A/B test (rounds) |
|---|---|---|---|---|---|
| Uniform random | | | | | |
| Fixed A/B test, then commit | | | | | |
| Epsilon-greedy | | | | | |
| Thompson sampling | | | | | |
| Linear Thompson sampling | | | | | |
| LinUCB | | | | | |
| Neural-linear Thompson | | | | | |
| Vowpal Wabbit contextual bandit | | | | | |

**Who pays for the learning?** Each segment's share of regret over its share of customers (1.0
is its fair share), uncapped and under a per-segment cap, with what the cap costs. The segments
are customer segments the data records, not protected classes.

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
