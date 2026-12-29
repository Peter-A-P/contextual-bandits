# Learn Which Message Works, While Sending It

An organisation that sends one of several messages can learn which works for whom while it
sends them, instead of running a fixed A/B test and then committing. This project measures
what that buys, on a real randomised email experiment and on 26 million real logged
recommendations: how much a learning policy earns against a fixed split and the sample size at
which it starts to win, how far the standard off-policy estimators are from the truth when the
truth is known, which customer segments pay for the exploration and what it costs to cap their
share, and how long each policy takes to notice that the message that worked has stopped
working.

The results, as a site: [bandits.peterparker.ca](https://bandits.peterparker.ca).

Most bandit write-ups stop at a regret curve. This one adds the three things a team deciding
whether to run one needs to know: whether the offline estimate it will be shown before launch
can be trusted, whether the learning cost lands on one group of people, and how long the
learner keeps sending the wrong message after the world changes.

## Result

The answer, in brief (each number is in a table below with its interval):

- **Learn while sending, but pick the learner by measurement.** Over 200,000 sends, linear
  Thompson sampling loses 1,020 and 437 expected visits to the best email under the two
  outcome models, against 1,393 and 826 for a fixed A/B test sized for 80% power. Neural-linear
  Thompson sampling and Vowpal Wabbit, as tuned here, lose more than the fixed test.
- **The simulator ranks the policies as real responses do** (rank correlation +0.98 and +1.00
  with the replay on Hillstrom's randomised arms), but the ranking does not carry over to the
  Open Bandit Dataset's 80 items, where the policies tuned on email do differently.
- **The offline estimate chose the better policy every time, and still understated it.** All
  seven estimators chose Thompson sampling over uniform random on all three campaigns; on the
  Men's campaign they put its lift at 16 to 20% against a true 32%.
- **The smallest segment pays more, and nothing tried here fixed that.** Rural customers, 15%
  of the list, carry 16% more than their share of the learning cost; a cap, one model per
  segment and an exploration floor each made it worse and cost visits.
- **A change detector notices a tiring email first**, in about 14,000 sends, with a false
  alarm about every 40,000 quiet sends; a learner that forgets nothing never notices.
- **The decision loop takes about 2 ms a decision** for one client, logs every propensity and
  lost none of 27,000 rewards.

The plan was written before the first line of code ([PLAN.md](PLAN.md)), and every table is
written by `fairshare report` from `results/`, never by hand.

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
| Policy | Outcome model | Regret at 10k rounds (95% CI) | Regret at 50k rounds (95% CI) | Regret at 200k rounds (95% CI) |
|---|---|---|---|---|
| Uniform random | LightGBM | 415 (414 to 415) | 2,072 (2,071 to 2,074) | 8,288 (8,285 to 8,290) |
| Uniform random | logistic | 384 (383 to 384) | 1,917 (1,915 to 1,918) | 7,665 (7,662 to 7,667) |
| Fixed A/B test, then commit | LightGBM | 296 (295 to 296) | 527 (526 to 527) | 1,393 (1,392 to 1,394) |
| Fixed A/B test, then commit | logistic | 266 (265 to 267) | 383 (376 to 397) | 826 (796 to 885) |
| Epsilon-greedy | LightGBM | 139 (131 to 148) | 399 (378 to 423) | 1,094 (1,054 to 1,137) |
| Epsilon-greedy | logistic | 109 (102 to 116) | 258 (236 to 281) | 573 (530 to 622) |
| Thompson sampling | LightGBM | 95 (92 to 99) | 341 (337 to 345) | 1,221 (1,217 to 1,226) |
| Thompson sampling | logistic | 68 (64 to 72) | 196 (191 to 203) | 629 (624 to 636) |
| Linear Thompson sampling | LightGBM | 142 (136 to 147) | 367 (356 to 379) | 1,020 (989 to 1,055) |
| Linear Thompson sampling | logistic | 108 (102 to 113) | 206 (194 to 219) | 437 (402 to 477) |
| LinUCB | LightGBM | 136 (128 to 145) | 420 (389 to 451) | 1,385 (1,270 to 1,504) |
| LinUCB | logistic | 107 (99 to 115) | 295 (265 to 327) | 925 (811 to 1,045) |
| Neural-linear Thompson | LightGBM | 232 (226 to 239) | 610 (598 to 623) | 1,520 (1,507 to 1,535) |
| Neural-linear Thompson | logistic | 204 (198 to 209) | 473 (460 to 486) | 939 (924 to 954) |
| Vowpal Wabbit contextual bandit | LightGBM | 152 (144 to 161) | 523 (492 to 557) | 1,742 (1,655 to 1,840) |
| Vowpal Wabbit contextual bandit | logistic | 118 (109 to 126) | 372 (339 to 407) | 1,137 (1,049 to 1,235) |

200 reporting seeds per row; regret is in expected visits.
<!-- regret-table:end -->

Every learner beats uniform random by a wide margin, and over 200k rounds linear Thompson
sampling loses the fewest visits under both outcome models (1,020 and 437), against 1,393 and
826 for the fixed test. Plain Thompson sampling, which ignores who the customer is, is best up
to 50k rounds and is overtaken after; the contextual policies need the volume to pay for
their extra parameters. Neural-linear and Vowpal Wabbit lose more than the fixed test at 200k
under both models, and LinUCB does under logistic and ties it under LightGBM, so "use a contextual bandit" is not a safe
default on its own: which one, and how it is tuned, decides whether it beats the test.

**Does the simulator rank the policies as real responses do?** Replay on Hillstrom's
randomised arms (rejection sampling, about a third of rows kept) beside the simulator's visit
rate over a comparable number of rounds, under each outcome model.

<!-- replay-table:start -->
| Policy | Replay visit rate on real responses (95% CI) | Rounds kept | Simulator, LightGBM, first 20k rounds (95% CI) | Simulator, logistic, first 20k rounds (95% CI) |
|---|---|---|---|---|
| Uniform random | 0.1467 (0.1465 to 0.1470) | 21,324 | 0.1464 (0.1460 to 0.1467) | 0.1467 (0.1464 to 0.1470) |
| Fixed A/B test, then commit | 0.1715 (0.1713 to 0.1717) | 21,322 | 0.1702 (0.1699 to 0.1706) | 0.1704 (0.1700 to 0.1708) |
| Epsilon-greedy | 0.1776 (0.1770 to 0.1782) | 21,337 | 0.1771 (0.1763 to 0.1779) | 0.1774 (0.1767 to 0.1780) |
| Thompson sampling | 0.1807 (0.1806 to 0.1809) | 21,308 | 0.1800 (0.1796 to 0.1804) | 0.1800 (0.1795 to 0.1804) |
| Linear Thompson sampling | 0.1785 (0.1782 to 0.1789) | 21,340 | 0.1775 (0.1770 to 0.1780) | 0.1781 (0.1775 to 0.1787) |
| LinUCB | 0.1768 (0.1759 to 0.1776) | 21,332 | 0.1773 (0.1765 to 0.1781) | 0.1773 (0.1765 to 0.1781) |
| Neural-linear Thompson | 0.1696 (0.1692 to 0.1701) | 21,333 | 0.1697 (0.1690 to 0.1703) | 0.1695 (0.1689 to 0.1701) |
| Vowpal Wabbit contextual bandit | 0.1751 (0.1742 to 0.1759) | 21,341 | 0.1754 (0.1745 to 0.1762) | 0.1758 (0.1749 to 0.1766) |

- LightGBM: Spearman rank correlation with the replay +0.98 over 8 policies; best in replay Thompson sampling, best in the simulator Thompson sampling.
- logistic: Spearman rank correlation with the replay +1.00 over 8 policies; best in replay Thompson sampling, best in the simulator Thompson sampling.
- The replay's interval is over row orders and the policy's own randomness on the same 64,000 customers, so it is conditional on those customers.
<!-- replay-table:end -->

The simulator ranks the eight policies as the replay on real responses does: Spearman +0.98
under LightGBM and +1.00 under logistic, the same best policy in all three. The replay keeps
about 21,000 rounds, so it checks the ranking early in a run, not at 200k rounds.

**And on real recommendation logs?** Replay on the Open Bandit Dataset's All campaign uniform
log (80 items, about one row in 80 kept), with the parameters tuned on the Hillstrom
simulator, which were not chosen for this data.

<!-- obd-replay-table:start -->
| Policy | Replay click rate, OBD All (95% CI) | Rounds kept | Seeds |
|---|---|---|---|
| Uniform random | 0.331% (0.312% to 0.348%) | 17,210 | 20 |
| Fixed A/B test, then commit | 0.331% (0.312% to 0.348%) | 17,210 | 20 |
| Epsilon-greedy | 0.463% (0.428% to 0.496%) | 17,210 | 20 |
| Thompson sampling | 0.358% (0.334% to 0.382%) | 17,186 | 20 |
| Linear Thompson sampling | 0.353% (0.338% to 0.367%) | 17,181 | 20 |
| LinUCB | 0.525% (0.494% to 0.559%) | 17,167 | 20 |
| Neural-linear Thompson | 0.370% (0.351% to 0.390%) | 17,174 | 20 |
| Vowpal Wabbit contextual bandit | 0.501% (0.434% to 0.564%) | 17,160 | 20 |
<!-- obd-replay-table:end -->

The ranking does not carry over. On 80 items with a click rate near 0.3%, LinUCB, Vowpal
Wabbit and epsilon-greedy earn 40 to 60% more clicks than uniform, while the two Thompson
policies tuned on Hillstrom barely beat it: with 80 arms and rare clicks their posteriors stay
wide and they keep exploring. The fixed test equals uniform random here because, sized for 80
items, it would need 177,680 rounds before committing and the replay keeps about 17,000. A
policy's parameters have to be tuned on data shaped like the deployment.

**From when does learning beat the fixed test?** The round from which each policy's
cumulative expected visits stay above the fixed A/B test's (sized for 80% power, then
committed), on the same customers and the same luck. Below it, the fixed test is the better
tool, and it also gives the cleaner estimate: a bandit's reported arm means are biased by its
own adaptive sampling, so a team that needs an unbiased effect should run the test.

<!-- crossover-table:start -->
| Policy | Outcome model | Learner ahead from, median rounds (95% CI) | Learner still ahead at 200k rounds, share of seeds (95% CI) | Fixed test ahead for good from, median rounds (95% CI) |
|---|---|---|---|---|
| Epsilon-greedy | LightGBM | 500 (500 to 500) | 91% (86% to 94%) of 200 | 17,500 (10,750 to 27,250), on 18 of 200 seeds |
| Epsilon-greedy | logistic | 500 (500 to 500) | 84% (79% to 89%) of 200 | 23,500 (19,000 to 28,500), on 31 of 200 seeds |
| Thompson sampling | LightGBM | 500 (500 to 500) | 100% (97% to 100%) of 200 | 8,000 (8,000 to 8,000), on 1 of 200 seeds |
| Thompson sampling | logistic | 500 (500 to 500) | 100% (97% to 100%) of 200 | 7,000 (7,000 to 7,000), on 1 of 200 seeds |
| Linear Thompson sampling | LightGBM | 500 (500 to 500) | 96% (92% to 98%) of 200 | 34,000 (23,500 to 41,500), on 9 of 200 seeds |
| Linear Thompson sampling | logistic | 500 (500 to 500) | 96% (92% to 98%) of 200 | 31,250 (22,000 to 36,000), on 8 of 200 seeds |
| LinUCB | LightGBM | 500 (500 to 500) | 73% (66% to 79%) of 200 | 33,000 (24,000 to 38,250), on 54 of 200 seeds |
| LinUCB | logistic | 500 (500 to 500) | 67% (60% to 73%) of 200 | 31,500 (25,000 to 41,000), on 66 of 200 seeds |
| Neural-linear Thompson | LightGBM | 500 (500 to 500) | 8% (5% to 13%) of 200 | 18,250 (16,000 to 19,000), on 184 of 200 seeds |
| Neural-linear Thompson | logistic | 500 (500 to 500) | 7% (4% to 11%) of 200 | 16,000 (15,500 to 17,750), on 186 of 200 seeds |
| Vowpal Wabbit contextual bandit | LightGBM | 500 (500 to 500) | 28% (23% to 35%) of 200 | 82,000 (48,000 to 103,500), on 143 of 200 seeds |
| Vowpal Wabbit contextual bandit | logistic | 500 (500 to 500) | 36% (29% to 42%) of 200 | 56,500 (38,000 to 90,500), on 129 of 200 seeds |

Medians are over the seeds where it happens within 200k rounds, intervals bootstrapped over those seeds; the share's interval is Wilson's.
<!-- crossover-table:end -->

The fixed test spends its first 6,663 rounds sending the three emails evenly, so every
learner is ahead of it from the first 500 rounds. The question is whether it stays ahead once
the test commits. Thompson sampling does on 199 of 200 seeds, and linear Thompson sampling on
96%. Neural-linear and Vowpal Wabbit, as tuned here, are overtaken on most seeds, typically
from 16,000 to 18,000 rounds for neural-linear. So a team with fewer than about 7,000 customers
to send to cannot even finish the fixed test, and a team with more should pick the learner by
this table, not by its name.

**Who pays for the learning?** Each segment's share of regret over its share of customers (1.0
is its fair share), uncapped and under a per-segment cap, with what the cap costs. The segments
are customer segments the data records, not protected classes.

<!-- burden-table:start -->
| Policy | Outcome model | Rural (15% of customers) | Suburban (45% of customers) | Urban (40% of customers) | New customers (50% of customers) | Returning customers (50% of customers) |
|---|---|---|---|---|---|---|
| Uniform random | LightGBM | 1.02 (1.02 to 1.02) | 0.98 (0.98 to 0.98) | 1.02 (1.02 to 1.02) | 0.94 (0.94 to 0.94) | 1.06 (1.06 to 1.06) |
| Uniform random | logistic | 1.05 (1.05 to 1.05) | 0.96 (0.96 to 0.96) | 1.02 (1.02 to 1.02) | 0.95 (0.95 to 0.95) | 1.05 (1.05 to 1.05) |
| Fixed A/B test, then commit | LightGBM | 0.77 (0.77 to 0.77) | 1.14 (1.13 to 1.14) | 0.93 (0.93 to 0.94) | 0.91 (0.91 to 0.91) | 1.09 (1.09 to 1.09) |
| Fixed A/B test, then commit | logistic | 0.66 (0.66 to 0.67) | 1.30 (1.30 to 1.31) | 0.79 (0.79 to 0.79) | 1.00 (0.99 to 1.00) | 1.00 (1.00 to 1.01) |
| Epsilon-greedy | LightGBM | 1.16 (1.11 to 1.21) | 0.99 (0.98 to 1.00) | 0.95 (0.94 to 0.97) | 0.93 (0.92 to 0.94) | 1.07 (1.06 to 1.08) |
| Epsilon-greedy | logistic | 1.24 (1.13 to 1.36) | 1.00 (0.96 to 1.03) | 0.91 (0.89 to 0.94) | 0.91 (0.89 to 0.92) | 1.09 (1.08 to 1.11) |
| Thompson sampling | LightGBM | 0.73 (0.73 to 0.74) | 1.16 (1.16 to 1.16) | 0.92 (0.92 to 0.92) | 0.90 (0.90 to 0.90) | 1.10 (1.10 to 1.10) |
| Thompson sampling | logistic | 0.55 (0.55 to 0.56) | 1.40 (1.40 to 1.41) | 0.72 (0.71 to 0.72) | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| Linear Thompson sampling | LightGBM | 1.16 (1.12 to 1.20) | 1.00 (0.99 to 1.01) | 0.94 (0.93 to 0.95) | 0.94 (0.93 to 0.95) | 1.06 (1.05 to 1.07) |
| Linear Thompson sampling | logistic | 1.16 (1.09 to 1.22) | 1.01 (0.98 to 1.04) | 0.93 (0.91 to 0.95) | 0.89 (0.87 to 0.91) | 1.11 (1.09 to 1.13) |
| LinUCB | LightGBM | 1.27 (1.16 to 1.38) | 0.98 (0.95 to 1.01) | 0.92 (0.90 to 0.95) | 0.93 (0.92 to 0.94) | 1.07 (1.06 to 1.08) |
| LinUCB | logistic | 1.38 (1.21 to 1.57) | 1.00 (0.95 to 1.05) | 0.86 (0.82 to 0.89) | 0.93 (0.91 to 0.95) | 1.07 (1.05 to 1.09) |
| Neural-linear Thompson | LightGBM | 0.93 (0.92 to 0.95) | 1.08 (1.07 to 1.09) | 0.94 (0.93 to 0.94) | 0.94 (0.93 to 0.95) | 1.06 (1.05 to 1.07) |
| Neural-linear Thompson | logistic | 0.90 (0.86 to 0.93) | 1.20 (1.19 to 1.21) | 0.81 (0.80 to 0.82) | 0.99 (0.98 to 1.00) | 1.01 (1.00 to 1.02) |
| Vowpal Wabbit contextual bandit | LightGBM | 1.06 (0.99 to 1.14) | 1.04 (1.01 to 1.07) | 0.93 (0.91 to 0.96) | 0.91 (0.90 to 0.93) | 1.09 (1.08 to 1.10) |
| Vowpal Wabbit contextual bandit | logistic | 0.96 (0.88 to 1.05) | 1.18 (1.14 to 1.21) | 0.81 (0.78 to 0.84) | 0.94 (0.92 to 0.95) | 1.06 (1.05 to 1.08) |

Burden ratio over 200k rounds, 95% CI over seeds: a segment's share of the regret over its share of the customers; 1.0 is its fair share.
<!-- burden-table:end -->

The smallest segment is where a contextual learner learns last. Rural customers, 15% of the
list, carry 16% more than their share of the regret under linear Thompson sampling and up to
38% more under LinUCB, while new customers carry at most their share under every policy. The
non-contextual policies push the cost the other way, onto suburban customers, because they
send everyone the email that suits the largest segment. One caution: the simulator
underpredicts rural visit rates (docs/simulator.md), so the rural figures are the ones to
check first against a real deployment.

**Does capping a segment's share help?** The cap stops the learner exploring on a customer
whose segment is over the cap (it plays the learner's current best guess instead), run for
linear Thompson sampling and LinUCB at caps of 1.5, 1.25 and 1.0 times the fair share.

<!-- cap-table:start -->
| Policy | Outcome model | Cap | Regret at 200k rounds (95% CI) | Cost of the cap, paired (95% CI) | Rural burden ratio (95% CI) | Final regret per 1,000 rural customers (95% CI) | Final regret per 1,000 suburban customers (95% CI) | Final regret per 1,000 urban customers (95% CI) |
|---|---|---|---|---|---|---|---|---|
| Linear Thompson sampling | LightGBM | none | 1,020 (989 to 1,055) |  | 1.16 (1.12 to 1.20) | 4.6 (4.5 to 4.9) | 4.1 (4.0 to 4.3) | 3.9 (3.7 to 4.1) |
| Linear Thompson sampling | LightGBM | 1.5 | 1,101 (1,044 to 1,164) | 80 (35 to 135) | 1.28 (1.19 to 1.40) | 6.8 (5.7 to 8.2) | 4.2 (4.0 to 4.4) | 4.1 (3.7 to 4.6) |
| Linear Thompson sampling | LightGBM | 1.25 | 1,085 (1,031 to 1,148) | 65 (16 to 119) | 1.28 (1.19 to 1.38) | 6.7 (5.6 to 8.0) | 4.3 (4.0 to 4.7) | 3.9 (3.7 to 4.1) |
| Linear Thompson sampling | LightGBM | 1 | 1,106 (1,051 to 1,169) | 85 (36 to 141) | 1.27 (1.18 to 1.37) | 6.9 (5.7 to 8.2) | 4.5 (4.2 to 4.9) | 4.0 (3.8 to 4.2) |
| Linear Thompson sampling | logistic | none | 437 (402 to 477) |  | 1.16 (1.09 to 1.22) | 1.6 (1.3 to 2.1) | 1.4 (1.2 to 1.6) | 1.3 (1.1 to 1.5) |
| Linear Thompson sampling | logistic | 1.5 | 478 (433 to 530) | 41 (10 to 77) | 1.25 (1.13 to 1.39) | 3.0 (2.0 to 4.2) | 1.4 (1.2 to 1.6) | 1.3 (1.1 to 1.5) |
| Linear Thompson sampling | logistic | 1.25 | 511 (458 to 569) | 74 (31 to 120) | 1.31 (1.17 to 1.46) | 3.9 (2.6 to 5.3) | 1.4 (1.3 to 1.6) | 1.3 (1.2 to 1.5) |
| Linear Thompson sampling | logistic | 1 | 555 (494 to 621) | 118 (61 to 181) | 1.27 (1.13 to 1.43) | 4.1 (2.8 to 5.7) | 1.7 (1.5 to 1.9) | 1.7 (1.3 to 2.1) |
| LinUCB | LightGBM | none | 1,385 (1,270 to 1,504) |  | 1.27 (1.16 to 1.38) | 9.2 (7.7 to 11.0) | 5.8 (5.3 to 6.3) | 5.8 (5.2 to 6.4) |
| LinUCB | LightGBM | 1.5 | 1,385 (1,270 to 1,504) | 0 (0 to 0) | 1.27 (1.16 to 1.38) | 9.2 (7.7 to 11.0) | 5.8 (5.3 to 6.3) | 5.8 (5.2 to 6.4) |
| LinUCB | LightGBM | 1.25 | 1,385 (1,270 to 1,504) | 0 (0 to 0) | 1.27 (1.16 to 1.38) | 9.2 (7.7 to 11.0) | 5.8 (5.3 to 6.3) | 5.8 (5.2 to 6.4) |
| LinUCB | LightGBM | 1 | 1,385 (1,270 to 1,504) | 0 (0 to 0) | 1.27 (1.16 to 1.38) | 9.2 (7.7 to 11.0) | 5.8 (5.3 to 6.3) | 5.8 (5.2 to 6.4) |
| LinUCB | logistic | none | 925 (811 to 1,045) |  | 1.38 (1.21 to 1.57) | 7.9 (6.1 to 9.8) | 3.4 (3.0 to 3.8) | 3.3 (2.8 to 3.9) |
| LinUCB | logistic | 1.5 | 925 (811 to 1,045) | 0 (0 to 0) | 1.38 (1.21 to 1.57) | 7.9 (6.1 to 9.8) | 3.4 (3.0 to 3.8) | 3.3 (2.8 to 3.9) |
| LinUCB | logistic | 1.25 | 925 (811 to 1,045) | 0 (0 to 0) | 1.38 (1.21 to 1.57) | 7.9 (6.1 to 9.8) | 3.4 (3.0 to 3.8) | 3.3 (2.8 to 3.9) |
| LinUCB | logistic | 1 | 925 (811 to 1,045) | 0 (0 to 0) | 1.38 (1.21 to 1.57) | 7.9 (6.1 to 9.8) | 3.4 (3.0 to 3.8) | 3.3 (2.8 to 3.9) |

Final regret is per customer over the last tenth of the 200k rounds, in expected visits per 1,000; the change is the run's regret minus the plain policy's on the same seed.
<!-- cap-table:end -->

The cap does not do its job here. Under linear Thompson sampling it costs 41 to 118 visits
over 200k rounds, and rural customers end up worse off on both counts: their burden ratio
rises from 1.16 to about 1.27, and the regret they suffer at the end of the run roughly
doubles under the logistic model and rises by half under LightGBM. Holding back exploration
on rural customers means the learner stops learning about them, so it keeps sending them a
worse email for good. The burden in this data comes from learning the smallest segment too
little, so withholding exploration from it makes the burden worse. Under LinUCB the cap
changes nothing at all: LinUCB already sends its single best guess every time, with the
exploration built into the guess, so there is no random exploration to hold back. This is the
approach tried and rejected for the burden; the evidence is in [docs/policies.md](docs/policies.md),
and every approach dropped along the way is in [docs/rejected.md](docs/rejected.md).

**What helps instead?** Two remedies that give the smallest segment more information, run for
linear Thompson sampling: one model per zip code type, and a uniform floor that makes the
learner explore a segment more while it carries more than its share.

<!-- remedy-table:start -->
| Policy | Outcome model | Remedy | Regret at 200k rounds (95% CI) | Change in regret, paired (95% CI) | Rural burden ratio (95% CI) | Final regret per 1,000 rural customers (95% CI) | Final regret per 1,000 suburban customers (95% CI) | Final regret per 1,000 urban customers (95% CI) |
|---|---|---|---|---|---|---|---|---|
| Linear Thompson sampling | LightGBM | none | 1,020 (989 to 1,055) |  | 1.16 (1.12 to 1.20) | 4.6 (4.5 to 4.9) | 4.1 (4.0 to 4.3) | 3.9 (3.7 to 4.1) |
| Linear Thompson sampling | LightGBM | One model per zip code type | 1,241 (1,212 to 1,273) | 221 (176 to 267) | 1.43 (1.37 to 1.49) | 5.7 (5.3 to 6.1) | 4.3 (4.1 to 4.6) | 4.3 (4.1 to 4.5) |
| Linear Thompson sampling | LightGBM | Floor of 5% when over its share | 1,113 (1,096 to 1,130) | 93 (61 to 121) | 1.24 (1.20 to 1.29) | 5.6 (5.4 to 5.7) | 4.4 (4.3 to 4.5) | 4.2 (4.1 to 4.4) |
| Linear Thompson sampling | LightGBM | Floor of 20% when over its share | 1,632 (1,599 to 1,668) | 612 (563 to 660) | 1.34 (1.26 to 1.43) | 9.6 (9.1 to 10.1) | 6.5 (6.1 to 7.0) | 7.3 (6.7 to 7.8) |
| Linear Thompson sampling | logistic | none | 437 (402 to 477) |  | 1.16 (1.09 to 1.22) | 1.6 (1.3 to 2.1) | 1.4 (1.2 to 1.6) | 1.3 (1.1 to 1.5) |
| Linear Thompson sampling | logistic | One model per zip code type | 653 (622 to 688) | 217 (165 to 266) | 1.52 (1.43 to 1.61) | 2.4 (2.0 to 2.7) | 1.8 (1.6 to 2.1) | 1.5 (1.3 to 1.7) |
| Linear Thompson sampling | logistic | Floor of 5% when over its share | 532 (517 to 548) | 95 (58 to 127) | 1.31 (1.23 to 1.41) | 2.3 (2.2 to 2.5) | 1.8 (1.6 to 1.9) | 1.7 (1.6 to 1.8) |
| Linear Thompson sampling | logistic | Floor of 20% when over its share | 1,009 (976 to 1,043) | 573 (519 to 624) | 1.51 (1.36 to 1.68) | 6.2 (5.7 to 6.7) | 3.8 (3.3 to 4.2) | 4.4 (3.8 to 4.9) |

Final regret is per customer over the last tenth of the 200k rounds, in expected visits per 1,000; the change is the run's regret minus the plain policy's on the same seed.
<!-- remedy-table:end -->

Neither helps. One model per zip code type costs about 220 visits and raises the rural burden
to 1.43 and 1.52: a rural model learns from 15% of the customers alone, so it learns more
slowly than the shared model, which borrows what the other segments teach it. The floor
costs 93 to 612 visits and also raises the rural burden. Part of that is by construction:
forced exploration in a segment is regret in that segment, so the floor keeps it over its
share, which keeps the floor on, and the late regret includes the floor's own exploration.
Across the cap and both remedies, nothing tried here lowered the rural customers' share of
the cost without raising it, and the plain shared model is the best of them for rural
customers as well as for everyone. The 16% excess they carry under it looks like the price
of being the smallest segment, and a programme that wants it gone would need more rural data,
not a different rule for spending exploration.

**How long until it notices?** Rounds from a sealed, unannounced shift until most of the
affected segment gets the new best message.

<!-- shift-table:start -->
| Policy | Outcome model | Detection lag, fatigue, median rounds (95% CI) | Detection lag, swap | Regret in the window, fatigue (95% CI) | Regret in the window, swap (95% CI) | False alarms per 10k quiet rounds (95% CI) |
|---|---|---|---|---|---|---|
| Thompson sampling, stationary | LightGBM | never detected (100% censored) | 445 (442 to 450); 0% censored | 758 (757 to 760) | 7 (7 to 7) | no detector |
| Thompson sampling, stationary | logistic | never detected (100% censored) | 444 (440 to 448); 0% censored | 692 (691 to 694) | 6 (6 to 7) | no detector |
| Discounted Thompson sampling | LightGBM | 24,635 (23,902 to 25,276); 1% censored | 2,152 (1,527 to 2,556); 0% censored | 424 (406 to 440) | 55 (48 to 63) | no detector |
| Discounted Thompson sampling | logistic | 26,241 (24,632 to 27,192); 2% censored | 2,372 (2,064 to 2,541); 0% censored | 398 (384 to 413) | 54 (48 to 61) | no detector |
| Sliding-window UCB | LightGBM | 15,800 (14,778 to 16,426); 0% censored | 2,810 (2,294 to 3,393); 0% censored | 223 (208 to 241) | 81 (70 to 93) | no detector |
| Sliding-window UCB | logistic | 16,109 (15,345 to 16,620); 0% censored | 2,032 (1,506 to 2,502); 0% censored | 209 (194 to 225) | 63 (53 to 74) | no detector |
| Thompson sampling with a change detector | LightGBM | 14,066 (13,518 to 15,156); 0% censored | 2,970 (2,534 to 3,999); 0% censored | 218 (206 to 232) | 96 (82 to 110) | 0.25 (0.22 to 0.29) |
| Thompson sampling with a change detector | logistic | 14,428 (13,934 to 14,866); 0% censored | 3,666 (2,924 to 4,411); 0% censored | 191 (178 to 204) | 85 (73 to 97) | 0.24 (0.21 to 0.28) |
| Linear Thompson sampling, stationary (reference) | LightGBM | 23,767 (17,077 to 27,103); 74% censored | 20,910 (12,108 to 32,170); 71% censored | 358 (335 to 382) | 771 (724 to 813) | no detector |
| Linear Thompson sampling, stationary (reference) | logistic | 17,029 (2,239 to 25,568); 76% censored | 37,790 (25,527 to 46,639); 78% censored | 265 (245 to 286) | 734 (705 to 761) | no detector |

Lag counts the customers whose best email the shift changes, until more than half of their last 200 decisions go to the new best; a run that never gets there before the next shift is censored, left out of the median and counted. The window's regret is every customer's, from the shift to the detection or the censoring point.
<!-- shift-table:end -->

The men's email is the one that tires: its effect over no email falls by 55% over 14,499
rounds from round 59,378, which changes the best email for about a quarter to a third of
customers. Stationary Thompson sampling never notices. The change detector notices first,
in about 14,000 rounds from the start of the decline (part of which is the decline itself),
and pays the least while it does; it raises a false alarm about once every 40,000 quiet
rounds. The sliding window is close behind, and discounting takes almost twice as long.

The swap needs a caution. For suburban customers it trades the women's email, best once the
men's has tired, back below the men's: it undoes the fatigue for that segment. A policy that
never left the men's email is right again at once, which is why stationary Thompson sampling
shows a 445-round lag and almost no regret there. The schedule was sealed before any run, so
it stands as drawn, and the swap column is read with that in mind: it measures how fast a
policy returns to an email it has just learned to drop.

Over the whole run, stationary linear Thompson sampling, which uses who the customer is but
forgets nothing, still loses the fewest visits (1,715 and 1,312, against 1,937 and 1,572 for
the best forgetting policy), although it is censored on three quarters of seeds for both
shifts. On this data, knowing the customer is worth more than noticing the change quickly; a
policy that does both, such as linear Thompson sampling with a change detector, is the
obvious next design and was not run.

**How fast is the decision loop?** FastAPI over Redis in Docker, one server worker, linear
Thompson sampling with 256 posterior draws per decision; the client sends each decision's
reward before its next decision and runs on the same machine ([docs/online.md](docs/online.md)).

<!-- bench-table:start -->
| Load | Decide p50 ms (95% CI) | Decide p99 ms (95% CI) | Reward p50 ms (95% CI) | Reward p99 ms (95% CI) | Decisions a second, one run | Rewards lost | Machine |
|---|---|---|---|---|---|---|---|
| 1 client, 5,000 decisions | 2.2 (2.2 to 2.2) | 2.7 (2.7 to 2.8) | 2.0 (2.0 to 2.0) | 2.3 (2.3 to 2.4) | 231 | 0 of 6,000 | c6a.4xlarge spot, ca-central-1a, US$0.2533 an hour on 2026-11-08 |
| 16 clients, 20,000 decisions | 30.0 (29.9 to 30.2) | 90.3 (85.8 to 95.6) | 47.2 (46.5 to 48.0) | 238.7 (230.7 to 244.4) | 173 | 0 of 21,000 | c6a.4xlarge spot, ca-central-1a, US$0.2533 an hour on 2026-11-08 |
<!-- bench-table:end -->

One customer at a time, a decision takes about 2 ms, so the loop fits inside a send pipeline.
Under 16 concurrent clients the median rises to 30 ms and throughput falls rather than rises,
because every reward updates one key in Redis under an optimistic transaction and concurrent
rewards retry against each other. That is the cost of updating the policy on every reward; a
loop at volume would apply rewards to the statistics in batches from the log, which changes
nothing in what the log records. Every decision carried its propensity and no reward was lost.

**Would a release gate let the learner replace the fixed test?** Project 03's gate, run from
its own repository on files this one writes (`fairshare gate export`), asks whether each
candidate's visit rate is no more than 0.5 points below the fixed test's, a margin fixed
before the runs. Its items are 1,000 contacts drawn once across the 200,000 rounds, on each of
the 200 reporting seeds, paired by seed and round, so learning period and all.

<!-- gate-table:start -->
| Candidate against the fixed test | Outcome model | Visit rate, test / candidate | Difference, gate (95% CI, by contact) | Difference over seeds (95% CI) | Margin | Verdict |
|---|---|---|---|---|---|---|
| Linear Thompson sampling | LightGBM | 18.21% / 18.38% | +0.17 (+0.14 to +0.20) points | +0.17 (+0.13 to +0.21) points | -0.5 points | pass, record f3ce13e2cc9120f2 |
| Linear Thompson sampling | logistic | 18.21% / 18.41% | +0.21 (+0.18 to +0.23) points | +0.21 (+0.16 to +0.26) points | -0.5 points | pass, record f3ce13e2cc9120f2 |
| Thompson sampling | LightGBM | 18.21% / 18.30% | +0.09 (+0.07 to +0.11) points | +0.09 (+0.07 to +0.11) points | -0.5 points | pass, record b59b9f3bc39b4607 |
| Thompson sampling | logistic | 18.21% / 18.30% | +0.09 (+0.08 to +0.11) points | +0.09 (+0.06 to +0.14) points | -0.5 points | pass, record b59b9f3bc39b4607 |
<!-- gate-table:end -->

Both learners pass under both outcome models, and both are ahead rather than merely not
behind. The gate resamples contacts as if each were independent, but contacts in one run
share the policy's state; the interval over seeds is the honest one, as wide or up to about
twice as wide, and it still sits well clear of the margin. The decisions and the SHA-256 of each side file are in
[results/gate/ledger.jsonl](results/gate/ledger.jsonl); the side files are rebuilt from the
committed runs by the export command.

## What this does not do

It does not send anything to anyone. The email experiment is a published 2008 retail test and
the recommendations are a published log; regret, the burden by segment and the shifts are
measured on a simulator fitted to the email experiment, which is why every simulator number is
reported under two outcome models and checked against a replay on the real responses. The
segments are zip code type, new or returning, and purchase channel, not protected attributes,
and no claim about discrimination is made. The cap and the floor read regret the simulator
knows and a deployment would have to estimate. The policies' parameters were tuned on the
email simulator, which is why they do worse than they could on the Open Bandit Dataset, and
the Open Bandit replay runs on 20 seeds where the simulator runs on 200. The latency is one
worker on one machine with the client beside it, not a production load test. And it does not use a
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

The results site's pages are in [web/](web/). `fairshare report` writes their numbers
(`results/site-values.json`) and chart series (`web/data.json`) from the same `results/` as
the tables above, and refuses a page that asks for a number it does not compute.

## Running it

Python 3.13 and [uv](https://docs.astral.sh/uv/). The per-seed results are committed, so the
tables, the figure and the site's numbers rebuild from the repository alone, with no download:

```
uv sync --all-groups --all-extras
uv run fairshare report
uv run fairshare ope verify-seal
uv run pytest
```

To rerun the measurements, fetch the data first; each file is checked against its committed
checksum and nothing raw is in this repository. The download and its Parquet copy take
about 0.7 GB.

```
uv run fairshare data fetch
uv run fairshare data convert
uv run fairshare ope run
uv run pytest --run-slow
```

The simulator, replay, shift and gate runs (`fairshare sweep run`, `shifts run`, `gate run`)
were made on a rented Linux machine, and so was the latency measurement; the machine, its spend
controls and its scripts are in [docs/machines.md](docs/machines.md).

The code is under the MIT licence ([LICENSE](LICENSE)). It does not reach the datasets, which
keep their own terms, quoted in [docs/data.md](docs/data.md).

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
