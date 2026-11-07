# Off-policy evaluation

`fairshare.ope` estimates what a target policy would have earned from a log written by a
different policy, and is judged against a policy's own on-policy click rate on the Open
Bandit Dataset (PLAN.md section 2.4). The estimators are written here, in
`fairshare/ope/estimators.py`, and checked first against a synthetic log whose value is
known in closed form (`tests/test_estimators_closed_form.py`).

## Notation

For row `i` with context `x_i`, logged action `a_i`, reward `r_i` and logging propensity
`p_i`: the importance weight is `w_i = pi(a_i | x_i) / p_i`; a reward model gives
`qhat(x, a)`; the direct-method term is `dm_i = sum_a pi(a | x_i) qhat(x_i, a)`; the
residual is `res_i = r_i - qhat(x_i, a_i)`. On the Open Bandit Dataset the position (slot)
is part of the context, so `pi` is the target's distribution over items at the row's slot.

## The seven

| Estimator | Value | Assumes | Fails when |
|---|---|---|---|
| IPS | `mean(w r)` | Every action the target can take has positive logging probability, and the propensities are right | Weights are large: unbiased, but the variance grows with them |
| SNIPS | `sum(w r) / sum(w)` | As IPS | Small samples: biased, though consistent; usually much lower variance |
| DM | `mean(dm)` | The reward model is right | The model is wrong: bias, which no amount of data removes |
| DR | `mean(dm + w res)` | Either the model or the propensities are right | Both are wrong; variance still grows with the weights |
| SNDR | `mean(dm) + sum(w res) / sum(w)` | As DR | As DR, with less variance from the weights |
| Switch-DR (`tau`) | `mean(dm + w res 1[w <= tau])` | As DR on rows with small weights; the model alone on the rest | `tau` is badly chosen: DM's bias on the dropped rows |
| DR-OS (`lambda`) | `mean(dm + w' res)`, `w' = lambda w / (w^2 + lambda)` | As DR, with large weights shrunk towards zero | `lambda` is badly chosen: shrinkage bias |

`tau` and `lambda`, the reward model and its settings, and the bootstrap seed are fixed in
the OPE seal before the on-policy truth can be read (`manifests/ope-seal.json`).

## What the closed-form test checks

On a finite synthetic problem (20 contexts, 5 actions, a skewed logging policy and a sharper
target) the target's value is a finite sum, so each check has an exact answer:

- Every estimator matches a hand-worked three-row log.
- IPS is unbiased: the mean of 400 estimates is within 3.5 standard errors of the truth.
- DM, DR and SNDR are exact (to 1e-12) when handed the true reward model and the rewards
  carry no noise.
- DR with the true model is unbiased and has lower variance than IPS; with a badly
  miscalibrated model, DM is biased and DR is not.
- Switch-DR and DR-OS reduce to DR and DM at their limits.
- A model-based estimator asked for without a model returns NaN, not a number.
- The 95% percentile bootstrap interval for IPS covers the truth between 90% and 99% of the
  time over 200 logs, when the largest weight stays below 80.

## A limitation the tests state

The percentile bootstrap undercovers when the weights are heavy-tailed. With logging
propensities down to 0.00045 (weights past 300), the 95% interval covered the truth in 72.5%
of 120 synthetic logs. A test keeps that measurement. It matters for the Open Bandit
Dataset only in one direction: the uniform-random logs have propensity 1/80 for every item
at every slot, so no weight there exceeds 80, which is the regime the coverage test passes
in. The Thompson sampling logs' Monte Carlo propensities are never used for an estimate
(docs/data.md).

## Intervals

Every interval is a percentile bootstrap over rows, 95%. All seven estimators are computed
on the same resampled rows in each replicate, so their differences are paired, which is what
deciding whether two estimators can be told apart needs.

## On the Open Bandit Dataset

`fairshare.ope.obd_run` runs the dataset authors' protocol per campaign, reading every
setting from the verified seal:

1. The target is ZOZOTOWN's production Bernoulli Thompson sampling, replicated as obp does:
   one Beta draw per item from the production priors, the three largest shown in order. Its
   distribution over items at each slot comes from a sealed Monte Carlo draw of a million
   impressions, and the prior file's digest is in the seal.
2. The log is the campaign's uniform-random log, whose propensities are exactly one over
   the number of items at every slot, so no weight exceeds that number (19.6 at most on All).
3. The reward model is fitted once, cross-fitted over three folds. The bootstrap resamples
   rows with its predictions fixed, so the intervals leave out the model's refitting variance.
4. The truth is the campaign's Bernoulli TS log's click rate, read only through the seal.
5. Relative error is `estimate / truth - 1` per bootstrap pair. The paired comparison of any
   two estimators is the interval of the difference in their absolute relative errors on
   the same rows and the same truth replicate. An interval that contains zero means the two
   cannot be told apart at this sample size.

The switch threshold (10) and the shrinkage parameter (100) were chosen from the weights,
which need no click, and the reward model was tried once on the Men's uniform log. The
seal's `rationale` field says why each value was chosen.

## What the estimates are for

Two calculations are added on top of the sealed protocol. Neither has a setting of its own,
so neither needs a new seal (`fairshare.ope.decision`).

**The cost of choice.** On OBD the only policies with an on-policy truth are the logging
policy (uniform random) and the target (Bernoulli TS). Each estimator's choice is the target
when its estimate beats the uniform log's own click rate, and uniform random otherwise. The
reward given up is the true gap between the two when the choice is wrong and zero when it
is right. Per bootstrap replicate the baseline is computed on the same rows as the estimate,
so the share of replicates that choose wrongly is a paired quantity.

**The separating sample size.** When two estimators cannot be told apart, the question
becomes how much data would tell them apart. The difference in their absolute errors is a
difference in bias, which does not shrink with more rows, while its bootstrap spread `s`
shrinks as one over the square root of the rows (a test checks this on a synthetic log).
The pair separates once `z * s * sqrt(n / rows) < |d|`, so

    rows = n * (z * s / |d|) ** 2

where `n` is the uniform log's rows and `z` is 1.96. The range shown beside it puts each end
of the difference's interval in place of `d`; when that interval contains zero the upper
end is unbounded, and neither the value nor the lower end goes below `n`, since the pair has
not separated at `n`. It is a plug-in range, not an interval with a coverage guarantee, and it
assumes the truth log grows in proportion.
