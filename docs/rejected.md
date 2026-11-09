# Tried and rejected

Each entry is an approach that was built, run on the reporting seeds or the held-out data,
and dropped, with the numbers that dropped it. The tables they come from are in the README,
written by `fairshare report` from `results/`.

## A cap on each segment's share of the learning cost (2026-11-08)

**What it was.** A wrapper around any policy (`fairshare.policies.capped`): when a
customer's zip code type was carrying more than 1.5, 1.25 or 1.0 times its fair share of the
regret so far, the policy was not allowed to explore on that customer and sent its current
best guess instead. PLAN.md section 2.3 expected it to equalise the burden at little cost.

**Why it was dropped.** Run for linear Thompson sampling and LinUCB on 200 reporting seeds
under both outcome models:

| Policy, outcome model | Rural burden, uncapped | Rural burden, cap 1.0 | Visits lost, cap 1.0 against uncapped (95% CI) |
|---|---|---|---|
| Linear Thompson sampling, LightGBM | 1.16 | 1.27 | 85 (36 to 141) more |
| Linear Thompson sampling, logistic | 1.16 | 1.27 | 118 (61 to 181) more |
| LinUCB, both models | 1.27 and 1.38 | unchanged | 0, on every seed |

Under linear Thompson sampling every cap cost visits and raised the rural burden, and the
rural customers' regret per round at the end of the run roughly doubled. On Hillstrom the
rural burden comes from the learner knowing the smallest segment too little, and holding it
to the current guess stops the learner finding out. Under LinUCB the cap did nothing: LinUCB
always sends its single best score, with the exploration inside the score, so there is no
random exploration to withhold.

## Two remedies that gave the rural segment more information (2026-11-08)

**What they were.** One linear Thompson model per zip code type
(`fairshare.policies.remedies.BySegment`), and a uniform floor of 5% or 20% mixed into a
segment's distribution while it carried more than its fair share (`Floor`). Both floors and
the trigger were fixed before the runs.

**Why they were dropped.** On the same seeds and models:

| Remedy | Visits lost against plain linear Thompson, LightGBM / logistic | Rural burden, LightGBM / logistic |
|---|---|---|
| One model per zip code type | 221 / 217 more | 1.43 / 1.52 |
| Floor of 5% | 93 / 95 more | 1.24 / 1.31 |
| Floor of 20% | 612 / 573 more | 1.34 / 1.51 |

The rural copy of a per-segment model learns from 15% of the customers alone; the shared
model borrows what the other segments teach it. The floor's trigger feeds itself: forced
exploration is regret in that segment, so the segment stays over its share and the floor
stays on. A floor that stops after a fixed exploration budget would avoid that loop and was
not run. The plain shared model was the best of everything tried, for rural customers too.

## 01's LightGBM settings for the simulator's outcome model (2026-11-07)

**What it was.** Project 01's T-learner settings, used as they are to give each Hillstrom
customer an expected visit rate under each email.

**Why it was dropped.** Out of fold over two folds, its predicted visit rates scored worse
than predicting the base rate on all three arms (Brier score 0.0013 to 0.0027 above it), and
over five folds they were about level with it. The simulator uses the same recipe with
fewer, smaller, slower trees, chosen on held-out calibration alone before any policy ran;
the evidence table is in [docs/simulator.md](simulator.md).

## The crossover as first defined (2026-11-08)

**What it was.** PLAN.md section 2.6 defined the crossover as the round from which each
learner's cumulative reward stays above the fixed A/B test's.

**Why it was dropped.** The fixed test sends the three emails evenly for its first 6,663
rounds, so every learner is ahead of it from the first 500 rounds on every seed, and the
measure was 500 for every policy. The README now reports the reverse as well: the share of
seeds on which the learner is still ahead at 200,000 rounds, and the round from which the
committed test leads for good.

## The first shift tuning grid (2026-11-09)

**What it was.** A grid for the forgetting parameters that stopped at a discount of 0.9995,
a Page-Hinkley threshold of 50 and a tolerance of 0.005.

**Why it was dropped.** Two of the three choices fell on those edges. The grid was widened
(discount to 1.0, threshold to 500, tolerance to 0.001) and the tuning rerun before any
reporting run was kept; the 16 reporting jobs begun under the first grid were discarded.
