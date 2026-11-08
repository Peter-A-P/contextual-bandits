# The Hillstrom simulator

`fairshare.env.simulator`. Real customers, a known expected visit rate under each email.

## What it is

Hillstrom randomised 64,000 customers into three arms in equal thirds. An outcome model is
fitted per arm, which gives every customer an expected visit rate under every email. A run
draws customers uniformly from the 64,000 rows. The policy sees the customer's features
(`policy_features`: numeric features standardised, `history` log-transformed first, zip code
and channel one-hot, twelve columns), chooses an email, and receives a visit drawn from that
customer's expected rate under it. The regret of a round is the best email's expected rate
minus the chosen one's, which only a simulator can know.

Each round draws one uniform number for the visit, before the policy acts. Two policies run
on the same seed therefore meet the same customers in the same order and the same luck, so
their difference is paired; a test checks it.

## The two outcome models

Every simulator number is reported under both, and a result that flips between them is
reported as flipping.

| Family | What it is |
|---|---|
| `lightgbm` | A T-learner: one LightGBM classifier per arm, on 01's base learner from `itx` (`OutcomeLearner`, deterministic, row-wise), with four settings made more conservative (below) |
| `logistic` | One L2 logistic regression per arm (C = 1) on the same twelve features the policies see |

Every row's expected rate is predicted **out of fold**: the rows are split into five folds,
and each fold is predicted by models fitted on the other four. The same predictions serve as
the calibration check against held-out Hillstrom and as the simulator's truth, so the
simulator never scores a policy on a customer whose own visit its models were fitted to.
The fold and model seed is 20261112, fixed before any policy ran on the simulator.

## Calibration against held-out Hillstrom

`fairshare simulate calibrate` writes `results/simulator-calibration.json`: per family and
arm, the mean predicted against the mean observed visit rate on the rows randomised to that
arm, the Brier score against the base rate's, and the expected calibration error over
deciles of the prediction; the same predicted against observed by zip code and by new
customer; and how often each arm is a customer's best.

Read on 2026-11-07, from that file: both families match each arm's held-out visit rate to
within 0.0003, beat the base rate's Brier score on every arm, and have an expected
calibration error below 0.01 on every arm. They agree that the men's email is the best for
most customers (73% under LightGBM, 69% under logistic) and the women's for most of the
rest, and that the gap from the best email to the second is about 3.5 to 4 points of visit
rate on average. One difference matters for the burden analysis: LightGBM underpredicts the
rural customers by about 0.6 to 0.7 points on every arm, where logistic regression is within
0.0003, so a rural burden result that differs between the two models has a known cause.

## Tried and rejected: 01's LightGBM settings as they are

The plan said "LightGBM T-learner as 01 uses". 01's settings (400 trees, learning rate 0.05,
31 leaves, 20 rows per leaf) were the first tried, on the same out-of-fold design with two
folds. They scored **worse than predicting the base rate** on all three arms: Brier score
0.0026, 0.0013 and 0.0027 above the base rate's, with expected calibration errors of 0.050,
0.045 and 0.045. With five folds they were still about level with the base rate. A simulator
whose expected rates are noisier than a constant would make every learning policy chase
heterogeneity that is not there.

Four settings were then compared on calibration alone, before any policy ran:

| Folds | Trees | Learning rate | Leaves | Rows per leaf | Brier minus base rate, per arm | ECE, per arm |
|---|---|---|---|---|---|---|
| 2 | 400 | 0.05 | 31 | 20 | +0.0026, +0.0013, +0.0027 | 0.050, 0.045, 0.045 |
| 2 | 100 | 0.05 | 31 | 20 | -0.0024, -0.0023, -0.0011 | 0.016, 0.016, 0.020 |
| 2 | 200 | 0.02 | 15 | 100 | -0.0036, -0.0030, -0.0021 | 0.007, 0.007, 0.010 |
| 2 | 300 | 0.01 | 7 | 200 | -0.0038, -0.0031, -0.0023 | 0.007, 0.007, 0.007 |
| 5 | 400 | 0.05 | 31 | 20 | +0.0003, -0.0003, +0.0006 | 0.037, 0.034, 0.031 |
| 5 | 100 | 0.05 | 31 | 20 | -0.0030, -0.0029, -0.0018 | 0.013, 0.008, 0.011 |
| **5** | **200** | **0.02** | **15** | **100** | **-0.0036, -0.0033, -0.0023** | **0.004, 0.006, 0.005** |
| 5 | 300 | 0.01 | 7 | 200 | -0.0038, -0.0032, -0.0024 | 0.010, 0.009, 0.007 |

The chosen row (bold) has the lowest calibration error and nearly the best Brier score;
the shallowest model's Brier is marginally better, at a higher calibration error. The
rest of 01's settings (row and column subsampling, the L2 penalty, determinism) are kept.
These are single fits on one seed, a diagnostic for choosing a setting, not a reported
result; the reported calibration is the results file above.
