"""The semi-synthetic Hillstrom simulator: real customers, a known visit rate per email.

Two outcome-model families are fitted per arm on the randomised experiment:

- ``lightgbm``: a T-learner, one LightGBM classifier per arm, on 01's base learner imported
  from ``itx``, with four settings made more conservative (``LIGHTGBM``): 01's own settings
  scored worse than the base rate on held-out rows (docs/simulator.md);
- ``logistic``: one L2 logistic regression per arm on standardised numeric features and
  one-hot categoricals.

Every row's expected visit rate under every arm is predicted out of fold: the rows are split
into folds, and each fold is predicted by models fitted on the others. The same predictions
are therefore the calibration check against held-out Hillstrom (``calibration``) and the
simulator's truth, so the simulator is never scored on rows its models were fitted to.

A run draws customers uniformly from the 64,000 rows. The policy sees the customer's
features, chooses an email, and receives a visit drawn from the customer's expected rate
under that email; the regret of the round is the gap to the best email's expected rate, which
is known here and only here (docs/simulator.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from itx.estimators.lightgbm_base import DEFAULT_CONFIG, OutcomeLearner

from fairshare.data.hillstrom import ARMS, CATEGORICAL, NUMERIC, Hillstrom
from fairshare.ope.feedback import Float, Int
from fairshare.policies.base import Policy

if TYPE_CHECKING:
    from fairshare.env.schedule import Shifts

#: 01's settings with fewer, smaller, slower trees; chosen on held-out calibration alone.
LIGHTGBM = DEFAULT_CONFIG.with_(
    n_estimators=200, learning_rate=0.02, num_leaves=15, min_child_samples=100
)
N_FOLDS = 5

Family = Literal["lightgbm", "logistic"]
FAMILIES: tuple[Family, ...] = ("lightgbm", "logistic")
N_ARMS = len(ARMS)
#: Positions of the integer-coded categoricals in ``Hillstrom.context``.
CATEGORICAL_INDEX = tuple(range(len(NUMERIC), len(NUMERIC) + len(CATEGORICAL)))


def policy_features(data: Hillstrom) -> Float:
    """What a policy sees: numeric features standardised, categoricals one-hot.

    ``history`` is log-transformed first, since it runs from 30 to over 3,000 dollars.
    """
    numeric = data.context[:, : len(NUMERIC)].copy()
    numeric[:, NUMERIC.index("history")] = np.log1p(numeric[:, NUMERIC.index("history")])
    blocks = [numeric]
    for index in CATEGORICAL_INDEX:
        codes = data.context[:, index].astype(np.int64)
        blocks.append(np.eye(int(codes.max()) + 1)[codes])
    x = np.hstack(blocks)
    sd = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


def _fit_predict(
    family: Family, train_x: Float, train_y: Float, test_x: Float, seed: int
) -> Float:
    if family == "lightgbm":
        model = OutcomeLearner(LIGHTGBM, binary=True, seed=seed)
        model.fit(train_x, train_y, categorical=CATEGORICAL_INDEX)
        return np.asarray(model.predict(test_x), dtype=np.float64)
    from sklearn.linear_model import LogisticRegression

    lr = LogisticRegression(C=1.0, max_iter=2000)
    lr.fit(train_x, train_y)
    return np.asarray(lr.predict_proba(test_x), dtype=np.float64)[:, 1]


def expected_visit_rates(
    data: Hillstrom, family: Family, *, n_folds: int = N_FOLDS, seed: int
) -> Float:
    """Out-of-fold expected visit rate of every row under every arm, shape (n_rows, 3).

    Args:
        data: The experiment.
        family: Which outcome-model family.
        n_folds: Folds; each row is predicted by models that never saw it.
        seed: Fold assignment and model seeds.
    """
    rng = np.random.default_rng(seed)
    n = data.arm.size
    fold = rng.permutation(np.arange(n) % n_folds)
    x = data.context if family == "lightgbm" else policy_features(data)
    mu = np.empty((n, N_ARMS))
    for f in range(n_folds):
        test = fold == f
        for arm in range(N_ARMS):
            train = (~test) & (data.arm == arm)
            mu[test, arm] = _fit_predict(
                family, x[train], data.visit[train], x[test], seed=seed + 101 * f + arm
            )
    return mu


def calibration(data: Hillstrom, mu: Float, *, n_bins: int = 10) -> dict[str, Any]:
    """How the out-of-fold predictions match the held-out visits, per arm.

    For each arm, on the rows randomised to it: mean predicted against mean observed, the
    Brier score against the base rate's, and the expected calibration error over deciles of
    the prediction. The same comparison by customer segment (zip code and new customer),
    since the burden analysis reads the simulator per segment.
    """
    out: dict[str, Any] = {"arms": {}, "segments": {}}
    zip_code = np.asarray(data.zip_code)
    for arm, name in enumerate(ARMS):
        rows = data.arm == arm
        p, y = mu[rows, arm], data.visit[rows]
        edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
        bins = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
        ece = sum(
            abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean()
            for b in range(n_bins)
            if (bins == b).any()
        )
        out["arms"][name] = {
            "rows": int(rows.sum()),
            "predicted": float(p.mean()),
            "observed": float(y.mean()),
            "brier": float(np.mean((p - y) ** 2)),
            "brier_base_rate": float(np.mean((y.mean() - y) ** 2)),
            "ece": float(ece),
        }
        groups = {f"zip_code={z}": zip_code == z for z in np.unique(zip_code)}
        groups |= {f"newbie={v}": data.newbie == v for v in (0, 1)}
        for label, member in groups.items():
            sel = rows & member
            out["segments"].setdefault(label, {})[name] = {
                "rows": int(sel.sum()),
                "predicted": float(mu[sel, arm].mean()),
                "observed": float(data.visit[sel].mean()),
            }
    return out


@dataclass(frozen=True, slots=True)
class Run:
    """One simulated run, round by round.

    Attributes:
        rows: The customer (row of Hillstrom) of each round.
        actions: The policy's choice.
        propensities: Its stated probability of that choice.
        rewards: The visit drawn.
        expected: The expected visit rate of the choice.
        regret: The best arm's expected rate minus the choice's, per round.
    """

    rows: Int
    actions: Int
    propensities: Float
    rewards: Float
    expected: Float
    regret: Float


class Simulator:
    """Customers drawn from Hillstrom; visits drawn from an outcome model's expected rates."""

    def __init__(self, features: Float, mu: Float) -> None:
        """A simulator over ``features`` (what policies see) and ``mu`` (the truth)."""
        if features.shape[0] != mu.shape[0] or mu.shape[1] != N_ARMS:
            msg = f"features {features.shape} and mu {mu.shape} do not match"
            raise ValueError(msg)
        if (mu < 0).any() or (mu > 1).any():
            msg = "expected visit rates must lie in [0, 1]"
            raise ValueError(msg)
        self.features = features
        self.mu = mu

    def run(
        self, policy: Policy, n_rounds: int, seed: int, shifts: Shifts | None = None
    ) -> Run:
        """Run ``policy`` for ``n_rounds``; the customers and visits come from ``seed``.

        With ``shifts`` (``fairshare.env.schedule``), each round's rates are the schedule's at
        that round; the customers and the luck are the same as without, so a shifted run and
        a stationary one on the same seed are paired.
        """
        rng = np.random.default_rng(seed)
        rows = rng.integers(0, self.mu.shape[0], size=n_rounds)
        # One uniform per round decides the visit, so two policies run on the same seed meet
        # the same customers and the same luck, and their difference is paired.
        luck = rng.random(n_rounds)
        m = self.mu[rows]
        if shifts is not None:
            m = shifts.at(np.arange(n_rounds), m, rows)
        # A capped policy is told each round's regret, which only the simulator knows.
        observe = getattr(policy, "observe_regret", None)
        best = m.max(axis=1)
        actions = np.empty(n_rounds, dtype=np.int64)
        props = np.empty(n_rounds)
        rewards = np.empty(n_rounds)
        for t in range(n_rounds):
            x = self.features[rows[t]]
            d = policy.act(x)
            r = float(luck[t] < m[t, d.action])
            policy.update(x, d.action, r)
            if observe is not None:
                observe(x, float(best[t] - m[t, d.action]))
            actions[t], props[t], rewards[t] = d.action, d.propensity, r
        expected = m[np.arange(n_rounds), actions]
        return Run(
            rows=rows,
            actions=actions,
            propensities=props,
            rewards=rewards,
            expected=expected,
            regret=best - expected,
        )


#: The simulator's fold and model seed; fixed before any policy ran on it.
SIMULATOR_SEED = 20261112


def calibration_report() -> dict[str, Any]:
    """Both families' calibration on held-out Hillstrom, for results/."""
    from fairshare.data import hillstrom

    data = hillstrom.load()
    out: dict[str, Any] = {"seed": SIMULATOR_SEED, "n_folds": N_FOLDS, "families": {}}
    for family in FAMILIES:
        mu = expected_visit_rates(data, family, seed=SIMULATOR_SEED)
        best = np.bincount(mu.argmax(axis=1), minlength=N_ARMS) / mu.shape[0]
        ordered = np.sort(mu, axis=1)
        out["families"][family] = {
            **calibration(data, mu),
            "best_arm_share": dict(zip(ARMS, best.tolist(), strict=True)),
            "mean_gap_best_to_second": float(np.mean(ordered[:, -1] - ordered[:, -2])),
        }
    return out
