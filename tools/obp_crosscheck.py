"""Compute obp's estimates on its own sample, for the cross-check test. Not a dependency.

obp 0.5.7 cannot be installed beside this project (it pins torch 1.12, which stops at
Python 3.10, and the maintained fork needs numpy below 2), so this runs in its own
environment, whose exact versions are in tools/obp-env.txt:

    uv venv --python 3.10 obp-env && uv pip install --python obp-env -r tools/obp-env.txt
    obp-env/Scripts/python tools/obp_crosscheck.py SAMPLE_DIR tests/fixtures/obp-crosscheck.json

SAMPLE_DIR is the cached obp sample (``$FAIRSHARE_DATA/raw/obd-sample``). The output holds
obp's seven estimates and its Bernoulli TS slot distribution for the All campaign; no row of
the dataset. The reward model is a fixed function of item and slot, so both sides can build
it without fitting anything, and the comparison is of the estimators alone.
"""

import json
import sys
from pathlib import Path

import numpy as np
from obp.dataset import OpenBanditDataset
from obp.ope import (
    DirectMethod,
    DoublyRobust,
    DoublyRobustWithShrinkage,
    InverseProbabilityWeighting,
    SelfNormalizedDoublyRobust,
    SelfNormalizedInverseProbabilityWeighting,
    SwitchDoublyRobust,
)
from obp.policy import BernoulliTS

TAU = 10.0
LAM = 100.0
N_SIM = 100_000
SEED = 12345


def fixed_qhat(n_rounds: int, n_items: int) -> np.ndarray:
    """The shared reward model: depends on item and slot only, never on data."""
    items = np.arange(n_items)
    slots = np.arange(3)
    table = 0.002 + 0.001 * (items[:, None] % 7) + 0.0005 * slots[None, :]
    return np.broadcast_to(table, (n_rounds, n_items, 3)).copy()


def main(sample_dir: Path, out: Path) -> None:
    """Write obp's estimates and slot distribution for the All campaign's sample."""
    data = OpenBanditDataset(behavior_policy="random", campaign="all", data_path=sample_dir)
    fb = data.obtain_batch_bandit_feedback()
    policy = BernoulliTS(
        n_actions=data.n_actions,
        len_list=data.len_list,
        is_zozotown_prior=True,
        campaign="all",
        random_state=SEED,
    )
    dist = policy.compute_batch_action_dist(n_rounds=fb["n_rounds"], n_sim=N_SIM)
    qhat = fixed_qhat(fb["n_rounds"], data.n_actions)
    kwargs = {
        "reward": fb["reward"],
        "action": fb["action"],
        "position": fb["position"],
        "pscore": fb["pscore"],
        "action_dist": dist,
        "estimated_rewards_by_reg_model": qhat,
    }
    estimators = {
        "ips": InverseProbabilityWeighting(),
        "snips": SelfNormalizedInverseProbabilityWeighting(),
        "dm": DirectMethod(),
        "dr": DoublyRobust(),
        "sndr": SelfNormalizedDoublyRobust(),
        "switch-dr": SwitchDoublyRobust(lambda_=TAU),
        "dr-os": DoublyRobustWithShrinkage(lambda_=LAM),
    }
    values = {}
    for name, estimator in estimators.items():
        args = dict(kwargs)
        if name in {"ips", "snips"}:
            args.pop("estimated_rewards_by_reg_model")
        if name == "dm":
            args = {
                "position": fb["position"],
                "action_dist": dist,
                "estimated_rewards_by_reg_model": qhat,
            }
        values[name] = float(estimator.estimate_policy_value(**args))
    payload = {
        "obp_version": "0.5.7",
        "sample": "obd/random/all at obp commit 8cbd5fa (sha256 in checksums.sha256)",
        "n_rounds": int(fb["n_rounds"]),
        "tau": TAU,
        "lambda": LAM,
        "n_sim": N_SIM,
        "seed": SEED,
        "slot_distribution": dist[0].tolist(),
        "estimates": values,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
