"""Checks on a decision log: every decision carries its propensity, and the join lost nothing.

``audit`` is what an evaluator runs before trusting a log for off-policy evaluation: each
record's propensity is in (0, 1] and equals its distribution's probability of the action, the
distribution sums to one, and every reward sent was joined exactly once.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from fairshare.online.store import Record
from fairshare.policies.base import TOLERANCE


def audit(records: Sequence[Record], rewards_sent: int) -> dict[str, Any]:
    """Counts and checks over the log; raises if a decision lacks a valid propensity."""
    for r in records:
        p = np.asarray(r.probabilities)
        if not 0.0 < r.propensity <= 1.0 or abs(p.sum() - 1.0) > TOLERANCE:
            msg = f"decision {r.decision_id} does not carry a valid distribution"
            raise ValueError(msg)
        if abs(p[r.action] - r.propensity) > TOLERANCE:
            msg = f"decision {r.decision_id}'s propensity is not its action's probability"
            raise ValueError(msg)
    joined = sum(r.reward is not None for r in records)
    return {
        "decisions": len(records),
        "joined": joined,
        "pending": len(records) - joined,
        "rewards_sent": rewards_sent,
        "lost": rewards_sent - joined,
        "min_propensity": min((r.propensity for r in records), default=None),
    }
