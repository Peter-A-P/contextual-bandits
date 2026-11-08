"""The sealed shift schedule: what changes in the simulator, and when, unknown to the policies.

PLAN.md section 2.5. One schedule, generated from ``SHIFT_SEED``, holds three periods:

- **quiet**: no shift; a change detector that fires here raises a false alarm.
- **fatigue**: one email's effect over no email decays linearly by ``fraction`` over
  ``window`` rounds, for every customer. The email is the one best for the most customers.
- **swap**: in one zip code type, the best and second-best arms (by that segment's mean
  rate once fatigue has finished) trade places, at once.

The schedule's hash is committed to ``manifests/shift-schedule.sha256`` before any policy
runs on it; the schedule itself is committed after the runs. Because it is generated from a
seed, the test regenerates it and checks the committed hash, so it cannot be changed quietly
in either direction. The arms are named by rule ("best for the most customers"), not index,
and resolved against each outcome model's rates when a run starts.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from fairshare.data.registry import repo_root
from fairshare.ope.feedback import Float, Int

SHIFT_SEED = 20261114
SCHEDULE_JSON = Path("manifests") / "shift-schedule.json"
SCHEDULE_HASH = Path("manifests") / "shift-schedule.sha256"
#: The control arm (no email), the baseline an email's effect is measured from.
CONTROL = 2
ZIP_TYPES = ("Rural", "Suburban", "Urban")
#: The source data spells one zip code type "Surburban"; the schedule uses the plain word.
SOURCE_SPELLING = {"Suburban": "Surburban"}


class ScheduleError(RuntimeError):
    """The schedule does not match its committed hash."""


def generate(seed: int = SHIFT_SEED) -> dict[str, Any]:
    """The schedule drawn from ``seed``; plain JSON, so it can be hashed and published."""
    rng = np.random.default_rng(seed)
    fatigue_start = int(rng.integers(50_000, 60_001))
    window = int(rng.integers(5_000, 15_001))
    fraction = round(float(rng.uniform(0.5, 0.8)), 3)
    swap_start = int(rng.integers(100_000, 110_001))
    segment = ZIP_TYPES[int(rng.integers(0, len(ZIP_TYPES)))]
    return {
        "seed": seed,
        "n_rounds": 160_000,
        "quiet": {"start": 20_000, "end": fatigue_start},
        "fatigue": {
            "arm": "the email best for the most customers",
            "start": fatigue_start,
            "window": window,
            "fraction": fraction,
        },
        "swap": {
            "segment": segment,
            "arms": "the segment's best and second-best by mean rate after fatigue",
            "start": swap_start,
        },
    }


def digest(schedule: dict[str, Any]) -> str:
    """SHA-256 of the canonical JSON (sorted keys, no whitespace)."""
    text = json.dumps(schedule, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def committed_hash(root: Path | None = None) -> str:
    """The hash committed before any policy ran on the schedule."""
    base = root if root is not None else repo_root()
    return (base / SCHEDULE_HASH).read_text(encoding="utf-8").split()[0]


def load(root: Path | None = None) -> dict[str, Any]:
    """The schedule, refused unless it matches the committed hash."""
    schedule = generate()
    expected = committed_hash(root)
    if digest(schedule) != expected:
        msg = f"shift schedule hash {digest(schedule)} does not match the sealed {expected}"
        raise ScheduleError(msg)
    return schedule


@dataclass(frozen=True, slots=True)
class Shifts:
    """A schedule resolved against one outcome model's rates and the customers' zip types."""

    schedule: dict[str, Any]
    fatigue_arm: int
    swap_rows: np.ndarray
    swap_arms: tuple[int, int]

    @classmethod
    def resolve(cls, schedule: dict[str, Any], mu: Float, zip_type: np.ndarray) -> Shifts:
        """Name the arms the schedule's rules pick under ``mu``."""
        fatigue_arm = int(np.bincount(mu.argmax(axis=1), minlength=mu.shape[1]).argmax())
        if fatigue_arm == CONTROL:
            msg = "the arm best for the most customers is no email; fatigue needs an email"
            raise ValueError(msg)
        tired = _fatigued(mu, fatigue_arm, schedule["fatigue"]["fraction"])
        segment = schedule["swap"]["segment"]
        rows = np.asarray(zip_type) == SOURCE_SPELLING.get(segment, segment)
        if not rows.any():
            msg = f"no customers in the swap's segment {segment!r}"
            raise ValueError(msg)
        order = np.argsort(tired[rows].mean(axis=0))[::-1]
        return cls(schedule, fatigue_arm, rows, (int(order[0]), int(order[1])))

    def at(self, rounds: Int, mu_rows: Float, rows: Int) -> Float:
        """The expected rates of each round's customer at that round, shape (n, arms)."""
        f = self.schedule["fatigue"]
        progress = np.clip((rounds - f["start"]) / f["window"], 0.0, 1.0)
        out = mu_rows.copy()
        effect = mu_rows[:, self.fatigue_arm] - mu_rows[:, CONTROL]
        out[:, self.fatigue_arm] = mu_rows[:, CONTROL] + (1 - f["fraction"] * progress) * effect
        hit = self.swap_rows[rows] & (rounds >= self.schedule["swap"]["start"])
        a, b = self.swap_arms
        out[hit, a], out[hit, b] = out[hit, b], out[hit, a].copy()
        return out


def _fatigued(mu: Float, arm: int, fraction: float) -> Float:
    out = mu.copy()
    out[:, arm] = mu[:, CONTROL] + (1 - fraction) * (mu[:, arm] - mu[:, CONTROL])
    return out
