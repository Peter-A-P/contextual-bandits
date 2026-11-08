"""The watchdog on the rented machine: power off after thirty idle minutes or twelve hours up.

It runs on the machine itself, as a systemd service, so a dropped laptop connection cannot
leave it billing (16 lost about US$15 to machines left running). Ported from project 19's idle
guard, which has run on its machine since 2026-11-07.

Idle means whole-machine CPU busy at or under a threshold on every sample across the window,
read from /proc/stat between two samples. The threshold is half of one core's share of the
machine by default (1.6% on 32 vCPUs): a fixed 10% would call a machine with one core flat out
idle on anything over ten vCPUs and power off a long single-threaded step. Powering off is
``shutdown -h now``; the instance is launched with shutdown behaviour "stop", so it stops
billing for compute and keeps only its disk.
"""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path


def half_a_core_pct(cpus: int | None = None) -> float:
    """The whole-machine busy percentage that half of one core amounts to."""
    n = cpus if cpus is not None else (os.cpu_count() or 1)
    return 50.0 / max(n, 1)


@dataclass(frozen=True, slots=True)
class WatchdogPolicy:
    """When to power off: idle for ``idle_minutes``, or up for ``max_hours``."""

    idle_minutes: float = 30.0
    busy_idle_pct: float = field(default_factory=half_a_core_pct)
    max_hours: float = 12.0


def read_cpu_times(stat: Path = Path("/proc/stat")) -> tuple[int, int]:
    """(idle, total) jiffies from the aggregate cpu line; idle includes iowait."""
    fields = stat.read_text().splitlines()[0].split()
    if fields[0] != "cpu":
        msg = f"unexpected first line in {stat}: {fields[0]}"
        raise RuntimeError(msg)
    values = [int(v) for v in fields[1:]]
    idle = values[3] + (values[4] if len(values) > 4 else 0)
    return idle, sum(values[:8])


def busy_pct(before: tuple[int, int], after: tuple[int, int]) -> float:
    """Whole-machine busy percentage between two samples."""
    d_idle = after[0] - before[0]
    d_total = after[1] - before[1]
    if d_total <= 0:
        return 0.0
    return 100.0 * (1.0 - d_idle / d_total)


@dataclass(slots=True)
class Tracker:
    """The idle window and the lifetime, observed one sample at a time."""

    policy: WatchdogPolicy
    started_at: float
    idle_since: float | None = None

    def observe(self, at: float, busy: float) -> str | None:
        """The reason to power off now, or None."""
        p = self.policy
        if at - self.started_at >= p.max_hours * 3600:
            return f"up {(at - self.started_at) / 3600:.1f} h, past {p.max_hours} h"
        if busy <= p.busy_idle_pct:
            if self.idle_since is None:
                self.idle_since = at
            if at - self.idle_since >= p.idle_minutes * 60:
                return f"idle {(at - self.idle_since) / 60:.0f} min at {busy:.1f}% CPU"
        else:
            self.idle_since = None
        return None


def power_off() -> None:
    """Halt the machine; its shutdown behaviour turns that into a stopped instance."""
    subprocess.run(["sudo", "/usr/sbin/shutdown", "-h", "now"], check=False)


def watch(
    policy: WatchdogPolicy,
    *,
    poll_s: float = 60.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    sample: Callable[[], tuple[int, int]] = read_cpu_times,
    act: Callable[[], None] = power_off,
    log: Callable[[str], None] = print,
    max_polls: int | None = None,
) -> str | None:
    """Sample every ``poll_s`` seconds; act once when the policy says so and return why."""
    tracker = Tracker(policy, started_at=clock())
    before = sample()
    polls = 0
    while max_polls is None or polls < max_polls:
        polls += 1
        sleep(poll_s)
        after = sample()
        reason = tracker.observe(clock(), busy_pct(before, after))
        before = after
        if reason is not None:
            log(f"powering off: {reason}")
            act()
            return reason
    return None
