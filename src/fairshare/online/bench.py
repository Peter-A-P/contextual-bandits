"""The decision loop's latency under a stated load (PLAN.md section 2.8).

A closed loop of ``concurrency`` clients, each sending a decision, then its reward, then the
next decision, against the service at ``url``. Contexts are Hillstrom customers as the policy
sees them, and each reward is a visit drawn from the logistic outcome model's rate for that
customer and email, so the statistics the service updates are realistic in size and change.
Latency is measured at the client, per request, after ``warmup`` decisions; p50 and p99 come
with percentile bootstrap intervals over requests. The log is audited at the end: every
decision has a valid propensity and every reward sent was joined once.

Nothing timed is reported from the laptop (CLAUDE.md): the result names the machine it ran
on, and the report refuses one that does not.
"""

from __future__ import annotations

import asyncio
import json
import platform
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fairshare.ope.estimators import percentile_interval

if TYPE_CHECKING:
    import httpx


def quantile_with_interval(
    values: np.ndarray, q: float, *, n_boot: int = 2_000, seed: int = 0, level: float = 0.95
) -> dict[str, Any]:
    """The ``q`` quantile of ``values`` with a percentile bootstrap interval."""
    rng = np.random.default_rng(seed)
    point = float(np.quantile(values, q))
    boots = np.array(
        [
            np.quantile(values[rng.integers(0, values.size, values.size)], q)
            for _ in range(n_boot)
        ]
    )
    return {"value": point, "ci": percentile_interval(boots, level)}


async def _client(
    http: httpx.AsyncClient,
    url: str,
    rows: np.ndarray,
    x: np.ndarray,
    mu: np.ndarray,
    rng: np.random.Generator,
    out: dict[str, list[float]],
) -> None:
    for row in rows:
        t0 = time.perf_counter()
        response = await http.post(f"{url}/decide", json={"context": x[row].tolist()})
        out["decide"].append(time.perf_counter() - t0)
        response.raise_for_status()
        d = response.json()
        visit = float(rng.random() < mu[row, d["action"]])
        t1 = time.perf_counter()
        sent = await http.post(
            f"{url}/reward", json={"decision_id": d["decision_id"], "reward": visit}
        )
        out["reward"].append(time.perf_counter() - t1)
        sent.raise_for_status()


async def _run(
    url: str, n: int, concurrency: int, x: np.ndarray, mu: np.ndarray, seed: int
) -> tuple[dict[str, list[float]], float]:
    import httpx

    rng = np.random.default_rng(seed)
    rows = rng.integers(0, x.shape[0], size=n)
    out: dict[str, list[float]] = {"decide": [], "reward": []}
    limits = httpx.Limits(max_connections=concurrency)
    async with httpx.AsyncClient(limits=limits, timeout=30.0) as http:
        start = time.perf_counter()
        await asyncio.gather(
            *(
                _client(http, url, chunk, x, mu, np.random.default_rng([seed, i]), out)
                for i, chunk in enumerate(np.array_split(rows, concurrency))
            )
        )
        elapsed = time.perf_counter() - start
    return out, elapsed


def bench(
    url: str,
    *,
    n: int = 20_000,
    concurrency: int = 16,
    warmup: int = 1_000,
    seed: int = 20261117,
    machine: str,
    price_usd_hour: float,
    price_date: str,
) -> dict[str, Any]:
    """Run the load and summarise it; ``machine`` and its price are required, not inferred."""
    from fairshare.sweep.runner import _hillstrom, cached_rates

    data, x = _hillstrom()
    mu = cached_rates(data, "logistic")
    asyncio.run(_run(url, warmup, concurrency, x, mu, seed + 1))
    times, elapsed = asyncio.run(_run(url, n, concurrency, x, mu, seed))
    summary: dict[str, Any] = {
        "machine": machine,
        "host": platform.node(),
        "price_usd_hour": price_usd_hour,
        "price_date": price_date,
        "decisions": n,
        "concurrency": concurrency,
        "warmup": warmup,
        "client": "closed loop on the same machine as the service (httpx, asyncio)",
        "decisions_per_second": n / elapsed,
    }
    for kind, values in times.items():
        ms = 1_000 * np.asarray(values)
        summary[kind] = {
            "p50_ms": quantile_with_interval(ms, 0.5),
            "p99_ms": quantile_with_interval(ms, 0.99),
        }
    return summary


def write(summary: dict[str, Any], audit: dict[str, Any], root: Path) -> Path:
    """``results/bench-c{concurrency}.json``, with the log's audit beside the timings."""
    path = root / "results" / f"bench-c{summary['concurrency']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({**summary, "audit": audit}, indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path
