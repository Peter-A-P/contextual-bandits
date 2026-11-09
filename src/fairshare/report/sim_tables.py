"""The regret and replay tables, and the check of the simulator's ranking against the replay's.

Read from ``results/runs`` (``fairshare sweep run``), never typed in. Every number is a mean
over the reporting seeds with a percentile bootstrap interval over seeds. The replay's seeds
are row orders and the policy's own randomness on the same 64,000 customers, so its interval
is conditional on those customers, which the table says.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from fairshare.env.simulator import FAMILIES
from fairshare.eval.regret import HORIZONS, RANKING_HORIZON, over_seeds, paired_difference

POLICY_LABEL = {
    "uniform": "Uniform random",
    "fixed-test": "Fixed A/B test, then commit",
    "epsilon-greedy": "Epsilon-greedy",
    "thompson": "Thompson sampling",
    "linear-thompson": "Linear Thompson sampling",
    "linucb": "LinUCB",
    "neural-linear": "Neural-linear Thompson",
    "vowpal-wabbit": "Vowpal Wabbit contextual bandit",
}
FAMILY_LABEL = {"lightgbm": "LightGBM", "logistic": "logistic"}


def load_runs(root: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Every collected results file, keyed by (kind, policy, environment)."""
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    folder = root / "results" / "runs"
    if not folder.exists():
        return out
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        first = data["runs"][0]
        if "visits" in first:
            kind, env = "gate", first["family"]
        elif "lags" in first:
            kind, env = "shift", first["family"]
        elif "remedy" in first:
            kind, env = first["remedy"], first["family"]
        elif "cap" in first:
            kind, env = f"capped-{first['cap']}", first["family"]
        elif "family" in first:
            kind, env = "simulate", first["family"]
        elif "campaign" in first:
            kind, env = "replay-obd", first["campaign"]
        else:
            kind, env = "replay", "hillstrom"
        out[(kind, first["policy"], env)] = data
    return out


def _per_seed(runs: list[dict[str, Any]], field: str, key: str) -> dict[int, float]:
    return {int(r["seed"]): float(r[field][key]) for r in runs}


def _fmt(summary: dict[str, Any], digits: int = 0) -> str:
    low, high = summary["ci"]
    return f"{summary['mean']:,.{digits}f} ({low:,.{digits}f} to {high:,.{digits}f})"


def regret_table(runs: dict[tuple[str, str, str], dict[str, Any]]) -> str:
    """Cumulative regret (expected visits lost to the best email) per policy and model."""
    head = " | ".join(f"Regret at {h // 1000}k rounds (95% CI)" for h in HORIZONS)
    lines = [f"| Policy | Outcome model | {head} |", "|---|---|" + "---|" * len(HORIZONS)]
    seeds = None
    for policy, label in POLICY_LABEL.items():
        for family in FAMILIES:
            data = runs.get(("simulate", policy, family))
            if data is None:
                continue
            n = len(data["runs"])
            seeds = n if seeds is None else seeds
            cells = [
                _fmt(over_seeds(_per_seed(data["runs"], "regret", str(h)))) for h in HORIZONS
            ]
            lines.append(f"| {label} | {FAMILY_LABEL[family]} | " + " | ".join(cells) + " |")
    if seeds is not None:
        lines += ["", f"{seeds} reporting seeds per row; regret is in expected visits."]
    return "\n".join(lines)


def replay_table(runs: dict[tuple[str, str, str], dict[str, Any]]) -> str:
    """Replay visit rate on real responses beside the simulator's, and the two rankings."""
    rows = []
    for policy, label in POLICY_LABEL.items():
        rep = runs.get(("replay", policy, "hillstrom"))
        if rep is None:
            continue
        value = over_seeds({int(r["seed"]): float(r["value"]) for r in rep["runs"]})
        kept = float(np.mean([r["kept"] for r in rep["runs"]]))
        sims = {}
        for family in FAMILIES:
            data = runs.get(("simulate", policy, family))
            if data is not None:
                per = _per_seed(data["runs"], "reward", str(RANKING_HORIZON))
                sims[family] = over_seeds({s: v / RANKING_HORIZON for s, v in per.items()})
        rows.append((policy, label, value, kept, sims))
    if not rows:
        return ""
    head = " | ".join(
        f"Simulator, {FAMILY_LABEL[f]}, first {RANKING_HORIZON // 1000}k rounds (95% CI)"
        for f in FAMILIES
    )
    lines = [
        f"| Policy | Replay visit rate on real responses (95% CI) | Rounds kept | {head} |",
        "|---|---|---|" + "---|" * len(FAMILIES),
    ]
    for _, label, value, kept, sims in rows:
        cells = [_fmt(sims[f], 4) if f in sims else "" for f in FAMILIES]
        start = f"| {label} | {_fmt(value, 4)} | {kept:,.0f} | "
        lines.append(start + " | ".join(cells) + " |")
    replay_order = [r[2]["mean"] for r in rows]
    notes = [""]
    for family in FAMILIES:
        if all(family in r[4] for r in rows):
            sim_order = [r[4][family]["mean"] for r in rows]
            rho = float(spearmanr(replay_order, sim_order).statistic)
            best_rep = rows[int(np.argmax(replay_order))][1]
            best_sim = rows[int(np.argmax(sim_order))][1]
            notes.append(
                f"- {FAMILY_LABEL[family]}: Spearman rank correlation with the replay "
                f"{rho:+.2f} over {len(rows)} policies; best in replay {best_rep}, best in "
                f"the simulator {best_sim}."
            )
    notes.append(
        "- The replay's interval is over row orders and the policy's own randomness on the "
        "same 64,000 customers, so it is conditional on those customers."
    )
    return "\n".join(lines + notes)


def obd_replay_table(runs: dict[tuple[str, str, str], dict[str, Any]]) -> str:
    """Replay click rate on the Open Bandit Dataset's All campaign, uniform log."""
    lines = [
        "| Policy | Replay click rate, OBD All (95% CI) | Rounds kept | Seeds |",
        "|---|---|---|---|",
    ]
    for policy, label in POLICY_LABEL.items():
        data = runs.get(("replay-obd", policy, "all"))
        if data is None:
            continue
        value = over_seeds({int(r["seed"]): float(r["value"]) for r in data["runs"]})
        kept = float(np.mean([r["kept"] for r in data["runs"]]))
        low, high = value["ci"]
        lines.append(
            f"| {label} | {100 * value['mean']:.3f}% ({100 * low:.3f}% to {100 * high:.3f}%) "
            f"| {kept:,.0f} | {value['n_seeds']} |"
        )
    return "\n".join(lines) if len(lines) > 2 else ""


def crossover_table(runs: dict[tuple[str, str, str], dict[str, Any]]) -> str:
    """Per learning policy and model: from which round it out-earns the fixed test."""
    from fairshare.eval.crossover import crossover_over_seeds
    from fairshare.sweep.runner import GRID

    horizon = max(HORIZONS) // 1000
    lines = [
        "| Policy | Outcome model | Learner ahead from, median rounds (95% CI) "
        f"| Learner still ahead at {horizon}k rounds, share of seeds (95% CI) "
        "| Fixed test ahead for good from, median rounds (95% CI) |",
        "|---|---|---|---|---|",
    ]

    def cell(out: dict[str, Any]) -> str:
        if out["median"] is None:
            return "never"
        low, high = out["ci"]
        return f"{out['median']:,.0f} ({low:,.0f} to {high:,.0f})"

    def on_seeds(out: dict[str, Any]) -> str:
        hits = round(out["share_crossed"] * out["n_seeds"])
        return f", on {hits} of {out['n_seeds']} seeds" if hits else ""

    for policy, label in POLICY_LABEL.items():
        if policy in ("uniform", "fixed-test"):
            continue
        for family in FAMILIES:
            data = runs.get(("simulate", policy, family))
            fixed = runs.get(("simulate", "fixed-test", family))
            if data is None or fixed is None:
                continue
            curves = {int(r["seed"]): r["expected_reward_grid"] for r in data["runs"]}
            base = {int(r["seed"]): r["expected_reward_grid"] for r in fixed["runs"]}
            ahead = crossover_over_seeds(curves, base, GRID)
            behind = crossover_over_seeds(base, curves, GRID)
            low, high = ahead["share_ci"]
            share = (
                f"{100 * ahead['share_crossed']:.0f}% ({100 * low:.0f}% to {100 * high:.0f}%) "
                f"of {ahead['n_seeds']}"
            )
            lines.append(
                f"| {label} | {FAMILY_LABEL[family]} | {cell(ahead)} | {share} "
                f"| {cell(behind)}{on_seeds(behind)} |"
            )
    if len(lines) == 2:
        return ""
    lines += [
        "",
        f"Medians are over the seeds where it happens within {horizon}k rounds, intervals "
        "bootstrapped over those seeds; the share's interval is Wilson's.",
    ]
    return "\n".join(lines)


SEGMENTS = ("Rural", "Suburban", "Urban", "New customers", "Returning customers")


def burden_table(runs: dict[tuple[str, str, str], dict[str, Any]]) -> str:
    """Each segment's burden ratio over the whole run, per policy and outcome model."""
    from fairshare.eval.burden import burden_over_seeds, customer_share

    horizon = max(HORIZONS)
    shares: dict[str, float] = {}
    rows = []
    for policy, label in POLICY_LABEL.items():
        for family in FAMILIES:
            data = runs.get(("simulate", policy, family))
            if data is None:
                continue
            cells = []
            for segment in SEGMENTS:
                shares.setdefault(segment, customer_share(data["runs"], segment, horizon))
                b = burden_over_seeds(data["runs"], segment, horizon)
                low, high = b["ci"]
                cells.append(f"{b['mean']:.2f} ({low:.2f} to {high:.2f})")
            rows.append(f"| {label} | {FAMILY_LABEL[family]} | " + " | ".join(cells) + " |")
    if not rows:
        return ""
    head = " | ".join(f"{s} ({100 * shares[s]:.0f}% of customers)" for s in SEGMENTS)
    lines = [
        f"| Policy | Outcome model | {head} |",
        "|---|---|" + "---|" * len(SEGMENTS),
        *rows,
        "",
        f"Burden ratio over {horizon // 1000}k rounds, 95% CI over seeds: a segment's share of "
        "the regret over its share of the customers; 1.0 is its fair share.",
    ]
    return "\n".join(lines)


ZIP_SEGMENTS = ("Rural", "Suburban", "Urban")


def _variant_table(
    runs: dict[tuple[str, str, str], dict[str, Any]],
    variants: list[tuple[str, str]],
    *,
    column: str,
    cost: str,
) -> str:
    """Each policy that ran in any of ``variants`` (label, kind), beside its uncapped run."""
    from fairshare.eval.burden import burden_over_seeds
    from fairshare.eval.regret import paired_difference

    horizon = max(HORIZONS)
    key = str(horizon)
    kinds = {kind for _, kind in variants}
    present = {k[1] for k in runs if k[0] in kinds}
    rows = []
    for policy in (p for p in POLICY_LABEL if p in present):
        for family in FAMILIES:
            base = runs.get(("simulate", policy, family))
            if base is None:
                continue
            free = _per_seed(base["runs"], "regret", key)
            for label, kind in [("none", "simulate"), *variants]:
                data = runs.get((kind, policy, family))
                if data is None:
                    continue
                per = _per_seed(data["runs"], "regret", key)
                change = "" if kind == "simulate" else _fmt(paired_difference(per, free))
                rural = burden_over_seeds(data["runs"], "Rural", horizon)
                low, high = rural["ci"]
                final = []
                for segment in ZIP_SEGMENTS:
                    rate = {
                        int(r["seed"]): 1000
                        * float(r["segments"][segment]["final_regret_rate"])
                        for r in data["runs"]
                        if r["segments"][segment]["final_regret_rate"] is not None
                    }
                    final.append(_fmt(over_seeds(rate), 1))
                rows.append(
                    f"| {POLICY_LABEL[policy]} | {FAMILY_LABEL[family]} | {label} "
                    f"| {_fmt(over_seeds(per))} | {change} "
                    f"| {rural['mean']:.2f} ({low:.2f} to {high:.2f}) | "
                    + " | ".join(final)
                    + " |"
                )
    if not rows:
        return ""
    finals = " | ".join(
        f"Final regret per 1,000 {s.lower()} customers (95% CI)" for s in ZIP_SEGMENTS
    )
    return "\n".join(
        [
            f"| Policy | Outcome model | {column} | Regret at {horizon // 1000}k rounds "
            f"(95% CI) | {cost}, paired (95% CI) | Rural burden ratio (95% CI) | {finals} |",
            "|---|---|---|---|---|---|" + "---|" * len(ZIP_SEGMENTS),
            *rows,
            "",
            f"Final regret is per customer over the last tenth of the {horizon // 1000}k "
            "rounds, in expected visits per 1,000; the change is the run's regret minus the "
            "plain policy's on the same seed.",
        ]
    )


def cap_table(runs: dict[tuple[str, str, str], dict[str, Any]]) -> str:
    """Each capped policy at each cap: its regret, the cap's cost, and who it protects."""
    from fairshare.sweep.runner import CAPS

    variants = [(f"{c:g}", f"capped-{c}") for c in CAPS]
    return _variant_table(runs, variants, column="Cap", cost="Cost of the cap")


REMEDY_LABEL = {
    "by-zip": "One model per zip code type",
    "floor-0.05": "Floor of 5% when over its share",
    "floor-0.2": "Floor of 20% when over its share",
}


def remedy_table(runs: dict[tuple[str, str, str], dict[str, Any]]) -> str:
    """Each remedy beside the plain policy: regret, its change, and who it protects."""
    variants = [(label, kind) for kind, label in REMEDY_LABEL.items()]
    return _variant_table(runs, variants, column="Remedy", cost="Change in regret")


SHIFT_LABEL = {
    "thompson": "Thompson sampling, stationary",
    "discounted-thompson": "Discounted Thompson sampling",
    "sliding-window-ucb": "Sliding-window UCB",
    "change-detect-thompson": "Thompson sampling with a change detector",
    "linear-thompson": "Linear Thompson sampling, stationary (reference)",
}


def shift_table(runs: dict[tuple[str, str, str], dict[str, Any]]) -> str:
    """Detection lag and the regret inside it per shift, and false alarms when quiet."""
    from fairshare.eval.lag import lag_over_seeds

    def lag_cell(lags: list[dict[str, Any]]) -> str:
        out = lag_over_seeds(lags)
        censored = f"{100 * out['censored_share']:.0f}% censored"
        if out["median"] is None:
            return f"never detected ({censored})"
        low, high = out["ci"]
        return f"{out['median']:,.0f} ({low:,.0f} to {high:,.0f}); {censored}"

    lines = [
        "| Policy | Outcome model | Detection lag, fatigue, median rounds (95% CI) "
        "| Detection lag, swap | Regret in the window, fatigue (95% CI) "
        "| Regret in the window, swap (95% CI) | False alarms per 10k quiet rounds (95% CI) |",
        "|---|---|---|---|---|---|---|",
    ]
    for policy, label in SHIFT_LABEL.items():
        for family in FAMILIES:
            data = runs.get(("shift", policy, family))
            if data is None:
                continue
            rs = data["runs"]
            cells = [lag_cell([r["lags"][k] for r in rs]) for k in ("fatigue", "swap")]
            for k in ("fatigue", "swap"):
                window = {int(r["seed"]): float(r["lags"][k]["window_regret"]) for r in rs}
                cells.append(_fmt(over_seeds(window)))
            if "quiet_alarms" in rs[0]:
                rate = {
                    int(r["seed"]): 10_000 * r["quiet_alarms"] / r["quiet_rounds"] for r in rs
                }
                cells.append(_fmt(over_seeds(rate), 2))
            else:
                cells.append("no detector")
            lines.append(f"| {label} | {FAMILY_LABEL[family]} | " + " | ".join(cells) + " |")
    if len(lines) == 2:
        return ""
    return "\n".join(
        [
            *lines,
            "",
            "Lag counts the customers whose best email the shift changes, until more than "
            "half of their last 200 decisions go to the new best; a run that never gets there "
            "before the next shift is censored, left out of the median and counted. The "
            "window's regret is every customer's, from the shift to the detection or the "
            "censoring point.",
        ]
    )


def bench_table(root: Path) -> str:
    """The online loop's latency at each load level measured, from ``results/bench-c*.json``."""
    paths = sorted(
        (root / "results").glob("bench-c*.json"), key=lambda p: int(p.stem.split("-c")[1])
    )
    if not paths:
        return ""
    lines = [
        "| Load | Decide p50 ms (95% CI) | Decide p99 ms (95% CI) | Reward p50 ms (95% CI) "
        "| Reward p99 ms (95% CI) | Decisions a second, one run | Rewards lost | Machine |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for path in paths:
        b = json.loads(path.read_text(encoding="utf-8"))
        if not b.get("machine") or not b.get("price_date"):
            msg = f"{path.name} does not name its machine and price date"
            raise ValueError(msg)
        cells = []
        for kind in ("decide", "reward"):
            for q in ("p50_ms", "p99_ms"):
                low, high = b[kind][q]["ci"]
                cells.append(f"{b[kind][q]['value']:.1f} ({low:.1f} to {high:.1f})")
        clients = "client" if b["concurrency"] == 1 else "clients"
        lines.append(
            f"| {b['concurrency']} {clients}, {b['decisions']:,} decisions | "
            + " | ".join(cells)
            + f" | {b['decisions_per_second']:,.0f} | {b['audit']['lost']} of "
            f"{b['audit']['rewards_sent']:,} | {b['machine']}, US${b['price_usd_hour']:.4f} "
            f"an hour on {b['price_date']} |"
        )
    return "\n".join(lines)


GATE_LEDGER = Path("results") / "gate" / "ledger.jsonl"


def gate_table(root: Path, runs: dict[tuple[str, str, str], dict[str, Any]]) -> str:
    """03's gate decision per candidate, with an interval over seeds beside the gate's own.

    The gate's interval resamples the 200,000 contacts as if each were independent; contacts
    in one run share the policy's state, so the interval over the 200 seeds, from the
    committed gate runs, is the more honest width of the two.
    """
    path = root / GATE_LEDGER
    if not path.exists():
        return ""
    lines = [
        "| Candidate against the fixed test | Outcome model | Visit rate, test / candidate "
        "| Difference, gate (95% CI, by contact) | Difference over seeds (95% CI) "
        "| Margin | Verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        policy = record["candidate"]["label"].split("/", 1)[1]
        for s in record["suites"]:
            family = s["suite"]
            rates = {}
            for p in (record["baseline"]["label"].split("/", 1)[1], policy):
                rates[p] = {
                    r["seed"]: 100 * float(np.mean(r["visits"]))
                    for r in runs[("gate", p, family)]["runs"]
                }
            base, cand = rates.values()
            diff = paired_difference(cand, base)
            low, high = diff["ci"]
            lines.append(
                f"| {POLICY_LABEL[policy]} | {FAMILY_LABEL[family]} | "
                f"{100 * s['baseline_accuracy']:.2f}% / {100 * s['candidate_accuracy']:.2f}% | "
                f"{100 * s['difference']:+.2f} ({100 * s['lo']:+.2f} to {100 * s['hi']:+.2f}) "
                f"points | {diff['mean']:+.2f} ({low:+.2f} to {high:+.2f}) points | "
                f"-{100 * s['delta']:.1f} points | "
                f"{s['verdict']}, record {record['record_id']} |"
            )
    return "\n".join(lines)
