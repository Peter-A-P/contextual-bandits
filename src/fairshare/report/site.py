"""The site's numbers: the strings its pages print and the series its charts draw.

Written by ``fairshare report`` from the same ``results/`` that fill the README's tables, so
the site and the repository cannot disagree. ``web/*.html`` asks for strings by ``{{token}}``;
:func:`values` computes every string the pages may ask for and :func:`write` keeps the ones
they do ask for, refusing a token nothing computes. ``web/data.json`` holds the charts'
series. The page formats and draws; it computes nothing.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from fairshare.env.simulator import FAMILIES
from fairshare.eval.burden import burden_over_seeds
from fairshare.eval.crossover import crossover_over_seeds
from fairshare.eval.lag import lag_over_seeds
from fairshare.eval.regret import HORIZONS, RANKING_HORIZON, over_seeds, paired_difference
from fairshare.report.sim_tables import (
    GATE_LEDGER,
    POLICY_LABEL,
    REMEDY_LABEL,
    SHIFT_LABEL,
    load_runs,
)
from fairshare.report.tables import CAMPAIGN_LABEL, ESTIMATOR_LABEL, ope_results

WEB = Path("web")
VALUES = Path("results") / "site-values.json"
DATA = WEB / "data.json"
TOKEN = re.compile(r"\{\{(\w+)\}\}")
#: Tokens ``site.py build`` fills itself.
BUILDER_TOKENS = frozenset({"architecture_sections"})

SHORT = {
    "uniform": "unif",
    "fixed-test": "fixed",
    "epsilon-greedy": "eg",
    "thompson": "ts",
    "linear-thompson": "lts",
    "linucb": "linucb",
    "neural-linear": "neural",
    "vowpal-wabbit": "vw",
    "discounted-thompson": "disc",
    "sliding-window-ucb": "swucb",
    "change-detect-thompson": "cd",
}
FAM = {"lightgbm": "lgb", "logistic": "log"}
LEARNERS = (
    "epsilon-greedy",
    "thompson",
    "linear-thompson",
    "linucb",
    "neural-linear",
    "vowpal-wabbit",
)
#: The learners the race chart draws against the fixed test.
RACE = ("thompson", "linear-thompson", "neural-linear")
#: Every this many rounds, a point on the race chart.
RACE_STEP = 2_000
HORIZON = max(HORIZONS)

Runs = dict[tuple[str, str, str], dict[str, Any]]


def _n(x: float, digits: int = 0) -> str:
    return f"{x:,.{digits}f}"


def _ci(s: dict[str, Any], digits: int = 0, scale: float = 1.0) -> str:
    low, high = s["ci"]
    return f"{_n(scale * low, digits)} to {_n(scale * high, digits)}"


def _pct(x: float, digits: int = 0) -> str:
    return f"{100 * x:.{digits}f}%"


def _signed(x: float, digits: int = 0) -> str:
    return f"{100 * x:+.{digits}f}%"


def _per_seed(runs: list[dict[str, Any]], key: str) -> dict[int, float]:
    return {int(r["seed"]): float(r["regret"][key]) for r in runs}


def _summary(s: dict[str, Any], scale: float = 1.0) -> dict[str, float]:
    low, high = s["ci"]
    return {"mean": scale * s["mean"], "low": scale * low, "high": scale * high}


# ------------------------------------------------------------------------------- sections


def _ope(v: dict[str, str], data: dict[str, Any], root: Path) -> None:
    results = ope_results(root)
    panels = []
    for r in results:
        c = CAMPAIGN_LABEL[r["campaign"]].lower().replace("'", "")
        choices = {k: r["estimators"][k]["choice"] for k in ESTIMATOR_LABEL}
        first = next(iter(choices.values()))
        lifts = [ch["estimated_lift"] for ch in choices.values()]
        errors = [r["estimators"][k]["relative_error"] for k in ESTIMATOR_LABEL]
        v[f"ope_{c}_true"] = _signed(first["true_lift"])
        v[f"ope_{c}_true_ci"] = (
            f"{_signed(first['true_lift_ci'][0])} to {_signed(first['true_lift_ci'][1])}"
        )
        v[f"ope_{c}_low"] = f"{100 * min(lifts):.0f}"
        v[f"ope_{c}_high"] = f"{100 * max(lifts):.0f}%"
        v[f"ope_{c}_correct"] = (
            f"{sum(ch['correct'] for ch in choices.values())} of {len(choices)}"
        )
        v[f"ope_{c}_err_low"] = _signed(min(errors), 1)
        v[f"ope_{c}_err_high"] = _signed(max(errors), 1)
        v[f"ope_{c}_uniform_rows"] = _n(r["uniform_rows"])
        v[f"ope_{c}_truth_rows"] = _n(r["truth_rows"])
        panels.append(
            {
                "campaign": CAMPAIGN_LABEL[r["campaign"]],
                "truth": {
                    "mean": first["true_lift"],
                    "low": first["true_lift_ci"][0],
                    "high": first["true_lift_ci"][1],
                },
                "estimators": [
                    {
                        "label": ESTIMATOR_LABEL[k],
                        "mean": ch["estimated_lift"],
                        "low": ch["estimated_lift_ci"][0],
                        "high": ch["estimated_lift_ci"][1],
                    }
                    for k, ch in choices.items()
                ],
            }
        )
    every = all(
        r["estimators"][k]["choice"]["correct"] for r in results for k in ESTIMATOR_LABEL
    )
    v["ope_all_correct"] = "every" if every else "not every"
    v["ope_n_estimators"] = str(len(ESTIMATOR_LABEL))
    v["ope_seal"] = results[0]["seal_sha256"] if results else ""
    v["ope_seal_short"] = v["ope_seal"][:12]
    data["ope"] = panels


def _regret(v: dict[str, str], data: dict[str, Any], runs: Runs) -> None:
    key = str(HORIZON)
    rows: dict[str, Any] = {f: [] for f in FAMILIES}
    for policy, label in POLICY_LABEL.items():
        for family in FAMILIES:
            d = runs.get(("simulate", policy, family))
            if d is None:
                continue
            tag = f"{SHORT[policy]}_{FAM[family]}"
            s = over_seeds(_per_seed(d["runs"], key))
            v[f"regret_{tag}"] = _n(s["mean"])
            v[f"regret_{tag}_ci"] = _ci(s)
            for h in HORIZONS:
                sh = over_seeds(_per_seed(d["runs"], str(h)))
                v[f"regret{h // 1000}k_{tag}"] = _n(sh["mean"])
            rows[family].append({"policy": policy, "label": label, **_summary(s)})
    from fairshare.eval.seeds import TUNING_SEEDS
    from fairshare.sweep.runner import GRID

    v["n_seeds"] = str(len(runs[("simulate", "fixed-test", FAMILIES[0])]["runs"]))
    v["n_tuning_seeds"] = str(len(TUNING_SEEDS))
    v["grid"] = _n(GRID)
    table = []
    for policy, label in POLICY_LABEL.items():
        cells = []
        for family in FAMILIES:
            d = runs[("simulate", policy, family)]
            for h in (10_000, HORIZON):
                s = over_seeds(_per_seed(d["runs"], str(h)))
                cells.append(
                    f'<td class="num">{_n(s["mean"])} '
                    f'<span class="interval">({_ci(s)})</span></td>'
                )
        ref = ' class="reference"' if policy == "fixed-test" else ""
        table.append(f'<tr{ref}><th scope="row">{label}</th>{"".join(cells)}</tr>')
    v["regret_rows"] = "".join(table)
    v["horizon"] = _n(HORIZON)
    v["horizon_k"] = f"{HORIZON // 1000}k"
    config = runs[("simulate", "fixed-test", FAMILIES[0])]["config"]["policies"]["fixed-test"]
    v["fixed_test_rounds"] = _n(3 * config["n_per_arm"])
    v["fixed_test_rounds_obd"] = _n(80 * config["n_per_arm"])
    data["regret"] = rows


def _race(v: dict[str, str], data: dict[str, Any], runs: Runs) -> None:
    from fairshare.sweep.runner import GRID

    stride = RACE_STEP // GRID
    out: dict[str, Any] = {}
    for family in FAMILIES:
        fixed = runs[("simulate", "fixed-test", family)]["runs"]
        base = {int(r["seed"]): np.asarray(r["expected_reward_grid"]) for r in fixed}
        series = []
        for policy in LEARNERS:
            d = runs.get(("simulate", policy, family))
            if d is None:
                continue
            tag = f"{SHORT[policy]}_{FAM[family]}"
            curves = {int(r["seed"]): r["expected_reward_grid"] for r in d["runs"]}
            gb = {s: list(c) for s, c in base.items()}
            ahead = crossover_over_seeds(curves, gb, GRID)
            behind = crossover_over_seeds(gb, curves, GRID)
            n = ahead["n_seeds"]
            v[f"ahead_{tag}"] = _pct(ahead["share_crossed"])
            low, high = ahead["share_ci"]
            v[f"ahead_{tag}_ci"] = f"{_pct(low)} to {_pct(high)}"
            hits = round(behind["share_crossed"] * behind["n_seeds"])
            v[f"overtaken_{tag}"] = f"{hits} of {n}"
            v[f"overtaken_{tag}_median"] = (
                _n(behind["median"]) if behind["median"] is not None else "never"
            )
            if policy not in RACE:
                continue
            seeds = sorted(curves)
            gap = np.stack([np.asarray(curves[s]) - base[s] for s in seeds])
            idx = np.arange(stride - 1, gap.shape[1], stride)
            rng = np.random.default_rng(0)
            draws = rng.integers(0, len(seeds), size=(2_000, len(seeds)))
            boot = gap[:, idx][draws].mean(axis=1)
            series.append(
                {
                    "policy": policy,
                    "label": POLICY_LABEL[policy],
                    "mean": np.round(gap[:, idx].mean(axis=0), 1).tolist(),
                    "low": np.round(np.percentile(boot, 2.5, axis=0), 1).tolist(),
                    "high": np.round(np.percentile(boot, 97.5, axis=0), 1).tolist(),
                }
            )
        out[family] = {
            "rounds": [int((i + 1) * GRID) for i in range(stride - 1, 400, stride)],
            "series": series,
        }
    data["race"] = out


def _replay(v: dict[str, str], data: dict[str, Any], runs: Runs) -> None:
    from scipy.stats import spearmanr

    rows: list[dict[str, Any]] = []
    for policy, label in POLICY_LABEL.items():
        rep = runs.get(("replay", policy, "hillstrom"))
        if rep is None:
            continue
        value = over_seeds({int(r["seed"]): float(r["value"]) for r in rep["runs"]})
        sims: dict[str, dict[str, float]] = {}
        for family in FAMILIES:
            d = runs[("simulate", policy, family)]
            per = {
                int(r["seed"]): float(r["reward"][str(RANKING_HORIZON)]) / RANKING_HORIZON
                for r in d["runs"]
            }
            sims[family] = _summary(over_seeds(per))
        kept = float(np.mean([r["kept"] for r in rep["runs"]]))
        rows.append(
            {"policy": policy, "label": label, "replay": _summary(value), **sims, "kept": kept}
        )
    for family in FAMILIES:
        rho = float(
            spearmanr(
                [r["replay"]["mean"] for r in rows], [r[family]["mean"] for r in rows]
            ).statistic
        )
        v[f"rho_{FAM[family]}"] = f"{rho:+.2f}"
    best = max(rows, key=lambda r: r["replay"]["mean"])
    v["replay_best"] = best["label"]
    v["replay_kept"] = _n(round(float(np.mean([r["kept"] for r in rows])), -3))
    share = float(
        np.mean(
            [
                r["kept_share"]
                for p in POLICY_LABEL
                if ("replay", p, "hillstrom") in runs
                for r in runs[("replay", p, "hillstrom")]["runs"]
            ]
        )
    )
    v["replay_kept_share"] = (
        "one in three" if round(1 / share) == 3 else f"one in {round(1 / share)}"
    )
    v["ranking_rounds"] = _n(RANKING_HORIZON)
    v["n_policies"] = str(len(rows))
    data["replay"] = rows

    obd = []
    for policy, label in POLICY_LABEL.items():
        found = runs.get(("replay-obd", policy, "all"))
        if found is None:
            continue
        s = over_seeds({int(r["seed"]): float(r["value"]) for r in found["runs"]})
        v[f"obd_{SHORT[policy]}"] = _pct(s["mean"], 3)
        v[f"obd_{SHORT[policy]}_ci"] = f"{_pct(s['ci'][0], 3)} to {_pct(s['ci'][1], 3)}"
        v["obd_seeds"] = str(s["n_seeds"])
        v["obd_kept"] = _n(round(float(np.mean([r["kept"] for r in found["runs"]])), -3))
        obd.append({"policy": policy, "label": label, **_summary(s)})
    data["obd"] = obd


def _burden(v: dict[str, str], data: dict[str, Any], runs: Runs) -> None:
    from fairshare.eval.burden import customer_share
    from fairshare.sweep.runner import CAPS

    rows: dict[str, Any] = {f: [] for f in FAMILIES}
    for policy, label in POLICY_LABEL.items():
        for family in FAMILIES:
            d = runs.get(("simulate", policy, family))
            if d is None:
                continue
            tag = f"{SHORT[policy]}_{FAM[family]}"
            b = burden_over_seeds(d["runs"], "Rural", HORIZON)
            v[f"rural_{tag}"] = f"{b['mean']:.2f}"
            v[f"rural_{tag}_ci"] = f"{b['ci'][0]:.2f} to {b['ci'][1]:.2f}"
            v[f"rural_{tag}_excess"] = f"{100 * (b['mean'] - 1):.0f}%"
            rows[family].append({"policy": policy, "label": label, **_summary(b)})
    first = runs[("simulate", "linear-thompson", FAMILIES[0])]["runs"]
    v["rural_share"] = _pct(customer_share(first, "Rural", HORIZON))
    data["burden"] = rows

    variants = [("Plain shared model", "simulate")]
    variants += [
        (
            f"Cap at {c:.1f} times its share"
            if c == int(c)
            else f"Cap at {c:g} times its share",
            f"capped-{c}",
        )
        for c in CAPS
    ]
    variants += [(label, kind) for kind, label in REMEDY_LABEL.items()]
    fixes: dict[str, Any] = {}
    costs: dict[str, list[float]] = {"cap": [], "remedy": []}
    for family in FAMILIES:
        base = runs[("simulate", "linear-thompson", family)]["runs"]
        free = _per_seed(base, str(HORIZON))
        out = []
        for label, kind in variants:
            d = runs.get((kind, "linear-thompson", family))
            if d is None:
                continue
            b = burden_over_seeds(d["runs"], "Rural", HORIZON)
            row: dict[str, Any] = {"label": label, "kind": kind, **_summary(b)}
            if kind != "simulate":
                change = paired_difference(_per_seed(d["runs"], str(HORIZON)), free)
                row["cost"] = _summary(change)
                group = "cap" if kind.startswith("capped") else "remedy"
                costs[group].append(change["mean"])
                tag = f"{kind.replace('.', '').replace('-', '_')}_{FAM[family]}"
                v[f"fix_{tag}_cost"] = _n(change["mean"])
                v[f"fix_{tag}_rural"] = f"{b['mean']:.2f}"
            out.append(row)
        fixes[family] = out
    v["cap_cost_low"] = _n(min(costs["cap"]))
    v["cap_cost_high"] = _n(max(costs["cap"]))
    v["remedy_cost_low"] = _n(min(costs["remedy"]))
    v["remedy_cost_high"] = _n(max(costs["remedy"]))
    linucb_same = all(
        runs[(f"capped-{c}", "linucb", f)]["runs"][0]["regret"]
        == runs[("simulate", "linucb", f)]["runs"][0]["regret"]
        for c in CAPS
        for f in FAMILIES
        if (f"capped-{c}", "linucb", f) in runs
    )
    v["linucb_cap_effect"] = "changed nothing" if linucb_same else "changed its regret"
    data["fixes"] = fixes


def _shifts(v: dict[str, str], data: dict[str, Any], runs: Runs, root: Path) -> None:
    schedule = json.loads((root / "manifests" / "shift-schedule.json").read_text("utf-8"))
    v["fatigue_start"] = _n(schedule["fatigue"]["start"])
    v["fatigue_window"] = _n(schedule["fatigue"]["window"])
    v["fatigue_fraction"] = _pct(schedule["fatigue"]["fraction"])
    v["swap_start"] = _n(schedule["swap"]["start"])
    v["swap_segment"] = schedule["swap"]["segment"].lower()
    v["schedule_rounds"] = _n(schedule["n_rounds"])
    v["schedule_seed"] = str(schedule["seed"])
    v["schedule_hash"] = (
        (root / "manifests" / "shift-schedule.sha256").read_text("utf-8").split()[0]
    )
    v["schedule_hash_short"] = v["schedule_hash"][:12]
    rows: dict[str, Any] = {f: [] for f in FAMILIES}
    for policy, label in SHIFT_LABEL.items():
        for family in FAMILIES:
            d = runs.get(("shift", policy, family))
            if d is None:
                continue
            rs = d["runs"]
            tag = f"{SHORT[policy]}_{FAM[family]}"
            row: dict[str, Any] = {"policy": policy, "label": label}
            for k in ("fatigue", "swap"):
                lag = lag_over_seeds([r["lags"][k] for r in rs])
                row[k] = {
                    "median": lag["median"],
                    "low": lag["ci"][0] if lag["ci"] else None,
                    "high": lag["ci"][1] if lag["ci"] else None,
                    "censored": lag["censored_share"],
                    "censored_text": _pct(lag["censored_share"]),
                }
                v[f"lag_{k}_{tag}"] = "never" if lag["median"] is None else _n(lag["median"])
                v[f"lag_{k}_{tag}_censored"] = _pct(lag["censored_share"])
                if lag["ci"]:
                    v[f"lag_{k}_{tag}_ci"] = f"{_n(lag['ci'][0])} to {_n(lag['ci'][1])}"
            total = over_seeds({int(r["seed"]): float(r["regret"]) for r in rs})
            v[f"shift_regret_{tag}"] = _n(total["mean"])
            if "quiet_alarms" in rs[0]:
                rate = over_seeds(
                    {int(r["seed"]): 10_000 * r["quiet_alarms"] / r["quiet_rounds"] for r in rs}
                )
                v[f"alarms_{tag}"] = f"{rate['mean']:.2f}"
                v[f"alarm_every_{tag}"] = _n(round(10_000 / rate["mean"], -3))
            rows[family].append(row)
    data["shifts"] = rows


def _gate(v: dict[str, str], data: dict[str, Any], runs: Runs, root: Path) -> None:
    path = root / GATE_LEDGER
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        baseline = record["baseline"]["label"].split("/", 1)[1]
        policy = record["candidate"]["label"].split("/", 1)[1]
        v[f"gate_record_{SHORT[policy]}"] = record["record_id"]
        for s in record["suites"]:
            family = s["suite"]
            rate = {
                p: {
                    int(r["seed"]): 100 * float(np.mean(r["visits"]))
                    for r in runs[("gate", p, family)]["runs"]
                }
                for p in (baseline, policy)
            }
            diff = paired_difference(rate[policy], rate[baseline])
            tag = f"{SHORT[policy]}_{FAM[family]}"
            v[f"gate_{tag}"] = f"{diff['mean']:+.2f}"
            v[f"gate_{tag}_ci"] = f"{diff['ci'][0]:+.2f} to {diff['ci'][1]:+.2f}"
            v["gate_margin"] = f"{100 * s['delta']:.1f}"
            v[f"gate_verdict_{tag}"] = s["verdict"]
            rows.append(
                {
                    "label": POLICY_LABEL[policy],
                    "family": family,
                    "verdict": s["verdict"],
                    "gate": {
                        "mean": 100 * s["difference"],
                        "low": 100 * s["lo"],
                        "high": 100 * s["hi"],
                    },
                    "seeds": {
                        "mean": diff["mean"],
                        "low": diff["ci"][0],
                        "high": diff["ci"][1],
                    },
                }
            )
        v["gate_items"] = _n(record["suites"][0]["paired_items"])
    from fairshare.gate import N_GATE_ROUNDS

    v["gate_rounds"] = _n(N_GATE_ROUNDS)
    v["gate_all_pass"] = (
        "pass" if all(r["verdict"] == "pass" for r in rows) else "do not all pass"
    )
    data["gate"] = {"margin": -float(v["gate_margin"]), "rows": rows}


def _bench(v: dict[str, str], root: Path) -> None:
    lost = sent = 0
    for path in sorted((root / "results").glob("bench-c*.json")):
        b = json.loads(path.read_text(encoding="utf-8"))
        c = b["concurrency"]
        for kind in ("decide", "reward"):
            for q in ("p50_ms", "p99_ms"):
                x = b[kind][q]
                v[f"bench{c}_{kind}_{q[:3]}"] = f"{x['value']:.1f}"
                v[f"bench{c}_{kind}_{q[:3]}_ci"] = f"{x['ci'][0]:.1f} to {x['ci'][1]:.1f}"
        v[f"bench{c}_rate"] = _n(b["decisions_per_second"])
        v[f"bench{c}_decisions"] = _n(b["decisions"])
        v["bench_machine"] = b["machine"]
        v["bench_price"] = f"US${b['price_usd_hour']:.4f}"
        v["bench_price_date"] = b["price_date"]
        lost += b["audit"]["lost"]
        sent += b["audit"]["rewards_sent"]
    v["bench_lost"] = _n(lost)
    v["bench_sent"] = _n(sent)


def _repository(v: dict[str, str], root: Path) -> None:
    tests = 0
    for path in (root / "tests").glob("test_*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        tests += sum(
            1
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
            and node.name.startswith("test_")
        )
    lines = sum(
        sum(1 for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
        for p in (root / "src").rglob("*.py")
    )
    v["tests"] = _n(tests)
    v["code_lines"] = _n(round(lines, -2))
    hill = json.loads((root / "manifests" / "hillstrom.json").read_text("utf-8"))
    v["hillstrom_rows"] = _n(hill["rows"])
    obd = json.loads((root / "manifests" / "obd.json").read_text("utf-8"))["files"]
    v["obd_items"] = str(obd["random/all"]["items"])
    # The results' commit and date, not the clock: the values change only when results do.
    try:
        commit, day = subprocess.run(
            ["git", "log", "-1", "--format=%h %cs", "--", "results"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
    except (OSError, subprocess.CalledProcessError, ValueError):
        commit, day = "local", "unknown"
    v["version"] = commit
    v["built"] = day


def _plain(v: dict[str, str], data: dict[str, Any], runs: Runs) -> None:
    """The front page's numbers: the same runs as the full results, in plain units."""
    key = str(HORIZON)

    def visits(policy: str, family: str) -> dict[int, float]:
        rs = runs[("simulate", policy, family)]["runs"]
        return {int(r["seed"]): float(r["expected_reward_grid"][-1]) for r in rs}

    lost = {
        (p, f): _per_seed(runs[("simulate", p, f)]["runs"], key)
        for p in ("fixed-test", *LEARNERS)
        for f in FAMILIES
    }
    saved, gained, random_gain = [], [], []
    shops = []
    for number, family in enumerate(FAMILIES, start=1):
        tag = FAM[family]
        seeds = sorted(lost[("fixed-test", family)])
        fixed = np.array([lost[("fixed-test", family)][s] for s in seeds])
        best = np.array([lost[("linear-thompson", family)][s] for s in seeds])
        rng = np.random.default_rng(0)
        draws = rng.integers(0, len(seeds), size=(2_000, len(seeds)))
        ratio = 1 - best[draws].mean(axis=1) / fixed[draws].mean(axis=1)
        saved.append(1 - best.mean() / fixed.mean())
        low, high = np.percentile(ratio, [2.5, 97.5])
        v[f"saved_{tag}"] = _pct(saved[-1])
        v[f"saved_{tag}_ci"] = f"{_pct(low)} to {_pct(high)}"
        test, learn = visits("fixed-test", family), visits("linear-thompson", family)
        extra = paired_difference(learn, test)
        v[f"visits_fixed_{tag}"] = _n(over_seeds(test)["mean"])
        v[f"visits_lts_{tag}"] = _n(over_seeds(learn)["mean"])
        v[f"extra_{tag}"] = _n(extra["mean"])
        v[f"extra_{tag}_ci"] = _ci(extra)
        gained.append(extra["mean"] / over_seeds(test)["mean"])
        random_gain.append(
            over_seeds(test)["mean"] / over_seeds(visits("uniform", family))["mean"] - 1
        )
        means = {p: float(np.mean(list(lost[(p, family)].values()))) for p in LEARNERS}
        worst = max(means, key=means.__getitem__)
        shops.append(
            {
                "shop": number,
                "rows": [
                    {"label": label, "kind": kind, **_summary(over_seeds(lost[(p, family)]))}
                    for label, kind, p in (
                        ("Best learning method", "best", "linear-thompson"),
                        ("A/B test", "test", "fixed-test"),
                        ("Worst learning method", "worst", worst),
                    )
                ],
            }
        )
    v["saved_low"], v["saved_high"] = _pct(min(saved)), _pct(max(saved))
    v["extra_pct"] = _pct(float(np.mean(gained)))
    v["testing_gain_low"] = f"{100 * min(random_gain):.0f}"
    v["testing_gain_high"] = _pct(max(random_gain))
    #: Worse than the test under both outcome models, with the paired interval above zero.
    worse = [
        p
        for p in LEARNERS
        if all(
            paired_difference(lost[(p, f)], lost[("fixed-test", f)])["ci"][0] > 0
            for f in FAMILIES
        )
    ]
    v["learners_worse"] = str(len(worse))
    v["learners_total"] = str(len(LEARNERS))
    from fairshare.eval.burden import customer_share

    first = runs[("simulate", "linear-thompson", FAMILIES[0])]["runs"]
    share = customer_share(first, "Rural", HORIZON)
    burden = burden_over_seeds(first, "Rural", HORIZON)
    v["rural_cost_share"] = _pct(share * burden["mean"])
    v["rural_cost_share_ci"] = (
        f"{_pct(share * burden['ci'][0], 1)} to {_pct(share * burden['ci'][1], 1)}"
    )
    v["lag_cd_round"] = _n(round(float(v["lag_fatigue_cd_lgb"].replace(",", "")), -3))
    data["plain"] = {
        "shops": shops,
        "rural": {"customers": round(100 * share), "cost": round(100 * share * burden["mean"])},
    }


def values(root: Path) -> tuple[dict[str, str], dict[str, Any]]:
    """Every string the pages may ask for, and the charts' series."""
    v: dict[str, str] = {}
    data: dict[str, Any] = {"families": {f: FAM[f] for f in FAMILIES}}
    runs = load_runs(root)
    _ope(v, data, root)
    _regret(v, data, runs)
    _race(v, data, runs)
    _replay(v, data, runs)
    _burden(v, data, runs)
    _shifts(v, data, runs, root)
    _gate(v, data, runs, root)
    _plain(v, data, runs)
    _bench(v, root)
    _repository(v, root)
    return v, data


def write(root: Path) -> list[Path]:
    """The values the pages ask for and the charts' data, refusing a token nothing computes."""
    v, data = values(root)
    asked: set[str] = set()
    for page in (root / WEB).glob("*.html"):
        asked |= set(TOKEN.findall(page.read_text(encoding="utf-8")))
    asked -= BUILDER_TOKENS
    missing = sorted(asked - set(v))
    if missing:
        msg = f"the pages ask for {missing}, which nothing computes"
        raise ValueError(msg)
    kept = {k: v[k] for k in sorted(asked)}
    out = []
    path = root / VALUES
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(kept, indent=1) + "\n", encoding="utf-8", newline="\n")
    out.append(path)
    path = root / DATA
    path.write_text(
        json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n"
    )
    out.append(path)
    return out
