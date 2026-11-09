"""Write the README's result tables from the committed result files.

Each table sits between two HTML comment markers in the README; the text between them is
replaced, everything else is left alone. A table whose results do not exist yet is left as
it is, so a partial run never blanks a table that was filled.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from fairshare.data.obd import PUBLISHED_FILE_RECORDS, TABLE_1_RECORDS
from fairshare.data.registry import repo_root

#: The cost-of-choice chart, relative to the repository root.
CHART_PATH = "docs/figures/cost-of-choice.svg"
CAMPAIGN_LABEL = {"all": "All", "men": "Men's", "women": "Women's"}
ESTIMATOR_LABEL = {
    "ips": "IPS",
    "snips": "SNIPS",
    "dm": "DM",
    "dr": "DR",
    "sndr": "SNDR",
    "switch-dr": "Switch-DR",
    "dr-os": "DR-OS",
}


def _pct(value: float, digits: int = 3) -> str:
    return f"{100 * value:.{digits}f}%"


def _signed_pct(value: float, digits: int = 1) -> str:
    return f"{100 * value:+.{digits}f}%"


def ope_results(root: Path) -> list[dict[str, Any]]:
    """The OBD results present, in campaign order."""
    out = []
    for campaign in CAMPAIGN_LABEL:
        path = root / "results" / f"ope-{campaign}.json"
        if path.exists():
            out.append(json.loads(path.read_text(encoding="utf-8")))
    return out


def ope_table(results: list[dict[str, Any]]) -> str:
    """The estimator-error table: one row per campaign and estimator."""
    seals = {r["seal_sha256"] for r in results}
    if len(seals) != 1:
        msg = f"results come from {len(seals)} different seals; rerun under one"
        raise ValueError(msg)
    lines = [
        f"OPE seal `{seals.pop()}` "
        "([manifests/ope-seal.json](manifests/ope-seal.json)), committed before any "
        "Thompson sampling click was read.",
        "",
        "| Campaign | Estimator | Estimated click rate (95% CI) "
        "| On-policy click rate (95% CI) | Relative error (95% CI) |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        truth = r["truth"]
        truth_text = (
            f"{_pct(truth['click_rate'])} ({_pct(truth['ci'][0])} to {_pct(truth['ci'][1])})"
        )
        for key, label in ESTIMATOR_LABEL.items():
            e = r["estimators"][key]
            low, high = e["relative_error_ci"]
            lines.append(
                f"| {CAMPAIGN_LABEL[r['campaign']]} | {label} "
                f"| {_pct(e['estimate'])} ({_pct(e['estimate_ci'][0])} to "
                f"{_pct(e['estimate_ci'][1])}) "
                f"| {truth_text} "
                f"| {_signed_pct(e['relative_error'])} "
                f"({_signed_pct(low)} to {_signed_pct(high)}) |"
            )
    lines += ["", *_ope_notes(results)]
    return "\n".join(lines)


def _ope_notes(results: list[dict[str, Any]]) -> list[str]:
    notes = []
    for r in results:
        pairs = r["paired"]
        apart = sum(1 for p in pairs.values() if p["distinguishable"])
        rm = r["reward_model"]
        w = r["weights"]
        notes.append(
            f"- {CAMPAIGN_LABEL[r['campaign']]}: {r['uniform_rows']:,} uniform-random rows "
            f"({r['uniform_clicks']:,} clicks) against {r['truth_rows']:,} Thompson sampling "
            f"rows; largest weight {w['max']:.1f}, effective sample "
            f"{100 * w['effective_sample_share']:.0f}% of rows; reward model held-out AUC "
            f"{rm['held_out_auc']:.3f}. Of the {len(pairs)} pairs of estimators, {apart} can "
            "be told apart by the paired interval of their absolute errors."
        )
    key = ("bts", "all")
    if key in PUBLISHED_FILE_RECORDS:
        notes.append(
            f"- The All campaign's Thompson sampling log has {PUBLISHED_FILE_RECORDS[key]:,} "
            f"rows where the paper's Table 1 says {TABLE_1_RECORDS[key]:,}; the paper's "
            "own click rate for it is 0.50% (0.496% to 0.504%). See docs/data.md."
        )
    return notes


def replace_between(text: str, name: str, body: str) -> str:
    """Replace what sits between ``<!-- name:start -->`` and ``<!-- name:end -->``."""
    pattern = re.compile(
        rf"(<!-- {re.escape(name)}:start -->\n).*?(<!-- {re.escape(name)}:end -->)", re.S
    )
    if not pattern.search(text):
        msg = f"the README has no {name} markers"
        raise ValueError(msg)
    return pattern.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)


def write_readme(root: Path | None = None) -> list[str]:
    """Fill every table whose results exist; return the names of the tables written."""
    base = root if root is not None else repo_root()
    readme = base / "README.md"
    text = readme.read_text(encoding="utf-8")
    written = []
    results = ope_results(base)
    if results:
        text = replace_between(text, "ope-table", ope_table(results))
        written.append("ope-table")
        if all("logged" in r for r in results):
            from fairshare.report.charts import lift_chart

            text = replace_between(text, "choice-table", choice_table(results))
            text = replace_between(text, "separation-table", separation_table(results))
            chart = base / CHART_PATH
            chart.parent.mkdir(parents=True, exist_ok=True)
            chart.write_text(lift_chart(results), encoding="utf-8", newline="\n")
            written += ["choice-table", "separation-table", CHART_PATH]
    from fairshare.report.sim_tables import (
        REMEDY_LABEL,
        bench_table,
        burden_table,
        cap_table,
        crossover_table,
        gate_table,
        load_runs,
        obd_replay_table,
        regret_table,
        remedy_table,
        replay_table,
        shift_table,
    )

    runs = load_runs(base)
    if any(k[0] == "simulate" for k in runs):
        text = replace_between(text, "regret-table", regret_table(runs))
        written.append("regret-table")
        text = replace_between(text, "burden-table", burden_table(runs))
        written.append("burden-table")
        if any(k[0] in REMEDY_LABEL for k in runs):
            text = replace_between(text, "remedy-table", remedy_table(runs))
            written.append("remedy-table")
        if any(k[0].startswith("capped-") for k in runs):
            text = replace_between(text, "cap-table", cap_table(runs))
            written.append("cap-table")
        if any("expected_reward_grid" in d["runs"][0] for d in runs.values()):
            text = replace_between(text, "crossover-table", crossover_table(runs))
            written.append("crossover-table")
    if any(k[0] == "shift" for k in runs):
        text = replace_between(text, "shift-table", shift_table(runs))
        written.append("shift-table")
    if any(k[0] == "replay" for k in runs):
        text = replace_between(text, "replay-table", replay_table(runs))
        written.append("replay-table")
    if any(k[0] == "replay-obd" for k in runs):
        text = replace_between(text, "obd-replay-table", obd_replay_table(runs))
        written.append("obd-replay-table")
    gate = gate_table(base, runs)
    if gate:
        text = replace_between(text, "gate-table", gate)
        written.append("gate-table")
    bench = bench_table(base)
    if bench:
        text = replace_between(text, "bench-table", bench)
        written.append("bench-table")
    readme.write_text(text, encoding="utf-8", newline="\n")
    return written


def _rows(value: float | None) -> str:
    if value is None or math.isinf(value):
        return "unbounded"
    if value >= 1e12:
        return f"{value / 1e12:.1f}T"
    if value >= 1e9:
        return f"{value / 1e9:.1f}B"
    if value >= 1e6:
        return f"{value / 1e6:.1f}M"
    return f"{value / 1e3:.0f}k"


def choice_table(results: list[dict[str, Any]]) -> str:
    """Would the estimate have deployed the better policy, and what would a miss cost."""
    lines = [
        "| Campaign | Uniform random click rate (95% CI) "
        "| True lift of Thompson sampling (95% CI) "
        "| Lowest estimated lift of the seven (95% CI) "
        "| Highest estimated lift (95% CI) | Estimators choosing the better policy "
        "| Largest share of replicates choosing wrongly "
        "| Clicks given up per 1,000 impressions, worst estimator (95% CI) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        choices = {k: r["estimators"][k]["choice"] for k in ESTIMATOR_LABEL}
        first = next(iter(choices.values()))
        low_key = min(choices, key=lambda k: choices[k]["estimated_lift"])
        high_key = max(choices, key=lambda k: choices[k]["estimated_lift"])
        worst = max(choices, key=lambda k: (choices[k]["given_up"], choices[k]["wrong_share"]))
        logged = r["logged"]

        def lift(c: dict[str, Any], key: str = "estimated") -> str:
            low, high = c[f"{key}_lift_ci"]
            return (
                f"{_signed_pct(c[f'{key}_lift'])} ({_signed_pct(low)} to {_signed_pct(high)})"
            )

        g_low, g_high = choices[worst]["given_up_ci"]
        lines.append(
            f"| {CAMPAIGN_LABEL[r['campaign']]} "
            f"| {_pct(logged['click_rate'])} ({_pct(logged['ci'][0])} to "
            f"{_pct(logged['ci'][1])}) "
            f"| {lift(first, 'true')} "
            f"| {ESTIMATOR_LABEL[low_key]} {lift(choices[low_key])} "
            f"| {ESTIMATOR_LABEL[high_key]} {lift(choices[high_key])} "
            f"| {sum(c['correct'] for c in choices.values())} of {len(choices)} "
            f"| {100 * max(c['wrong_share'] for c in choices.values()):.1f}% "
            f"| {1000 * choices[worst]['given_up']:.2f} "
            f"({1000 * g_low:.2f} to {1000 * g_high:.2f}) |"
        )
    return "\n".join(lines)


#: The pairs the separation table names; the result files hold all 21.
NAMED_PAIRS = ("ips vs dr", "ips vs snips", "dm vs dr", "dr vs dr-os")


def separation_table(results: list[dict[str, Any]]) -> str:
    """How many uniform-random rows before pairs of estimators could be told apart."""
    header = " | ".join(
        f"{' vs '.join(ESTIMATOR_LABEL[n] for n in p.split(' vs '))} (range)"
        for p in NAMED_PAIRS
    )
    lines = [
        f"| Campaign | Uniform rows | Pairs apart now | Pairs apart within 10 times the rows "
        f"| {header} |",
        "|---|---|---|---|" + "---|" * len(NAMED_PAIRS),
    ]
    for r in results:
        pairs = r["paired"]
        n = r["uniform_rows"]
        within = sum(
            1
            for p in pairs.values()
            if p["separating_rows"]["rows"] is not None
            and p["separating_rows"]["rows"] <= 10 * n
        )
        cells = []
        for name in NAMED_PAIRS:
            s = pairs[name]["separating_rows"]
            low, high = s["range"]
            cells.append(f"{_rows(s['rows'])} ({_rows(low)} to {_rows(high)})")
        lines.append(
            f"| {CAMPAIGN_LABEL[r['campaign']]} | {_rows(n)} "
            f"| {sum(p['distinguishable'] for p in pairs.values())} of {len(pairs)} "
            f"| {within} of {len(pairs)} | " + " | ".join(cells) + " |"
        )
    return "\n".join(lines)
