"""Write the README's result tables from the committed result files.

Each table sits between two HTML comment markers in the README; the text between them is
replaced, everything else is left alone. A table whose results do not exist yet is left as
it is, so a partial run never blanks a table that was filled.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fairshare.data.obd import PUBLISHED_FILE_RECORDS, TABLE_1_RECORDS
from fairshare.data.registry import repo_root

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
        rf"(<!-- {re.escape(name)}:start -->\n).*?(\n<!-- {re.escape(name)}:end -->)", re.S
    )
    if not pattern.search(text):
        msg = f"the README has no {name} markers"
        raise ValueError(msg)
    return pattern.sub(lambda m: m.group(1) + body + m.group(2), text)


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
    readme.write_text(text, encoding="utf-8", newline="\n")
    return written
