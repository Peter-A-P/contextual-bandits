"""The cost-of-choice chart, written as a self-contained SVG from the committed results.

One panel per campaign on a shared axis: each estimator's estimated lift of the Thompson
policy over uniform random with its interval, the true lift as a line in a shaded band
(its interval), and zero, the line the choice turns on. A dot left of zero would deploy
uniform random. The table beside it in the README carries the same numbers.
"""

from __future__ import annotations

import math
from html import escape
from typing import Any

from fairshare.report.tables import CAMPAIGN_LABEL, ESTIMATOR_LABEL

WIDTH = 720
LEFT = 96
RIGHT = 24
ROW = 22
PANEL_TOP = 30
PANEL_GAP = 26
AXIS = 36

STYLE = """
  .surface { fill: #fcfcfb; }
  .ink { fill: #0b0b0b; }
  .ink2 { fill: #52514e; }
  .grid { stroke: #e4e3df; stroke-width: 1; }
  .zero { stroke: #52514e; stroke-width: 1.5; stroke-dasharray: 4 3; }
  .band { fill: #8a8984; fill-opacity: 0.18; }
  .truth { stroke: #52514e; stroke-width: 2; }
  .ci { stroke: #2a78d6; stroke-width: 2; stroke-linecap: round; }
  .dot { fill: #2a78d6; stroke: #fcfcfb; stroke-width: 2; }
  text { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; font-size: 12px; }
  .title { font-size: 13px; font-weight: 600; }
  @media (prefers-color-scheme: dark) {
    .surface { fill: #1a1a19; }
    .ink { fill: #f0efec; }
    .ink2 { fill: #c3c2b7; }
    .grid { stroke: #33332f; }
    .zero { stroke: #c3c2b7; }
    .band { fill: #c3c2b7; fill-opacity: 0.16; }
    .truth { stroke: #c3c2b7; }
    .ci { stroke: #3987e5; }
    .dot { fill: #3987e5; stroke: #1a1a19; }
  }
"""


def _ticks(low: float, high: float) -> list[float]:
    """Ticks that cover ``[low, high]``, the last at or beyond ``high``."""
    step = 0.1 if high - low > 0.5 else 0.05
    first = math.floor(low / step + 1e-9)
    last = math.ceil(high / step - 1e-9)
    return [round(i * step, 4) for i in range(first, last + 1)]


def lift_chart(results: list[dict[str, Any]]) -> str:
    """The SVG text of the cost-of-choice chart."""
    values = [0.0]
    for r in results:
        any_choice = r["estimators"]["ips"]["choice"]
        values += list(any_choice["true_lift_ci"])
        for key in ESTIMATOR_LABEL:
            values += list(r["estimators"][key]["choice"]["estimated_lift_ci"])
    ticks = _ticks(min(values), max(values))
    lo, hi = ticks[0], ticks[-1]

    def x(v: float) -> float:
        return LEFT + (v - lo) / (hi - lo) * (WIDTH - LEFT - RIGHT)

    panel_h = PANEL_TOP + ROW * len(ESTIMATOR_LABEL)
    height = len(results) * (panel_h + PANEL_GAP) + AXIS
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
        f'viewBox="0 0 {WIDTH} {height}" role="img" aria-labelledby="t d">',
        '<title id="t">Estimated lift of Thompson sampling over uniform random</title>',
        '<desc id="d">For each campaign, each estimator\'s estimated lift with its 95% '
        "interval, the true lift as a line in its interval band, and zero, where the choice "
        "between the two policies turns.</desc>",
        f"<style>{STYLE}</style>",
        f'<rect class="surface" width="{WIDTH}" height="{height}"/>',
    ]
    for p, r in enumerate(results):
        top = p * (panel_h + PANEL_GAP)
        body_top = top + PANEL_TOP - 8
        body_bottom = top + panel_h
        truth = r["estimators"]["ips"]["choice"]
        t_lo, t_hi = truth["true_lift_ci"]
        parts.append(
            f'<text class="ink title" x="{LEFT}" y="{top + 16}">'
            f"{escape(CAMPAIGN_LABEL[r['campaign']])} campaign: true lift "
            f"{100 * truth['true_lift']:+.0f}%</text>"
        )
        for t in ticks:
            parts.append(
                f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" '
                f'y1="{body_top}" y2="{body_bottom}"/>'
            )
        parts.append(
            f'<rect class="band" x="{x(t_lo):.1f}" y="{body_top}" '
            f'width="{x(t_hi) - x(t_lo):.1f}" height="{body_bottom - body_top}"/>'
        )
        parts.append(
            f'<line class="truth" x1="{x(truth["true_lift"]):.1f}" '
            f'x2="{x(truth["true_lift"]):.1f}" y1="{body_top}" y2="{body_bottom}"/>'
        )
        parts.append(
            f'<line class="zero" x1="{x(0):.1f}" x2="{x(0):.1f}" '
            f'y1="{body_top}" y2="{body_bottom}"/>'
        )
        for i, (key, label) in enumerate(ESTIMATOR_LABEL.items()):
            c = r["estimators"][key]["choice"]
            y = top + PANEL_TOP + ROW * i + ROW / 2 - 4
            e_lo, e_hi = c["estimated_lift_ci"]
            parts += [
                f'<text class="ink2" x="{LEFT - 10}" y="{y + 4:.1f}" '
                f'text-anchor="end">{escape(label)}</text>',
                f'<line class="ci" x1="{x(e_lo):.1f}" x2="{x(e_hi):.1f}" '
                f'y1="{y:.1f}" y2="{y:.1f}"/>',
                f'<circle class="dot" cx="{x(c["estimated_lift"]):.1f}" cy="{y:.1f}" r="5">'
                f"<title>{escape(label)}: {100 * c['estimated_lift']:+.1f}% "
                f"({100 * e_lo:+.1f}% to {100 * e_hi:+.1f}%)</title></circle>",
            ]
    axis_y = len(results) * (panel_h + PANEL_GAP) + 4
    for t in ticks:
        parts.append(
            f'<text class="ink2" x="{x(t):.1f}" y="{axis_y + 10}" '
            f'text-anchor="middle">{100 * t:+.0f}%</text>'
        )
    parts.append(
        f'<text class="ink2" x="{x(0) + 6:.1f}" y="{axis_y + 28}">'
        "right of the dashed line: deploy Thompson sampling</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"
