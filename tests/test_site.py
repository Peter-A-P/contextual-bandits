"""The site asks only for numbers the report computes, and carries its menu and diagrams."""

import json
import re
from pathlib import Path

import pytest

from fairshare.report import site

ROOT = Path(__file__).resolve().parents[1]
#: Values about the repository, not the results; they move with every commit.
REPOSITORY = ("version", "built", "tests", "code_lines")


def test_every_token_the_pages_ask_for_is_computed_from_results():
    values, data = site.values(ROOT)
    asked = set()
    for page in (ROOT / "web").glob("*.html"):
        asked |= set(site.TOKEN.findall(page.read_text(encoding="utf-8")))
    assert asked - site.BUILDER_TOKENS <= set(values)
    assert {
        "ope",
        "regret",
        "race",
        "replay",
        "obd",
        "burden",
        "fixes",
        "shifts",
        "gate",
        "plain",
    } <= set(data)


def test_a_page_asking_for_a_number_nothing_computes_is_refused(tmp_path, monkeypatch):
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<p>{{no_such_number}}</p>")
    monkeypatch.setattr(site, "values", lambda root: ({"tests": "1"}, {}))
    with pytest.raises(ValueError, match="no_such_number"):
        site.write(tmp_path)


def test_the_committed_values_match_the_results():
    committed = json.loads((ROOT / site.VALUES).read_text(encoding="utf-8"))
    values, _ = site.values(ROOT)
    stale = {
        k for k, v in committed.items() if k not in ("version", "built") and values[k] != v
    }
    assert not stale, f"rerun fairshare report: {sorted(stale)}"


def test_the_pages_carry_the_menu_the_architecture_link_and_every_diagram():
    index = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    arch = (ROOT / "web" / "architecture.html").read_text(encoding="utf-8")
    full = (ROOT / "web" / "details.html").read_text(encoding="utf-8")
    for page in (index, full, arch):
        assert 'class="tabs"' in page
        assert 'href="architecture.html"' in page
    assert "{{architecture_sections}}" in arch
    doc = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
    drawn = set(re.findall(r"\(architecture/([^)]+\.svg)\)", doc))
    assert drawn == {p.name for p in (ROOT / "docs" / "architecture").glob("*.svg")}
    pages = {"index.html": index, "details.html": full, "architecture.html": arch}
    for name, page in pages.items():
        for target, anchor in re.findall(r'href="([\w-]+\.html)?#([\w-]+)"', page):
            assert f'id="{anchor}"' in pages[target or name], f"{name}: {target}#{anchor}"


def test_every_chart_a_script_draws_is_on_its_page():
    """A script that looks for a missing element stops, and leaves the later charts blank."""
    for name, script in (("index.html", "story.js"), ("details.html", "app.js")):
        page = (ROOT / "web" / name).read_text(encoding="utf-8")
        code = (ROOT / "web" / script).read_text(encoding="utf-8")
        assert f'src="{script}' in page
        wanted = set(re.findall(r'"([\w-]+-(?:chart|readout|legend))"', code))
        assert wanted
        assert not {i for i in wanted if f'id="{i}"' not in page}, name


def test_the_plain_numbers_agree_with_the_full_results():
    v, data = site.values(ROOT)
    for tag in ("lgb", "log"):
        fixed, best = (float(v[f"regret_{p}_{tag}"].replace(",", "")) for p in ("fixed", "lts"))
        assert v[f"saved_{tag}"] == f"{100 * (1 - best / fixed):.0f}%"
        assert float(v[f"extra_{tag}"]) == pytest.approx(fixed - best, abs=2)
    share = float(v["rural_share"].rstrip("%")) * float(v["rural_lts_lgb"])
    assert float(v["rural_cost_share"].rstrip("%")) == pytest.approx(share, abs=1)
    kinds = {r["kind"] for s in data["plain"]["shops"] for r in s["rows"]}
    assert kinds == {"best", "test", "worst"}
