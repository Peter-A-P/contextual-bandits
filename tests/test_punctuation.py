"""CLAUDE.md: plain punctuation in everything written here, straight quotes only."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# En and em dashes, the horizontal bar, minus-like dashes, and curly quotes.
FORBIDDEN = "".join(map(chr, (0x2012, 0x2013, 0x2014, 0x2015, 0x2018, 0x2019, 0x201C, 0x201D)))
TEXT_SUFFIXES = {".md", ".py", ".toml", ".yml", ".yaml", ".json", ".svg", ".txt", ".cfg"}


def _tracked_text_files() -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [ROOT / line for line in out.splitlines() if Path(line).suffix in TEXT_SUFFIXES]


def test_no_typographic_dashes_or_curly_quotes():
    offences = []
    for path in _tracked_text_files():
        if path.name == "uv.lock" or not path.exists():
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if any(char in line for char in FORBIDDEN):
                offences.append(f"{path.relative_to(ROOT)}:{number}")
    assert not offences, "typographic punctuation in: " + ", ".join(offences)
