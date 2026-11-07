"""Manifests: what was loaded, from which digest, with which counts. Committed in manifests/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fairshare.data.registry import repo_root


def manifests_dir() -> Path:
    """The committed manifests directory."""
    return repo_root() / "manifests"


def write_manifest(name: str, payload: dict[str, Any]) -> Path:
    """Write ``manifests/<name>.json`` with sorted keys, so a rerun diffs to nothing."""
    path = manifests_dir() / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path
