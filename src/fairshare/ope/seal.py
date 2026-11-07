"""The OPE seal: estimator settings fixed and committed before the truth can be read.

``manifests/ope-seal.json`` holds every setting an estimate depends on (the target policy's
Monte Carlo draw, the reward model and its hyperparameters, the switch threshold, the
shrinkage parameter, the bootstrap seed and size). ``manifests/ope-seal.sha256`` holds the
SHA-256 of its canonical form. :func:`verify` passes only when both exist, the hash matches,
and git reports both files committed and unmodified, so "the seal came before the truth" is
something the history can show rather than something anyone has to be trusted on.

The hash is of the canonical JSON (sorted keys, no whitespace), not of the file's bytes, so
a checkout that rewrites line endings does not break a valid seal.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from fairshare.data.registry import repo_root

SEAL_JSON = Path("manifests") / "ope-seal.json"
SEAL_HASH = Path("manifests") / "ope-seal.sha256"


class SealError(PermissionError):
    """The truth was asked for without a valid, committed seal."""


def canonical(settings: dict[str, Any]) -> bytes:
    """The bytes the seal's hash is taken over."""
    return json.dumps(settings, sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest(settings: dict[str, Any]) -> str:
    """SHA-256 of the canonical settings."""
    return hashlib.sha256(canonical(settings)).hexdigest()


def write(settings: dict[str, Any], *, root: Path | None = None) -> str:
    """Write the seal and its hash. Refuses to replace an existing seal.

    A changed setting after the seal needs a new seal and a note in the README (CLAUDE.md);
    that is a deliberate act, so this function will not do it by accident. Delete both files
    in a commit that says why, then write the new seal.

    Returns:
        The seal's hash.
    """
    base = root if root is not None else repo_root()
    json_path, hash_path = base / SEAL_JSON, base / SEAL_HASH
    if json_path.exists() or hash_path.exists():
        msg = f"a seal already exists at {json_path}; replacing one is a deliberate commit"
        raise FileExistsError(msg)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(settings, indent=2, sort_keys=True) + "\n"
    json_path.write_text(text, encoding="utf-8", newline="\n")
    value = digest(settings)
    hash_path.write_text(f"{value}  ope-seal.json\n", encoding="utf-8", newline="\n")
    return value


def verify(*, root: Path | None = None) -> dict[str, Any]:
    """Return the sealed settings, or refuse.

    Raises:
        SealError: If either file is missing, the hash does not match, or either file is
            not committed or has uncommitted changes.
    """
    base = root if root is not None else repo_root()
    json_path, hash_path = base / SEAL_JSON, base / SEAL_HASH
    if not json_path.exists() or not hash_path.exists():
        msg = f"no OPE seal at {json_path}: seal the estimator settings before the truth"
        raise SealError(msg)
    settings: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
    committed = hash_path.read_text(encoding="utf-8").split()[0]
    actual = digest(settings)
    if actual != committed:
        msg = f"the seal's settings hash to {actual}, the committed hash is {committed}"
        raise SealError(msg)
    for relative in (SEAL_JSON, SEAL_HASH):
        _require_committed(base, relative)
    return settings


def _require_committed(base: Path, relative: Path) -> None:
    name = relative.as_posix()
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", name], cwd=base, capture_output=True, check=False
    )
    if tracked.returncode != 0:
        msg = f"{name} is not committed; the seal must be in the history before the truth"
        raise SealError(msg)
    clean = subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", name],
        cwd=base,
        capture_output=True,
        check=False,
    )
    if clean.returncode != 0:
        msg = f"{name} has uncommitted changes; a changed seal is not the committed seal"
        raise SealError(msg)
