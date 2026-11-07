"""Download a raw file once, verify its SHA-256, cache it, never commit it."""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

from fairshare.data.registry import Source, checksum_file, checksums, data_dir, source

CHUNK_BYTES = 1 << 20
USER_AGENT = "fairshare/0.0 (+https://github.com/Peter-A-P/contextual-bandits)"


class ChecksumMismatchError(RuntimeError):
    """A downloaded or cached file does not match its committed digest."""


class UnrecordedChecksumError(RuntimeError):
    """A file has no committed digest and ``record`` was not asked for."""


def sha256_of(path: Path) -> str:
    """Hex SHA-256 of a file, read in chunks so a 400 MB zip stays out of memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(key: str, *, record: bool = False, quiet: bool = False) -> Path:
    """Return a local, verified path to the raw file for ``key``, downloading if needed.

    Args:
        key: A key from ``registry.SOURCES``.
        record: Allow a file with no committed digest yet. Its digest is recorded with
            :func:`record_digest` only after its content has been checked.
        quiet: Suppress progress output.

    Returns:
        Path to the file.

    Raises:
        ChecksumMismatchError: If the file does not match its committed digest.
        UnrecordedChecksumError: If there is no digest and ``record`` is False.
    """
    spec = source(key)
    expected = spec.expected_sha256
    if expected is None and not record:
        msg = (
            f"{spec.filename} has no committed digest; fetch it with --record, check its "
            "content, then commit the digest"
        )
        raise UnrecordedChecksumError(msg)
    target = data_dir() / spec.filename
    if target.exists():
        if expected is None:
            return target
        if sha256_of(target) == expected:
            _say(f"{spec.filename}: cached, checksum ok", quiet=quiet)
            return target
    _download(spec, target, quiet=quiet)
    actual = sha256_of(target)
    if expected is not None and actual != expected:
        target.unlink()
        msg = f"{spec.filename}: digest {actual} does not match committed {expected}"
        raise ChecksumMismatchError(msg)
    _say(f"{spec.filename}: sha256 {actual}", quiet=quiet)
    return target


def record_digest(key: str) -> str:
    """Append the cached file's digest to the checksum file, once; refuse to replace one."""
    spec = source(key)
    if spec.expected_sha256 is not None:
        msg = f"{spec.filename} already has a digest; a mismatch is an error, not a re-record"
        raise ValueError(msg)
    digest = sha256_of(data_dir() / spec.filename)
    with checksum_file().open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{digest}  {spec.filename}\n")
    checksums.cache_clear()
    return digest


def _download(spec: Source, target: Path, *, quiet: bool) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    request = urllib.request.Request(spec.url, headers={"User-Agent": USER_AGENT})
    _say(f"{spec.filename}: downloading {spec.url}", quiet=quiet)
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as out:
        while chunk := response.read(CHUNK_BYTES):
            out.write(chunk)
    partial.replace(target)


def _say(message: str, *, quiet: bool) -> None:
    if not quiet:
        print(message, file=sys.stderr)
