"""Where each raw file comes from, and the digest it has to match."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import cache
from importlib import resources
from pathlib import Path

from itx.data.registry import source as itx_source

CHECKSUM_RESOURCE = "checksums.sha256"
#: The Open Bandit Pipeline repository at a fixed commit (master's head since 2022-11-05,
#: checked 2026-11-07), so neither its sample nor its priors can change under a digest.
OBP_COMMIT = "8cbd5fa4558b7ad2ba4781546d6604e4cc3e07c4"
OBP_RAW = f"https://raw.githubusercontent.com/st-tech/zr-obp/{OBP_COMMIT}"
OBP_LICENCE = "Apache 2.0, Copyright 2020 Yuta Saito, Yusuke Narita, and ZOZO Technologies"
OBD_LICENCE = "CC BY 4.0, read as non-commercial research use (paper, Appendix D)"
POLICIES = ("random", "bts")
CAMPAIGNS = ("all", "men", "women")


@dataclass(frozen=True, slots=True)
class Source:
    """One downloadable raw file.

    Attributes:
        key: Identifier used by ``fairshare data fetch``.
        filename: Name it is cached under, and its name in the checksum file.
        url: Where it is fetched from.
        licence: The terms it is published under, quoted in full in docs/data.md.
        digest: A digest fixed elsewhere (Hillstrom's, from itx), overriding the file.
    """

    key: str
    filename: str
    url: str
    licence: str
    digest: str | None = None

    @property
    def expected_sha256(self) -> str | None:
        """The committed digest, or None if it has not been recorded yet."""
        if self.digest is not None:
            return self.digest
        return checksums().get(self.filename)


def _sources() -> dict[str, Source]:
    hill = itx_source("hillstrom")
    sources = {
        "obd": Source(
            key="obd",
            filename="open_bandit_dataset.zip",
            url="https://research.zozo.com/data_release/open_bandit_dataset.zip",
            licence=OBD_LICENCE,
        ),
        "hillstrom": Source(
            key="hillstrom",
            filename=hill.filename,
            url=hill.url,
            licence=hill.licence,
            digest=hill.expected_sha256,
        ),
        # The Beta priors ZOZOTOWN's Bernoulli Thompson sampling started the data
        # collection with, as obp ships them to replicate the production policy.
        "obp-prior-bts": Source(
            key="obp-prior-bts",
            filename="obp/prior_bts.yaml",
            url=f"{OBP_RAW}/obp/policy/conf/prior_bts.yaml",
            licence=OBP_LICENCE,
        ),
    }
    # The Open Bandit Pipeline repository's sample, 10,000 rows per campaign and policy by
    # its README: for tests only, and treated as the dataset is, never committed.
    for policy in POLICIES:
        for campaign in CAMPAIGNS:
            for name in (f"{campaign}.csv", "item_context.csv"):
                key = f"obd-sample-{policy}-{campaign}-{name.removesuffix('.csv')}"
                sources[key] = Source(
                    key=key,
                    filename=f"obd-sample/{policy}/{campaign}/{name}",
                    url=f"{OBP_RAW}/obd/{policy}/{campaign}/{name}",
                    licence=OBD_LICENCE,
                )
    return sources


@cache
def checksums() -> dict[str, str]:
    """Read the committed checksum file into ``{filename: digest}``."""
    text = resources.files("fairshare.data").joinpath(CHECKSUM_RESOURCE).read_text("utf-8")
    digests: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        digest, filename = stripped.split(maxsplit=1)
        digests[filename.lstrip("*")] = digest
    return digests


SOURCES: dict[str, Source] = _sources()


def source(key: str) -> Source:
    """Look up a source by key, naming the valid keys if it is not one."""
    if key not in SOURCES:
        msg = f"unknown source {key!r}; known: {', '.join(sorted(SOURCES))}"
        raise KeyError(msg)
    return SOURCES[key]


def repo_root() -> Path:
    """The repository root, three levels above this file in the src layout."""
    return Path(__file__).resolve().parents[3]


def cache_root() -> Path:
    """The cache outside the repository: ``$FAIRSHARE_DATA``, else the user's cache folder.

    Not ``data/`` in the working tree. The Open Bandit Dataset unpacks to about 11.7 GB, and
    a working tree under a synced folder (OneDrive here) would upload all of it, which is
    redistribution in all but name. ``%LOCALAPPDATA%`` on Windows and ``$XDG_CACHE_HOME``
    (default ``~/.cache``) elsewhere are never synced.
    """
    override = os.environ.get("FAIRSHARE_DATA")
    if override:
        return Path(override)
    local = os.environ.get("LOCALAPPDATA")
    if local:
        return Path(local) / "fairshare"
    xdg = os.environ.get("XDG_CACHE_HOME")
    return (Path(xdg) if xdg else Path.home() / ".cache") / "fairshare"


def data_dir() -> Path:
    """Where raw downloads are cached, exactly as published."""
    return cache_root() / "raw"


def derived_dir() -> Path:
    """Where columnar copies made from the raw files are cached; never committed either."""
    return cache_root() / "derived"


def checksum_file() -> Path:
    """The checksum file in the source tree, which ``record_digest`` appends to."""
    return Path(__file__).resolve().parent / CHECKSUM_RESOURCE
