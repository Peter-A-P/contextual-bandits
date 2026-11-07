"""The fetch refuses what it cannot verify, and a recorded digest is never replaced."""

from pathlib import Path

import pytest

from fairshare.data import fetch as fetch_mod
from fairshare.data import registry
from fairshare.data.fetch import (
    ChecksumMismatchError,
    UnrecordedChecksumError,
    fetch,
    record_digest,
    sha256_of,
)


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """A data directory, a checksum file and a fake network, all in tmp_path."""
    data = tmp_path / "raw"
    sums = tmp_path / "checksums.sha256"
    sums.write_text("# test\n", encoding="utf-8")
    payload = {"bytes": b"rows\n1\n2\n"}

    def fake_download(spec, target: Path, *, quiet: bool) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload["bytes"])

    def fake_checksums() -> dict[str, str]:
        out = {}
        for line in sums.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                digest, name = line.split(maxsplit=1)
                out[name] = digest
        return out

    fake_checksums.cache_clear = lambda: None  # type: ignore[attr-defined]
    monkeypatch.setenv("FAIRSHARE_DATA", str(tmp_path))
    monkeypatch.setattr(fetch_mod, "_download", fake_download)
    monkeypatch.setattr(registry, "checksums", fake_checksums)
    monkeypatch.setattr(fetch_mod, "checksums", fake_checksums)
    monkeypatch.setattr(fetch_mod, "checksum_file", lambda: sums)
    return data, sums, payload


def test_a_file_with_no_digest_is_refused_unless_recording(sandbox):
    with pytest.raises(UnrecordedChecksumError):
        fetch("obd", quiet=True)
    path = fetch("obd", record=True, quiet=True)
    assert path.exists()


def test_recording_writes_the_digest_once_and_refuses_a_second_time(sandbox):
    _, sums, _ = sandbox
    path = fetch("obd", record=True, quiet=True)
    digest = record_digest("obd")
    assert digest == sha256_of(path)
    assert f"{digest}  open_bandit_dataset.zip" in sums.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="already has a digest"):
        record_digest("obd")


def test_a_changed_file_is_deleted_and_refused(sandbox):
    _, _, payload = sandbox
    fetch("obd", record=True, quiet=True)
    record_digest("obd")
    cached = fetch("obd", quiet=True)
    cached.write_bytes(b"tampered")
    payload["bytes"] = b"a different file upstream"
    with pytest.raises(ChecksumMismatchError):
        fetch("obd", quiet=True)
    assert not cached.exists()


def test_hillstrom_uses_the_digest_01_recorded():
    spec = registry.source("hillstrom")
    assert spec.expected_sha256 == (
        "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"
    )
    assert spec.url.startswith("http://www.minethatdata.com/")
