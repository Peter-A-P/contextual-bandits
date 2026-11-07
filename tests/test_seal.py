"""The seal refuses the truth when missing, changed or uncommitted, and only then."""

import json
import subprocess
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from fairshare.data import obd
from fairshare.ope import seal, truth

SETTINGS = {"reward_model": {"kind": "lightgbm", "n_estimators": 100}, "tau": 10.0, "seed": 7}


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.invalid")
    _git(tmp_path, "config", "user.name", "test")
    _git(tmp_path, "config", "commit.gpgsign", "false")
    (tmp_path / "README").write_text("x\n")
    _git(tmp_path, "add", "README")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def _commit_seal(repo: Path) -> None:
    _git(repo, "add", "manifests")
    _git(repo, "commit", "-q", "-m", "seal")


def test_no_seal_refuses(repo):
    with pytest.raises(seal.SealError, match="no OPE seal"):
        seal.verify(root=repo)


def test_an_uncommitted_seal_refuses(repo):
    seal.write(SETTINGS, root=repo)
    with pytest.raises(seal.SealError, match="not committed"):
        seal.verify(root=repo)


def test_a_committed_seal_returns_its_settings(repo):
    value = seal.write(SETTINGS, root=repo)
    _commit_seal(repo)
    assert seal.verify(root=repo) == SETTINGS
    assert value == seal.digest(SETTINGS)


def test_a_setting_changed_after_the_seal_refuses(repo):
    seal.write(SETTINGS, root=repo)
    _commit_seal(repo)
    path = repo / seal.SEAL_JSON
    changed = json.loads(path.read_text()) | {"tau": 20.0}
    path.write_text(json.dumps(changed))
    with pytest.raises(seal.SealError, match="hash"):
        seal.verify(root=repo)


def test_a_changed_setting_with_a_matching_but_uncommitted_hash_refuses(repo):
    seal.write(SETTINGS, root=repo)
    _commit_seal(repo)
    changed = SETTINGS | {"tau": 20.0}
    (repo / seal.SEAL_JSON).write_text(json.dumps(changed))
    (repo / seal.SEAL_HASH).write_text(seal.digest(changed) + "  ope-seal.json\n")
    with pytest.raises(seal.SealError, match="uncommitted"):
        seal.verify(root=repo)


def test_line_endings_rewritten_on_checkout_do_not_break_a_valid_seal(repo):
    seal.write(SETTINGS, root=repo)
    _commit_seal(repo)
    path = repo / seal.SEAL_JSON
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    # The canonical hash still matches; git sees a line-ending change only if autocrlf is
    # off, so normalise the index view the way a Windows checkout would.
    _git(repo, "config", "core.autocrlf", "true")
    assert seal.verify(root=repo) == SETTINGS


def test_a_seal_is_never_replaced_by_accident(repo):
    seal.write(SETTINGS, root=repo)
    with pytest.raises(FileExistsError):
        seal.write(SETTINGS | {"tau": 1.0}, root=repo)


def test_the_truth_reader_refuses_without_a_seal_and_reads_with_one(
    repo, tmp_path, monkeypatch
):
    cache = tmp_path / "cache"
    monkeypatch.setenv("FAIRSHARE_DATA", str(cache))
    target = obd.paths("bts", "men").truth
    assert target is not None
    target.parent.mkdir(parents=True)
    pl.DataFrame({"row": [0, 1, 2, 3], "click": [0, 1, 0, 0]}).write_parquet(target)
    with pytest.raises(seal.SealError):
        truth.load_truth_clicks("men", root=repo)
    seal.write(SETTINGS, root=repo)
    _commit_seal(repo)
    np.testing.assert_array_equal(truth.load_truth_clicks("men", root=repo), [0, 1, 0, 0])


def test_the_log_loader_will_not_hand_out_the_sealed_column():
    with pytest.raises(PermissionError, match="sealed"):
        obd.load_log("bts", "all", columns=["item_id", "click"])
