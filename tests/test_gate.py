"""The 03 gate's files: items paired by seed and round, in the shape 03's adapter reads."""

import json

import pytest

from fairshare import gate
from fairshare.eval.seeds import TUNING_SEEDS, SeedLeakError


def test_the_gate_rounds_are_fixed_spread_and_inside_the_run():
    assert len(gate.GATE_ROUNDS) == gate.N_GATE_ROUNDS == len(set(gate.GATE_ROUNDS))
    assert min(gate.GATE_ROUNDS) >= 0
    assert max(gate.GATE_ROUNDS) < gate.HORIZON
    assert min(gate.GATE_ROUNDS) < 10_000
    assert max(gate.GATE_ROUNDS) > 190_000
    assert gate.GATE_ROUNDS[:3] == tuple(sorted(gate.GATE_ROUNDS))[:3]


def test_gate_jobs_use_reporting_seeds_only():
    with pytest.raises(SeedLeakError):
        gate.jobs((TUNING_SEEDS[0],))
    assert len(gate.jobs()) == (1 + len(gate.CANDIDATES)) * 2 * 200


def test_export_writes_paired_sides_and_a_spec_per_candidate(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    visits = [1, 0] * (gate.N_GATE_ROUNDS // 2)
    for policy in (gate.BASELINE, *gate.CANDIDATES):
        for family in ("lightgbm", "logistic"):
            data = {
                "commit": "abc",
                "runs": [
                    {"policy": policy, "family": family, "seed": s, "visits": visits}
                    for s in (1000, 1001)
                ],
            }
            (runs / f"gate-{policy}-{family}.json").write_text(json.dumps(data))
    written = gate.export(runs, tmp_path / "out")
    assert len(written) == 1 + len(gate.CANDIDATES) * 2
    side = json.loads((tmp_path / "out" / "side-linear-thompson.json").read_text())
    assert set(side) == {"label", "source", "suites"}
    suite = side["suites"]["logistic"]
    assert suite["suite"] == "logistic"
    assert len(suite["outcomes"]) == 2 * gate.N_GATE_ROUNDS
    assert suite["outcomes"][f"1000-{gate.GATE_ROUNDS[0]}"] is True
    spec = (tmp_path / "out" / "spec-thompson.yaml").read_text()
    assert "delta_points: 0.5" in spec
    assert "source: {kind: outcomes_file, block: lightgbm}" in spec
