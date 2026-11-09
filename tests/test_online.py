"""The online loop: propensities on every decision, and a reward join that loses nothing."""

import numpy as np
import pytest

from fairshare.online.join import audit
from fairshare.online.service import create_app, decide
from fairshare.online.store import (
    AlreadyRewardedError,
    MemoryStore,
    State,
    UnknownDecisionError,
)


def test_the_state_round_trips_through_bytes():
    state = State.prior(3, 4)
    state.b[1, 2] = 0.5
    state.version = 7
    back = State.loads(state.dumps())
    assert back.version == 7
    np.testing.assert_array_equal(back.a_inv, state.a_inv)
    np.testing.assert_array_equal(back.b, state.b)


def test_a_replayed_log_joins_every_reward_once_and_out_of_order():
    rng = np.random.default_rng(0)
    store = MemoryStore(3, 4)
    records = [decide(store, rng.normal(size=4).tolist(), v=0.2, seed=1) for _ in range(500)]
    # Rewards arrive shuffled, and a fifth of decisions never get one.
    order = rng.permutation(len(records))[:400]
    for i in order:
        store.reward(records[i].decision_id, float(rng.random() < 0.2))
    with pytest.raises(AlreadyRewardedError):
        store.reward(records[order[0]].decision_id, 1.0)
    with pytest.raises(UnknownDecisionError):
        store.reward("no-such-id", 1.0)
    out = audit(store.records(), rewards_sent=400)
    assert out == out | {"decisions": 500, "joined": 400, "pending": 100, "lost": 0}
    assert out["min_propensity"] > 0
    assert store.state().version == 400


def test_a_decision_can_be_recomputed_from_its_id_and_state():
    store = MemoryStore(3, 4)
    first = decide(store, [0.1, 0.2, 0.3, 0.4], v=0.2, seed=5, decision_id="abc")
    again = decide(MemoryStore(3, 4), [0.1, 0.2, 0.3, 0.4], v=0.2, seed=5, decision_id="abc")
    assert (first.action, first.probabilities) == (again.action, again.probabilities)


def test_the_endpoints_return_propensities_and_refuse_bad_rewards():
    from fastapi.testclient import TestClient

    client = TestClient(create_app(MemoryStore(3, 4), v=0.2, seed=1))
    out = client.post("/decide", json={"context": [0.0, 1.0, 0.0, 1.0]}).json()
    assert out["propensity"] == pytest.approx(out["probabilities"][out["action"]])
    ok = client.post("/reward", json={"decision_id": out["decision_id"], "reward": 1.0})
    assert ok.status_code == 204
    again = client.post("/reward", json={"decision_id": out["decision_id"], "reward": 1.0})
    assert again.status_code == 409
    assert client.post("/reward", json={"decision_id": "x", "reward": 1.0}).status_code == 404
    assert client.post("/decide", json={"context": [0.0]}).status_code == 422
    assert client.get("/health").json() == {"ok": True, "version": 1}


def test_the_quantile_interval_contains_its_point():
    from fairshare.online.bench import quantile_with_interval

    values = np.random.default_rng(0).exponential(size=5_000)
    out = quantile_with_interval(values, 0.99, n_boot=200)
    low, high = out["ci"]
    assert low <= out["value"] <= high
    assert out["value"] == pytest.approx(np.log(100), rel=0.1)
