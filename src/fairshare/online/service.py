"""The decision endpoint: a context in, a message and its propensity out, the reward later.

``POST /decide`` reads the current statistics, draws linear Thompson sampling's Monte Carlo
distribution (``policies.thompson``), samples the action from it, logs the whole decision and
returns its id. ``POST /reward`` joins a reward to that id and updates the statistics; an
unknown id is a 404 and a second reward a 409, so nothing is dropped or counted twice.

Each decision's random stream is seeded from the service seed and the decision id, so a
decision can be recomputed from the log and the statistics it names.
"""

from __future__ import annotations

import hashlib
import uuid
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from pydantic import BaseModel

from fairshare.online.store import (
    AlreadyRewardedError,
    Record,
    Store,
    UnknownDecisionError,
)
from fairshare.policies.base import draw, sampled_argmax_distribution
from fairshare.policies.thompson import check_draws

if TYPE_CHECKING:
    from fastapi import FastAPI

N_DRAWS = 256


class DecideIn(BaseModel):
    """A decision request: the customer's context, as the policy sees it."""

    context: list[float]


class RewardIn(BaseModel):
    """A reward for a logged decision."""

    decision_id: str
    reward: float


def decision_rng(seed: int, decision_id: str) -> np.random.Generator:
    """The random stream for one decision."""
    digest = hashlib.sha256(f"{seed}:{decision_id}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def decide(
    store: Store,
    context: list[float],
    *,
    v: float,
    seed: int,
    decision_id: str | None = None,
    n_draws: int = N_DRAWS,
) -> Record:
    """One decision under the store's current statistics, logged before it is returned."""
    check_draws(n_draws)
    state = store.state()
    arms = state.arms()
    x = arms.features(np.asarray(context, dtype=np.float64))
    did = decision_id or uuid.uuid4().hex
    rng = decision_rng(seed, did)
    mean, sd = arms.mean(x), v * np.sqrt(arms.variance(x))
    samples = mean + sd * rng.standard_normal((n_draws, arms.n_actions))
    d = draw(sampled_argmax_distribution(samples), rng)
    record = Record(
        decision_id=did,
        context=[float(c) for c in context],
        action=d.action,
        propensity=d.propensity,
        probabilities=d.probabilities.tolist(),
        version=state.version,
    )
    store.log(record)
    return record


def create_app(store: Store, *, v: float, seed: int) -> FastAPI:
    """The FastAPI app over ``store``."""
    from fastapi import FastAPI, HTTPException

    app = FastAPI(title="fairshare decision loop")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "version": store.state().version}

    @app.post("/decide")
    def post_decide(body: DecideIn) -> dict[str, Any]:
        try:
            r = decide(store, body.context, v=v, seed=seed)
        except ValueError as err:
            raise HTTPException(status_code=422, detail=str(err)) from err
        return {
            "decision_id": r.decision_id,
            "action": r.action,
            "propensity": r.propensity,
            "probabilities": r.probabilities,
            "version": r.version,
        }

    @app.post("/reward", status_code=204)
    def post_reward(body: RewardIn) -> None:
        try:
            store.reward(body.decision_id, body.reward)
        except UnknownDecisionError as err:
            raise HTTPException(status_code=404, detail="unknown decision id") from err
        except AlreadyRewardedError as err:
            raise HTTPException(status_code=409, detail=str(err)) from err

    return app


def app_from_env() -> FastAPI:
    """The app uvicorn serves: Redis from ``REDIS_URL``, ``v`` from the swept config."""
    import os

    import redis

    from fairshare.policies.registry import load_config

    v = float(load_config()["policies"]["linear-thompson"]["v"])
    n_features = int(os.environ.get("FAIRSHARE_FEATURES", "12"))
    client = redis.Redis.from_url(os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
    from fairshare.online.store import RedisLike, RedisStore

    store = RedisStore(cast("RedisLike", client), 3, n_features)
    return create_app(store, v=v, seed=int(os.environ.get("FAIRSHARE_SEED", "20261116")))
