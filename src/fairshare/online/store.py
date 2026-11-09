"""The online loop's state: the policy's sufficient statistics and the decision log.

PLAN.md section 2.8. Two implementations of one interface: ``RedisStore`` for the service,
and ``MemoryStore`` for tests and for replaying a log offline. The policy is linear Thompson
sampling, whose sufficient statistics are each arm's ``A^-1`` and ``b`` (``RidgeArms``).

A decision record holds everything a later evaluation needs: the context, the action, its
propensity, the whole distribution it was drawn from, the version of the statistics it was
drawn under, and, once joined, the reward. A reward is joined by decision id exactly once;
an unknown id or a second reward is refused, never silently dropped or doubled.

The statistics are updated under an optimistic transaction (Redis ``WATCH``): a reward that
races another is retried on the new state, so no update is lost.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from types import TracebackType
from typing import Protocol, Self

import numpy as np

from fairshare.ope.feedback import Float
from fairshare.policies.linear import RidgeArms


class UnknownDecisionError(KeyError):
    """A reward arrived for a decision id the log does not hold."""


class AlreadyRewardedError(ValueError):
    """A second reward arrived for one decision."""


@dataclass(slots=True)
class Record:
    """One logged decision; ``reward`` is None until it is joined."""

    decision_id: str
    context: list[float]
    action: int
    propensity: float
    probabilities: list[float]
    version: int
    decided_at: float = field(default_factory=time.time)
    reward: float | None = None
    rewarded_at: float | None = None


@dataclass(slots=True)
class State:
    """Each arm's ``A^-1`` and ``b``, and how many updates made them."""

    a_inv: Float
    b: Float
    version: int = 0

    @classmethod
    def prior(cls, n_actions: int, n_features: int) -> State:
        """The ridge prior every arm starts from."""
        arms = RidgeArms(n_actions, n_features)
        return cls(arms.a_inv, arms.b, 0)

    def arms(self) -> RidgeArms:
        """The statistics as a ``RidgeArms``, for acting and updating."""
        n_actions, d = self.b.shape
        arms = RidgeArms(n_actions, d - 1)
        arms.a_inv, arms.b = self.a_inv.copy(), self.b.copy()
        return arms

    def dumps(self) -> bytes:
        """Shape-tagged float64 bytes."""
        n_actions, d = self.b.shape
        head = np.array([n_actions, d, self.version], dtype=np.int64).tobytes()
        return (
            head + self.a_inv.astype(np.float64).tobytes() + self.b.astype(np.float64).tobytes()
        )

    @classmethod
    def loads(cls, raw: bytes) -> State:
        """The inverse of ``dumps``."""
        n_actions, d, version = np.frombuffer(raw[:24], dtype=np.int64)
        body = np.frombuffer(raw[24:], dtype=np.float64)
        split = int(n_actions * d * d)
        a_inv = body[:split].reshape(int(n_actions), int(d), int(d)).copy()
        b = body[split:].reshape(int(n_actions), int(d)).copy()
        return cls(a_inv, b, int(version))


def updated(state: State, record: Record, reward: float) -> State:
    """The statistics after one rewarded decision."""
    arms = state.arms()
    arms.update(arms.features(np.asarray(record.context)), record.action, reward)
    return State(arms.a_inv, arms.b, state.version + 1)


class Store(Protocol):
    """What the service needs from its state."""

    def state(self) -> State:
        """The current statistics."""
        ...

    def log(self, record: Record) -> None:
        """Write a new decision; refuses an id already in the log."""
        ...

    def reward(self, decision_id: str, reward: float) -> Record:
        """Join a reward to its decision and update the statistics, once."""
        ...

    def records(self) -> list[Record]:
        """The whole log, in decision order."""
        ...


class MemoryStore:
    """A store in this process; the same rules as Redis, for tests and offline replay."""

    def __init__(self, n_actions: int, n_features: int) -> None:
        """Start from the prior with an empty log."""
        self._state = State.prior(n_actions, n_features)
        self._log: dict[str, Record] = {}

    def state(self) -> State:
        """The current statistics."""
        return self._state

    def log(self, record: Record) -> None:
        """Write a new decision; refuses an id already in the log."""
        if record.decision_id in self._log:
            msg = f"decision {record.decision_id} is already logged"
            raise ValueError(msg)
        self._log[record.decision_id] = record

    def reward(self, decision_id: str, reward: float) -> Record:
        """Join a reward to its decision and update the statistics, once."""
        record = _check(self._log.get(decision_id), decision_id)
        record.reward, record.rewarded_at = reward, time.time()
        self._state = updated(self._state, record, reward)
        return record

    def records(self) -> list[Record]:
        """The whole log, in decision order."""
        return sorted(self._log.values(), key=lambda r: r.decided_at)


def _check(record: Record | None, decision_id: str) -> Record:
    if record is None:
        raise UnknownDecisionError(decision_id)
    if record.reward is not None:
        msg = f"decision {decision_id} already has a reward"
        raise AlreadyRewardedError(msg)
    return record


class Pipeline(Protocol):
    """The part of a ``redis`` pipeline the store uses, with the sync client's types."""

    def __enter__(self) -> Self: ...  # noqa: D105
    def __exit__(  # noqa: D105
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None: ...
    def watch(self, *names: str) -> object: ...  # noqa: D102
    def hget(self, name: str, key: str) -> bytes | None: ...  # noqa: D102
    def get(self, name: str) -> bytes: ...  # noqa: D102
    def multi(self) -> None: ...  # noqa: D102
    def set(self, name: str, value: bytes) -> object: ...  # noqa: D102
    def hset(self, name: str, key: str, value: str) -> object: ...  # noqa: D102
    def execute(self) -> list[object]: ...  # noqa: D102


class RedisLike(Protocol):
    """The part of ``redis.Redis`` the store uses, with the sync client's types.

    redis-py annotates every command as sync-or-async; this states the sync shape once, and
    the service casts its client to it.
    """

    def setnx(self, name: str, value: bytes) -> object: ...  # noqa: D102
    def get(self, name: str) -> bytes: ...  # noqa: D102
    def hsetnx(self, name: str, key: str, value: str) -> int: ...  # noqa: D102
    def rpush(self, name: str, *values: str) -> object: ...  # noqa: D102
    def lrange(self, name: str, start: int, end: int) -> list[bytes]: ...  # noqa: D102
    def hmget(self, name: str, keys: list[str]) -> list[bytes]: ...  # noqa: D102
    def pipeline(self) -> Pipeline: ...  # noqa: D102


STATE_KEY = "fairshare:state"
LOG_KEY = "fairshare:log"
ORDER_KEY = "fairshare:order"


class RedisStore:
    """The statistics in one key, each decision in a hash field, the order in a list."""

    def __init__(self, client: RedisLike, n_actions: int, n_features: int) -> None:
        """``client`` is a ``redis.Redis``; the prior is written if no state exists."""
        self.client = client
        self.client.setnx(STATE_KEY, State.prior(n_actions, n_features).dumps())

    def state(self) -> State:
        """The current statistics."""
        return State.loads(self.client.get(STATE_KEY))

    def log(self, record: Record) -> None:
        """Write a new decision; refuses an id already in the log."""
        if not self.client.hsetnx(LOG_KEY, record.decision_id, json.dumps(asdict(record))):
            msg = f"decision {record.decision_id} is already logged"
            raise ValueError(msg)
        self.client.rpush(ORDER_KEY, record.decision_id)

    def reward(self, decision_id: str, reward: float) -> Record:
        """Join a reward and update the statistics in one optimistic transaction."""
        import redis

        while True:
            with self.client.pipeline() as pipe:
                try:
                    pipe.watch(STATE_KEY, LOG_KEY)
                    raw = pipe.hget(LOG_KEY, decision_id)
                    record = _check(
                        None if raw is None else Record(**json.loads(raw)), decision_id
                    )
                    record.reward, record.rewarded_at = reward, time.time()
                    new = updated(State.loads(pipe.get(STATE_KEY)), record, reward)
                    pipe.multi()
                    pipe.set(STATE_KEY, new.dumps())
                    pipe.hset(LOG_KEY, decision_id, json.dumps(asdict(record)))
                    pipe.execute()
                    return record
                except redis.WatchError:
                    continue

    def records(self) -> list[Record]:
        """The whole log, in decision order."""
        ids = [
            i.decode() if isinstance(i, bytes) else i
            for i in self.client.lrange(ORDER_KEY, 0, -1)
        ]
        raw = self.client.hmget(LOG_KEY, ids) if ids else []
        return [Record(**json.loads(r)) for r in raw]
