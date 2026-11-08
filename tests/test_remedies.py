"""The two remedies for a small segment's burden: one model per segment, and a uniform floor."""

import numpy as np
import pytest

from fairshare.env.simulator import Simulator
from fairshare.ope.feedback import Float
from fairshare.policies.base import Policy
from fairshare.policies.remedies import BySegment, Floor, segment_seed
from fairshare.policies.thompson import LinearThompson
from fairshare.policies.uniform import Uniform


def segment_of(context: Float) -> int:
    return int(context[0] > 0.5)


def test_each_segment_gets_its_own_copy_and_only_that_copy_learns():
    seen: list[int] = []

    def build(seed: int) -> Policy:
        seen.append(seed)
        return LinearThompson(3, 1, v=1.0, seed=seed)

    policy = BySegment(build, segment_of, 2, seed=7)
    assert seen == [segment_seed(7, 0), segment_seed(7, 1)]
    assert len(set(seen)) == 2
    policy.update(np.array([1.0]), 0, 1.0)
    first, second = policy.copies
    assert isinstance(first, LinearThompson)
    assert isinstance(second, LinearThompson)
    assert not first.model.b.any()
    assert second.model.b[0].any()


def test_the_floor_mixes_uniform_in_only_over_the_trigger_and_states_it():
    inner = LinearThompson(3, 1, v=1e-6, seed=1)
    floor = Floor(inner, segment_of, 2, trigger=1.0, epsilon=0.2, seed=1, warmup=0)
    # Segment 1 carries all the regret so far: it is over the trigger.
    floor.observe_regret(np.array([0.0]), 0.0)
    floor.observe_regret(np.array([1.0]), 1.0)
    decision = floor.act(np.array([1.0]))
    assert decision.probabilities.min() >= 0.2 / 3 - 1e-12
    assert decision.propensity == pytest.approx(decision.probabilities[decision.action])
    assert floor.held == 1
    floor.act(np.array([0.0]))  # segment 0 is under: untouched
    assert floor.held == 1
    with pytest.raises(ValueError, match="epsilon"):
        Floor(Uniform(3, seed=0), segment_of, 2, trigger=1.0, epsilon=0.0, seed=0)


def test_on_the_toy_one_model_per_segment_lowers_the_small_segments_burden():
    from fairshare.policies.capped import Capped

    rng = np.random.default_rng(0)
    small = rng.random(5_000) < 0.2
    mu = np.where(small[:, None], [0.30, 0.10, 0.05], [0.10, 0.30, 0.05])
    sim = Simulator(small[:, None].astype(np.float64), mu)
    shared = Capped(LinearThompson(3, 1, v=1.0, seed=1), segment_of, 2, cap=1e9, seed=1)
    split = BySegment(lambda s: LinearThompson(3, 1, v=1.0, seed=s), segment_of, 2, seed=1)
    tracker = Capped(split, segment_of, 2, cap=1e9, seed=1)
    a = sim.run(shared, 20_000, seed=3)
    b = sim.run(tracker, 20_000, seed=3)
    assert tracker.ratio(1) < shared.ratio(1)
    assert b.regret.sum() < a.regret.sum()


def test_the_runner_queues_every_remedy_for_the_chosen_policies():
    from fairshare.sweep.runner import REMEDIES, jobs_for

    jobs = jobs_for(["uniform"], ["logistic"], [1, 2], remedy_policies=["linear-thompson"])
    queued = {(k, p) for k, p, _, _ in jobs if k in REMEDIES}
    assert queued == {(r, "linear-thompson") for r in REMEDIES}
