"""The sprint-or-cruise environment is the one-state problem the theory solves in closed form."""
import numpy as np

from benchmarks.envs import make_env
from resets.toy import toy_spec


def _env(sprint_reward=10.0, horizon=5):
    env = make_env('SprintOrCruise', 'full', seed=0, spec=toy_spec(sprint_reward, horizon=horizon))
    env.reset(seed=0)
    return env


def test_cruising_pays_one_and_carries_on_until_the_time_limit():
    env = _env(horizon=5)
    steps = [env.step(0) for _ in range(5)]
    assert [r for _, r, _, _, _ in steps] == [1.0] * 5
    assert [te for _, _, te, _, _ in steps] == [False] * 5              # never a real ending
    assert [tr for _, _, _, tr, _ in steps] == [False] * 4 + [True]     # only the time limit


def test_sprinting_pays_the_sprint_reward_and_ends_the_episode():
    _, r, te, tr, _ = _env(sprint_reward=10.0).step(1)
    assert (r, te, tr) == (10.0, True, False)


def test_the_observation_never_changes():
    env = _env()
    first, _ = env.reset(seed=1)
    after, *_ = env.step(0)
    np.testing.assert_array_equal(first, after)
