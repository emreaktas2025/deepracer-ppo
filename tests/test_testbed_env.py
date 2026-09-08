import numpy as np
import pytest

from testbed.env import RacingTestbedEnv, TestbedConfig
from testbed.dynamics import SPEED_TIERS


def test_observation_space_matches_the_configured_switches():
    env = RacingTestbedEnv(TestbedConfig(num_frames=1, include_velocity=False))
    assert env.observation_space.shape == (8,)
    env4 = RacingTestbedEnv(TestbedConfig(num_frames=4, include_velocity=False))
    assert env4.observation_space.shape == (32,)
    env_v = RacingTestbedEnv(TestbedConfig(num_frames=1, include_velocity=True))
    assert env_v.observation_space.shape == (9,)


def test_action_space_is_the_speed_tiers():
    env = RacingTestbedEnv(TestbedConfig())
    assert env.action_space.n == len(SPEED_TIERS)


def test_reset_returns_an_observation_in_the_space():
    env = RacingTestbedEnv(TestbedConfig())
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert info['progress_pct'] == 0.0


def test_always_fast_agent_crashes_at_the_first_hard_corner():
    # The central dynamic: commanding top speed into a 0.5 m corner ends the
    # episode there, and a velocity-blind agent cannot know to do otherwise.
    cfg = TestbedConfig(length=200, first_corner_at=40, inertia=0.0)
    env = RacingTestbedEnv(cfg)
    env.reset(seed=0)
    steps = 0
    terminated = False
    while not terminated and steps < 400:
        _, _, terminated, _, info = env.step(len(SPEED_TIERS) - 1)
        steps += 1
    assert terminated
    # At 1.2 cells/step the corner at cell 40 arrives on step ceil(40/1.2) = 34.
    assert info['episode']['l'] == pytest.approx(34, abs=2)


def test_crash_point_moves_with_the_corner():
    lengths = []
    for at in (20, 60):
        env = RacingTestbedEnv(
            TestbedConfig(length=200, first_corner_at=at, inertia=0.0)
        )
        env.reset(seed=0)
        terminated = False
        info = {}
        while not terminated:
            _, _, terminated, _, info = env.step(len(SPEED_TIERS) - 1)
        lengths.append(info['episode']['l'])
    # 20/1.2 = 17 steps vs 60/1.2 = 50 steps.
    assert lengths[1] > lengths[0] + 20


def test_slow_agent_survives_the_corner():
    cfg = TestbedConfig(length=60, first_corner_at=40, inertia=0.0)
    env = RacingTestbedEnv(cfg)
    env.reset(seed=0)
    terminated = truncated = False
    while not (terminated or truncated):
        _, _, terminated, truncated, info = env.step(0)   # slowest tier
    assert truncated and not terminated   # finished the track, did not crash


def test_seeding_is_reproducible():
    a = RacingTestbedEnv(TestbedConfig(seed=7)); obs_a, _ = a.reset(seed=7)
    b = RacingTestbedEnv(TestbedConfig(seed=7)); obs_b, _ = b.reset(seed=7)
    np.testing.assert_array_equal(obs_a, obs_b)
