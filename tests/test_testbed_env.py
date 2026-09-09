import numpy as np
import pytest

from testbed.env import RacingTestbedEnv, TestbedConfig
from testbed.dynamics import SPEED_TIERS
from testbed.policy import MLPActorCritic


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
    # The central dynamic: commanding top speed into the default (0.1 m)
    # corner ends the episode there, and a velocity-blind agent cannot know
    # to do otherwise.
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


def test_shuffled_stacking_is_a_genuine_capacity_control():
    # Cell E and experiment T3 depend on ordered vs. shuffled frame stacking
    # being a *control*: same observation dimension, same network capacity,
    # same information content per step — only temporal order destroyed. If
    # the two conditions differed in shape, or shuffling silently dropped or
    # duplicated content instead of reordering it, the "control" would not
    # control for anything and T3's conclusion would be uninterpretable.
    common = dict(
        length=60, first_corner_at=5, corner_radius=0.1, inertia=0.0,
        num_frames=4, include_velocity=True, seed=42,
    )
    env_ordered = RacingTestbedEnv(TestbedConfig(shuffle_frames=False, **common))
    env_shuffled = RacingTestbedEnv(TestbedConfig(shuffle_frames=True, **common))

    # Same observation dimension...
    assert env_ordered.observation_space.shape == env_shuffled.observation_space.shape

    # ...and therefore the same network parameter count, since the trunk's
    # input width is the only thing that depends on it.
    net_ordered = MLPActorCritic(
        obs_dim=env_ordered.observation_space.shape[0], n_actions=env_ordered.action_space.n
    )
    net_shuffled = MLPActorCritic(
        obs_dim=env_shuffled.observation_space.shape[0], n_actions=env_shuffled.action_space.n
    )
    params_ordered = sum(p.numel() for p in net_ordered.parameters())
    params_shuffled = sum(p.numel() for p in net_shuffled.parameters())
    assert params_ordered == params_shuffled

    env_ordered.reset(seed=42)
    env_shuffled.reset(seed=42)

    per_dim = env_ordered._per_frame_dim
    num_frames = common['num_frames']
    order_ever_differed = False
    for _ in range(30):
        obs_o, _, term_o, trunc_o, _ = env_ordered.step(0)   # slowest tier, survives
        obs_s, _, term_s, trunc_s, _ = env_shuffled.step(0)

        frames_o = [tuple(obs_o[i * per_dim:(i + 1) * per_dim]) for i in range(num_frames)]
        frames_s = [tuple(obs_s[i * per_dim:(i + 1) * per_dim]) for i in range(num_frames)]

        # Same content: the shuffled stack is a reordering, not a different
        # set, of the same underlying frames.
        assert sorted(frames_o) == sorted(frames_s)
        if frames_o != frames_s:
            order_ever_differed = True

        if term_o or trunc_o:
            env_ordered.reset()
        if term_s or trunc_s:
            env_shuffled.reset()

    # ...while actually being capable of differing in order -- otherwise this
    # would just be a duplicate of the ordered condition wearing a different
    # config flag, not a control for temporal order.
    assert order_ever_differed
