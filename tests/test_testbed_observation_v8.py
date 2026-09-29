import math

import numpy as np

from testbed.env import RacingTestbedEnv, TestbedConfig
from testbed.observation import NUM_RAYS, observation_dim, observe


def test_defaults_reproduce_the_legacy_observation():
    track = np.arange(20, dtype=float)
    legacy = np.array([track[5 + 1 + i] for i in range(NUM_RAYS)] + [0.7], dtype=np.float32)
    np.testing.assert_array_equal(observe(track, 5, 0.7, True), legacy)


def test_num_rays_and_ray_scale():
    track = np.arange(40, dtype=float)
    obs = observe(track, 3, 0.0, False, num_rays=12, ray_scale=0.1)
    np.testing.assert_allclose(obs, 0.1 * track[4:16], rtol=1e-6)
    assert observation_dim(False, num_rays=12) == 12


def test_texture_phase_difference_between_two_frames_is_the_displacement():
    track, period = np.zeros(50), 4.0
    a = observe(track, 10, 0.0, False, texture_period=period, position_f=10.3)
    b = observe(track, 11, 0.0, False, texture_period=period, position_f=11.45)
    theta_a = math.atan2(a[NUM_RAYS], a[NUM_RAYS + 1])
    theta_b = math.atan2(b[NUM_RAYS], b[NUM_RAYS + 1])
    dphi = (theta_b - theta_a) % (2 * math.pi)
    assert abs(dphi * period / (2 * math.pi) - 1.15) < 1e-5


def test_layout_is_rays_then_texture_then_velocity():
    obs = observe(np.zeros(30), 0, 0.9, True, num_rays=4, texture_period=4.0, position_f=1.0)
    assert obs.shape == (4 + 2 + 1,)
    assert obs[-1] == np.float32(0.9)
    assert observation_dim(True, num_rays=4, texture=True) == 7


def test_env_uses_the_new_fields_and_repeated_stack_mode():
    cfg = TestbedConfig(num_frames=4, stack_mode='repeated', num_rays=12, texture_period=4.0)
    env = RacingTestbedEnv(cfg)
    assert env.observation_space.shape == (4 * 14,)
    env.reset(seed=0)
    obs, *_ = env.step(2)
    frame = obs[-14:]
    np.testing.assert_array_equal(obs, np.tile(frame, 4))
