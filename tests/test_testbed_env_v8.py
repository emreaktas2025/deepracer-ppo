import math

import numpy as np
import pytest

from testbed.dynamics import G
from testbed.env import RacingTestbedEnv, TestbedConfig, required_length
from testbed.track import limit_to_curvature, make_random_track


def _v8(**kw):
    base = dict(random_track=True, texture_period=4.0, ray_scale=0.1, reward='delta',
                cap_mode='timeout', max_episode_steps=400, num_rays=12)
    base.update(kw)
    base['length'] = required_length(base['max_episode_steps'], base['num_rays'])
    return TestbedConfig(**base)


def _limits(track):
    return sorted({round(math.sqrt(G / c), 6) for c in track if c > 0})


def _corner_starts(track):
    return [i for i in range(len(track)) if track[i] > 0 and (i == 0 or track[i - 1] == 0)]


def test_limit_to_curvature_inverts_the_limit_speed():
    assert math.isclose(math.sqrt(G / limit_to_curvature(0.8)), 0.8)


def test_random_track_is_reproducible_and_within_the_declared_ranges():
    a = make_random_track(np.random.default_rng([7, 0]), 500, 40.0)
    b = make_random_track(np.random.default_rng([7, 0]), 500, 40.0)
    np.testing.assert_array_equal(a, b)
    assert all(0.55 - 1e-9 <= lim <= 1.15 + 1e-9 for lim in _limits(a))
    starts = _corner_starts(a)
    gaps = np.diff(starts)
    assert len(starts) >= 5 and gaps.min() >= 3 + 20 and gaps.max() <= 3 + 60


def test_first_severe_corner_is_placed_and_earlier_corners_are_milder():
    t = make_random_track(np.random.default_rng([3, 0]), 500, 40.0, first_severe_corner_at=150)
    assert math.isclose(math.sqrt(G / t[150]), 0.6)
    for s in _corner_starts(t):
        lim = math.sqrt(G / t[s])
        if s < 150:
            assert lim >= 0.8 - 1e-9 and s + 3 + 20 <= 150


def test_length_rule_is_enforced():
    with pytest.raises(ValueError):
        RacingTestbedEnv(TestbedConfig(random_track=True, length=300, max_episode_steps=400))


def test_episode_seed_option_fixes_the_track_and_is_reported():
    env = RacingTestbedEnv(_v8())
    env.reset(seed=0, options={'episode_seed': 42})
    track_a = env._track.copy()
    env.reset(options={'episode_seed': 42})
    np.testing.assert_array_equal(track_a, env._track)
    done = False
    while not done:
        _, _, te, tr, info = env.step(0)
        done = te or tr
    assert info['episode']['track_seed'] == 42


def test_delta_reward_sums_to_the_credited_distance_and_crash_step_pays_zero():
    env = RacingTestbedEnv(_v8())
    env.reset(seed=1, options={'episode_seed': 5})
    total, done = 0.0, False
    while not done:
        _, r, te, tr, info = env.step(2)          # flat out: must crash at some corner
        total += r
        done = te or tr
    assert te and r == 0.0
    assert math.isclose(total, info['episode']['distance'], rel_tol=1e-12)
    assert math.isclose(total, info['episode']['r'], rel_tol=1e-12)


def test_speed_noise_is_the_seeded_sequence_and_zero_sigma_is_noise_free():
    noisy = RacingTestbedEnv(_v8(speed_noise_sigma=0.02))
    clean = RacingTestbedEnv(_v8())
    for env in (noisy, clean):
        env.reset(seed=0, options={'episode_seed': 9})
        env.step(1)
    expected_noise = np.random.default_rng([9, 1]).normal(0.0, 0.02, 400)[0]
    assert math.isclose(noisy._speed, max(0.0, clean._speed + expected_noise), rel_tol=1e-12, abs_tol=1e-15)


def test_noise_requires_random_tracks_and_cap_mode_is_validated():
    with pytest.raises(ValueError):
        RacingTestbedEnv(TestbedConfig(speed_noise_sigma=0.02))
    with pytest.raises(ValueError):
        RacingTestbedEnv(TestbedConfig(cap_mode='bootstrap'))


def test_timeout_truncates_without_crash_at_the_cap():
    env = RacingTestbedEnv(_v8(max_episode_steps=50))
    env.reset(seed=0, options={'episode_seed': 11})
    for _ in range(50):
        _, _, te, tr, info = env.step(0)             # slowest tier never crashes (limits >= 0.55)
    assert tr and not te and info['episode']['l'] == 50


def test_reward_scale_multiplies_every_step_reward_and_leaves_distance_raw():
    unscaled = RacingTestbedEnv(_v8())
    scaled = RacingTestbedEnv(_v8(reward_scale=0.01))
    unscaled.reset(seed=1, options={'episode_seed': 5})
    scaled.reset(seed=1, options={'episode_seed': 5})
    rewards_unscaled, rewards_scaled = [], []
    info_u = info_s = None
    done = False
    while not done:
        _, r_u, te_u, tr_u, info_u = unscaled.step(2)          # flat out: must crash at some corner
        _, r_s, te_s, tr_s, info_s = scaled.step(2)
        rewards_unscaled.append(r_u)
        rewards_scaled.append(r_s)
        assert te_u == te_s and tr_u == tr_s
        done = te_u or tr_u
    assert rewards_scaled == [0.01 * r for r in rewards_unscaled]
    assert info_s['episode']['distance'] == info_u['episode']['distance']
    # Left-to-right accumulation, matching the env's own running `self._return
    # += reward` exactly -- Python 3.12's built-in sum() uses a compensated
    # (Neumaier) summation for floats and can differ by a ULP from that.
    running_total = 0.0
    for r in rewards_scaled:
        running_total += r
    assert info_s['episode']['r'] == running_total


def test_reward_scale_must_be_positive():
    with pytest.raises(ValueError):
        RacingTestbedEnv(_v8(reward_scale=0.0))
    with pytest.raises(ValueError):
        RacingTestbedEnv(_v8(reward_scale=-0.01))
