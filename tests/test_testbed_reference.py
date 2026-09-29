import numpy as np

from testbed.env import TestbedConfig, required_length
from testbed.reference import (greedy_actions, reference_distance, speed_envelope,
                               track_limits)
from testbed.track import make_random_track
from testbed.vec_sim import VecTestbed


def _v8(**kw):
    base = dict(random_track=True, texture_period=4.0, ray_scale=0.1, reward='delta',
                cap_mode='timeout', max_episode_steps=400, num_rays=12, mean_corner_spacing=40.0)
    base.update(kw)
    base['length'] = required_length(base['max_episode_steps'], base['num_rays'])
    return TestbedConfig(**base)


def test_greedy_reference_never_crashes_without_noise():
    cfg = _v8()
    for s in range(30):
        track = make_random_track(np.random.default_rng([s, 0]), cfg.length, cfg.mean_corner_spacing)
        lim = track_limits(track, cfg.mu)
        xs, E = speed_envelope(lim, cfg.inertia)
        x, v = np.zeros(1), np.zeros(1)
        for _ in range(cfg.max_episode_steps):
            a = greedy_actions(lim, xs, E, x, v, cfg.inertia, 0.0)
            v = np.maximum(0.0, v + (1 - cfg.inertia) * (np.array([0.5, 0.8, 1.2])[a] - v))
            x = np.minimum(x + v, cfg.length - 1)
            assert v[0] <= lim[int(x[0])], f'seed {s} crashed at x={x[0]:.2f}'


def test_envelope_respects_corner_limits():
    cfg = _v8()
    track = make_random_track(np.random.default_rng([4, 0]), cfg.length, cfg.mean_corner_spacing)
    lim = track_limits(track, cfg.mu)
    xs, E = speed_envelope(lim, cfg.inertia)
    assert np.all(E <= lim[xs.astype(int)] + 1e-9)


def _policy_distance(cfg, seed, policy):
    vec = VecTestbed(cfg, 64, iter([seed] * 64), auto_reset=False, rng=np.random.default_rng(1))
    rng = np.random.default_rng(2)
    while vec.active.any():
        vec.step(policy(rng))
    return vec.dist.mean()


def test_reference_beats_constant_tiers_and_a_blind_mixture():
    cfg = _v8()
    for s in range(5):
        ref = reference_distance(cfg, s)
        for tier in range(3):
            assert ref >= _policy_distance(cfg, s, lambda rng, k=tier: np.full(64, k)) - 1e-9
        mix = lambda rng: np.where(rng.random(64) < 0.7, 2, 1)
        assert ref >= _policy_distance(cfg, s, mix) - 1e-9


def test_reference_is_deterministic_and_handles_noise():
    cfg = _v8(speed_noise_sigma=0.02)
    assert reference_distance(cfg, 3) == reference_distance(cfg, 3)
    assert 0 < reference_distance(cfg, 3) <= 1.2 * cfg.max_episode_steps + 1
