import numpy as np
import pytest

from testbed.env import TestbedConfig, required_length
from testbed.reference import (MARGIN_UNITS, TIERS, greedy_actions, reference_detail,
                               reference_distance, speed_envelope, track_limits)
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


def test_batched_margins_match_sequential_per_margin_rollout():
    """reference_detail batches every margin into one rollout of
    n_margins * n_noise rows. Each margin's mean distance must be
    bit-identical to running that margin alone, since rows never interact.
    """
    cfg = _v8(speed_noise_sigma=0.02, inertia=0.96)
    seed = 7
    n_noise = 5
    track = make_random_track(np.random.default_rng([seed, 0]), cfg.length, cfg.mean_corner_spacing)
    lim = track_limits(track, cfg.mu)
    xs, E = speed_envelope(lim, cfg.inertia)
    noise = np.stack([np.random.default_rng([seed, 2, i]).normal(0.0, cfg.speed_noise_sigma,
                                                                  cfg.max_episode_steps)
                      for i in range(n_noise)])
    u = cfg.speed_noise_sigma / np.sqrt(1.0 - cfg.inertia ** 2)
    a = 1.0 - cfg.inertia
    T = cfg.max_episode_steps

    def rollout(margin):
        x, v, alive = np.zeros(n_noise), np.zeros(n_noise), np.ones(n_noise, dtype=bool)
        for t in range(T):
            act = greedy_actions(lim, xs, E, x, v, cfg.inertia, margin)
            v_new = np.maximum(0.0, v + a * (TIERS[act] - v))
            v_new = np.maximum(0.0, v_new + noise[:, t])
            x_new = np.minimum(x + v_new, cfg.length - 1)
            crash = alive & (v_new > lim[x_new.astype(np.int64)])
            x = np.where(alive & ~crash, x_new, x)
            v = v_new
            alive &= ~crash
        return float(x.mean())

    expected = [rollout(m * u) for m in MARGIN_UNITS]
    detail = reference_detail(cfg, seed, n_noise=n_noise)
    assert detail['per_margin'] == expected


@pytest.mark.slow
@pytest.mark.parametrize('spacing', [40.0, 80.0])
@pytest.mark.parametrize('sigma', [0.01, 0.04])
def test_noisy_reference_beats_simple_policies_in_expectation(sigma, spacing):
    """Simple policies run with the same noise an env episode would draw
    (VecTestbed's own `[s, 1]` stream), evaluated in expectation over 64
    copies per track, and averaged over 10 tracks.
    """
    cfg = _v8(speed_noise_sigma=sigma, inertia=0.96, mean_corner_spacing=spacing)
    n_tracks = 10
    ref_vals = [reference_distance(cfg, s) for s in range(n_tracks)]
    ref_mean = float(np.mean(ref_vals))

    simple: dict[str, list[float]] = {}
    for tier in range(3):
        simple[f'tier{tier}'] = [_policy_distance(cfg, s, lambda rng, k=tier: np.full(64, k))
                                 for s in range(n_tracks)]
    for p in (0.3, 0.5, 0.7, 0.9):
        mix = lambda rng, p=p: np.where(rng.random(64) < p, 2, 1)
        simple[f'mix{p}'] = [_policy_distance(cfg, s, mix) for s in range(n_tracks)]

    for name, vals in simple.items():
        simple_mean = float(np.mean(vals))
        assert ref_mean >= simple_mean, (
            f'sigma={sigma} spacing={spacing}: ref_mean={ref_mean:.3f} '
            f'< {name}_mean={simple_mean:.3f}'
        )


@pytest.mark.slow
@pytest.mark.parametrize('inertia', [0.96, 0.75, 0.0])
@pytest.mark.parametrize('sigma', [0.01, 0.04])
def test_extending_the_margin_grid_gains_at_most_one_percent(sigma, inertia):
    """Whether the best margin sits at MARGIN_UNITS' edge doesn't by itself
    say anything is wrong -- a flat top costs nothing. What matters is how
    much a wider grid could still raise the reference. Compare the mean
    (over 20 tracks) of the best-of-MARGIN_UNITS distance against the
    best-of-MARGIN_UNITS-extended-with-(12, 16, 20) distance.
    """
    cfg = _v8(speed_noise_sigma=sigma, inertia=inertia, mean_corner_spacing=40.0)
    n_tracks = 20
    extended_units = MARGIN_UNITS + (12.0, 16.0, 20.0)
    base_vals = [reference_detail(cfg, s, margin_units=MARGIN_UNITS)['best'] for s in range(n_tracks)]
    extended_vals = [reference_detail(cfg, s, margin_units=extended_units)['best'] for s in range(n_tracks)]
    base_mean = float(np.mean(base_vals))
    extended_mean = float(np.mean(extended_vals))
    ratio = extended_mean / base_mean
    assert extended_mean <= 1.01 * base_mean, (
        f'sigma={sigma} inertia={inertia}: base_mean={base_mean:.3f} '
        f'extended_mean={extended_mean:.3f} ratio={ratio:.4f}'
    )
