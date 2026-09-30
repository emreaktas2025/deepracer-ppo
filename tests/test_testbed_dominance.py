"""
Nested-observation dominance (spec §0.6, final-review ruling I2).

The rays are the curvature of the next N cells (observation.py), so a
rays-64 observation contains the rays-52 one, and the tracks are
prefix-identical across ray counts. A rays-64 policy can therefore ignore
its last 12 rays and play the best rays-52 policy, which makes the rays-52
best-found ceiling a valid lower bound at rays 64 too. Every class ceiling at
(sigma, spacing, R) is the max over evaluated configurations with the same
sigma and spacing and rays <= R.
"""
import json

import numpy as np
import pytest

from testbed.env import RacingTestbedEnv
from testbed.gates import dominated_ceilings, v8_config
from testbed.track import make_random_track

CORNER_WIDTH = 3


@pytest.mark.parametrize('spacing', [40.0, 80.0])
def test_rays52_track_is_a_prefix_of_the_rays64_track(spacing):
    short_len = v8_config(num_rays=52).length
    long_len = v8_config(num_rays=64).length
    assert long_len - short_len == 12
    for seed in range(200):
        short = make_random_track(np.random.default_rng([seed, 0]), short_len, spacing)
        long = make_random_track(np.random.default_rng([seed, 0]), long_len, spacing)
        # Identical except that a corner straddling the shorter track's end is
        # placed only in the longer one: the reach-dependent extension.
        head = short_len - (CORNER_WIDTH - 1)
        np.testing.assert_array_equal(short[:head], long[:head])
        tail_ok = (short[head:] == long[head:short_len]) | (short[head:] == 0.0)
        assert tail_ok.all()


@pytest.mark.parametrize('sigma,spacing', [(0.02, 40.0), (0.04, 80.0)])
def test_rays64_observation_contains_the_rays52_one_step_for_step(sigma, spacing):
    cfg52 = v8_config(speed_noise_sigma=sigma, mean_corner_spacing=spacing, num_rays=52)
    cfg64 = v8_config(speed_noise_sigma=sigma, mean_corner_spacing=spacing, num_rays=64)
    rng = np.random.default_rng(0)
    for episode_seed in range(20):
        e52, e64 = RacingTestbedEnv(cfg52), RacingTestbedEnv(cfg64)
        o52, _ = e52.reset(seed=0, options={'episode_seed': episode_seed})
        o64, _ = e64.reset(seed=0, options={'episode_seed': episode_seed})
        for _ in range(cfg52.max_episode_steps):
            np.testing.assert_array_equal(o64[:52], o52[:52])      # rays 1-52
            np.testing.assert_array_equal(o64[64:], o52[52:])      # texture phase
            a = int(rng.integers(0, 3))
            o52, r52, t52, tr52, _ = e52.step(a)
            o64, r64, t64, tr64, _ = e64.step(a)
            assert (r52, t52, tr52) == (r64, t64, tr64)
            if t52 or tr52:
                break


def _ov(sigma, spacing, rays):
    return dict(speed_noise_sigma=sigma, mean_corner_spacing=spacing, num_rays=rays)


def test_dominated_ceiling_is_the_max_over_nested_smaller_ray_configs():
    evaluated = [
        (_ov(0.02, 40.0, 52), dict(blind_k1=0.769, sighted_k1=0.959, r2_blind_k1=0.16)),
        (_ov(0.02, 40.0, 64), dict(blind_k1=0.746, sighted_k1=0.956, r2_blind_k1=0.07)),
    ]
    got = dominated_ceilings(evaluated)
    assert got[0] == dict(blind_k1=0.769, sighted_k1=0.959, r2_blind_k1=0.16)
    # Rays 64 inherits the larger rays-52 ceilings; its R^2 is NOT a ceiling.
    assert got[1] == dict(blind_k1=0.769, sighted_k1=0.959, r2_blind_k1=0.07)


def test_dominance_never_looks_up_the_ray_order_or_across_sigma_or_spacing():
    evaluated = [
        (_ov(0.02, 40.0, 52), dict(blind_k1=0.70)),
        (_ov(0.02, 40.0, 64), dict(blind_k1=0.80)),     # larger R: never feeds R=52
        (_ov(0.04, 40.0, 64), dict(blind_k1=0.60)),     # different sigma
        (_ov(0.02, 80.0, 64), dict(blind_k1=0.65)),     # different spacing
    ]
    got = dominated_ceilings(evaluated)
    assert [g['blind_k1'] for g in got] == [0.70, 0.80, 0.60, 0.65]


def test_dominance_uses_only_configs_that_evaluated_that_class():
    # Extra-phase classes exist only where they were evaluated.
    evaluated = [
        (_ov(0.04, 80.0, 52), dict(blind_k1=0.74)),
        (_ov(0.04, 80.0, 64), dict(blind_k1=0.72, ordered_k4=0.95,
                                    t5_inertia0_75_blind_k1=0.70)),
    ]
    got = dominated_ceilings(evaluated)
    assert got[1] == dict(blind_k1=0.74, ordered_k4=0.95, t5_inertia0_75_blind_k1=0.70)


def test_dominance_is_pure_and_accepts_json_round_tripped_overrides():
    evaluated = [(json.loads(json.dumps(_ov(0.02, 40.0, 52))), dict(blind_k1=0.8)),
                 (_ov(0.02, 40, 64), dict(blind_k1=0.7))]
    before = json.dumps(evaluated)
    got = dominated_ceilings(evaluated)
    assert json.dumps(evaluated) == before
    assert got[1]['blind_k1'] == 0.8
