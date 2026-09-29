import numpy as np
import pytest
import torch

from testbed.ceiling import (CLASSES, SMOKE_OPTIMIZER, evaluate_class_policy, knn_r2,
                             speed_decoding_r2, train_class_policy)
from testbed.env import TestbedConfig, required_length
from testbed.reference import reference_distances


def _v8(**kw):
    base = dict(random_track=True, texture_period=4.0, ray_scale=0.1, reward='delta',
                cap_mode='timeout', max_episode_steps=100, num_rays=12, mean_corner_spacing=40.0)
    base.update(kw)
    base['length'] = required_length(base['max_episode_steps'], base['num_rays'])
    return TestbedConfig(**base)


def test_class_table_matches_the_spec():
    assert set(CLASSES) == {'blind_k1', 'repeated_k4', 'shuffled_k4', 'ordered_k2',
                            'ordered_k3', 'ordered_k4', 'sighted_k1'}
    assert CLASSES['repeated_k4'] == dict(num_frames=4, stack_mode='repeated', include_velocity=False)
    assert CLASSES['sighted_k1']['include_velocity'] is True


def test_knn_r2_is_near_one_for_a_function_and_near_zero_for_noise():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 3))
    assert knn_r2(X, X[:, 0], rng=rng) > 0.9
    assert abs(knn_r2(X, rng.normal(size=2000), rng=rng)) < 0.2     # kNN on noise sits near -1/k


@pytest.mark.parametrize('cls', ['blind_k1', 'shuffled_k4', 'sighted_k1'])
def test_smoke_training_and_evaluation_run_for_each_class(cls):
    torch.set_num_threads(1)
    cfg = _v8()
    agent = train_class_policy(cfg, cls, SMOKE_OPTIMIZER, seed=0)
    d_greedy = evaluate_class_policy(cfg, cls, agent, list(range(900, 916)), greedy=True)
    assert d_greedy.shape == (16,) and np.all(d_greedy >= 0)
    np.testing.assert_array_equal(
        d_greedy, evaluate_class_policy(cfg, cls, agent, list(range(900, 916)), greedy=True))


def test_blind_speed_decoding_is_weaker_than_sighted():
    torch.set_num_threads(1)
    cfg = _v8(speed_noise_sigma=0.02)
    blind = train_class_policy(cfg, 'blind_k1', SMOKE_OPTIMIZER, seed=0)
    sighted = train_class_policy(cfg, 'sighted_k1', SMOKE_OPTIMIZER, seed=0)
    seeds = list(range(700, 764))
    assert speed_decoding_r2(cfg, 'blind_k1', blind, seeds) < speed_decoding_r2(cfg, 'sighted_k1', sighted, seeds)


def test_reward_scale_of_cfg_does_not_change_the_optimiser_effective_scale():
    # opt.reward_scale is the effective scale x raw cells, regardless of
    # cfg.reward_scale -- train_class_policy divides it out. This round trip
    # is bit-exact only for cfg.reward_scale in {1.0, opt.reward_scale}
    # (ceiling.py module docstring); this test covers exactly those two
    # values -- SMOKE_OPTIMIZER.reward_scale is 0.01 -- and asserts
    # bit-identical parameters, not just closeness.
    torch.set_num_threads(1)
    raw = _v8(reward_scale=1.0)
    prescaled = _v8(reward_scale=0.01)
    agent_raw = train_class_policy(raw, 'blind_k1', SMOKE_OPTIMIZER, seed=0)
    agent_prescaled = train_class_policy(prescaled, 'blind_k1', SMOKE_OPTIMIZER, seed=0)
    sd_raw, sd_prescaled = agent_raw.state_dict(), agent_prescaled.state_dict()
    assert set(sd_raw) == set(sd_prescaled)
    for key in sd_raw:
        assert torch.equal(sd_raw[key], sd_prescaled[key]), key


def test_train_class_policy_requires_timeout_cap_mode():
    with pytest.raises(ValueError):
        train_class_policy(_v8(cap_mode='terminal'), 'blind_k1', SMOKE_OPTIMIZER, seed=0)


@pytest.mark.slow
def test_optimiser_learns_the_sighted_class_on_an_easy_track():
    # Review Focus 3: the optimiser must be able to find a good policy where one exists.
    # num_rays=52 keeps the ray horizon (>48 cells) past the ~48-cell braking distance,
    # so the information ceiling here is not the bottleneck (fix round 1).
    from dataclasses import replace
    from testbed.ceiling import OptimizerConfig
    torch.set_num_threads(4)
    cfg = _v8(max_episode_steps=200, mean_corner_spacing=80.0, num_rays=52)
    opt = replace(OptimizerConfig(), total_steps=10_000_000)
    agent = train_class_policy(cfg, 'sighted_k1', opt, seed=0)
    seeds = list(range(800, 864))
    d = evaluate_class_policy(cfg, 'sighted_k1', agent, seeds, greedy=True)
    ratio = np.mean(d / reference_distances(cfg, seeds))
    print(f'ratio={ratio}')
    assert ratio > 0.85, f'ratio={ratio}'
