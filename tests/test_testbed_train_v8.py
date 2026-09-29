import pytest

import testbed.train as train_mod
from testbed.env import TestbedConfig, required_length
from testbed.train import timeout_bootstrap, train


def _small_v8(**kw):
    base = dict(random_track=True, texture_period=4.0, ray_scale=0.1, reward='delta',
                cap_mode='timeout', max_episode_steps=40, num_rays=12, include_velocity=True)
    base.update(kw)
    base['length'] = required_length(base['max_episode_steps'], base['num_rays'])
    return TestbedConfig(**base)


def test_terminal_mode_never_bootstraps():
    assert timeout_bootstrap(1.0, False, True, 'terminal', 0.99, lambda: 100.0) == 1.0


def test_timeout_bootstraps_only_a_truncation_that_did_not_crash():
    assert timeout_bootstrap(1.0, False, True, 'timeout', 0.99, lambda: 100.0) == pytest.approx(100.0)
    assert timeout_bootstrap(1.0, True, False, 'timeout', 0.99, lambda: 100.0) == 1.0
    assert timeout_bootstrap(1.0, False, False, 'timeout', 0.99, lambda: 100.0) == 1.0


@pytest.mark.parametrize('policy', ['mlp', 'gru'])
def test_v8_run_records_distance_and_track_seed_and_bootstraps(policy, monkeypatch):
    calls = []
    real = train_mod.timeout_bootstrap

    def spy(reward, terminated, truncated, cap_mode, gamma, final_value):
        out = real(reward, terminated, truncated, cap_mode, gamma, final_value)
        if truncated and not terminated:
            calls.append(out - reward)
        return out

    monkeypatch.setattr(train_mod, 'timeout_bootstrap', spy)
    r = train(_small_v8(policy=policy), total_timesteps=512, seed=0, num_steps=128, minibatch_size=64)
    n = len(r.episode_lengths)
    assert n > 0 and len(r.episode_distances) == n and len(r.episode_track_seeds) == n
    assert all(isinstance(s, int) for s in r.episode_track_seeds)
    assert calls and all(c != 0.0 for c in calls)        # γ·V was added at every time-out


def test_unknown_cap_mode_is_rejected():
    with pytest.raises(ValueError):
        train(TestbedConfig(cap_mode='nope'), total_timesteps=128, seed=0, num_steps=64)
