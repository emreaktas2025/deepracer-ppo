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


# Final fix wave (minor): bootstrap only when the episode hit the step cap.
# Reaching the end of the track is a true terminal (a finish), never a time-out.

def _finishable(**kw):
    # Fixed track, inertia 0: the slowest tier (0.5) never crashes (limit 0.99)
    # and covers the 20-cell track in 38 steps, well inside the cap.
    base = dict(length=20, first_corner_at=15, inertia=0.0, cap_mode='timeout',
                max_episode_steps=400)
    base.update(kw)
    return TestbedConfig(**base)


def _run_slow(env):
    env.reset(seed=0)
    while True:
        _, _, te, tr, info = env.step(0)
        if te or tr:
            return te, tr, info


def test_env_flags_capped_only_on_the_step_cap():
    from testbed.env import RacingTestbedEnv
    te, tr, info = _run_slow(RacingTestbedEnv(_finishable()))
    assert tr and not te and info['episode']['finished'] and info['capped'] is False
    te, tr, info = _run_slow(RacingTestbedEnv(_finishable(max_episode_steps=5)))
    assert tr and not te and not info['episode']['finished'] and info['capped'] is True
    # End reached on exactly the cap step: still a finish, not a time-out.
    te, tr, info = _run_slow(RacingTestbedEnv(_finishable(max_episode_steps=38)))
    assert tr and info['episode']['finished'] and info['capped'] is False


def test_env_reports_capped_false_on_ordinary_steps():
    from testbed.env import RacingTestbedEnv
    env = RacingTestbedEnv(_finishable())
    env.reset(seed=0)
    assert env.step(0)[4]['capped'] is False


@pytest.mark.parametrize('policy', ['mlp', 'gru'])
def test_reaching_the_end_never_bootstraps(policy, monkeypatch):
    fired = []
    real = train_mod.timeout_bootstrap

    def spy(reward, terminated, capped, cap_mode, gamma, final_value):
        out = real(reward, terminated, capped, cap_mode, gamma, final_value)
        if out != reward:
            fired.append(out - reward)
        return out

    monkeypatch.setattr(train_mod, 'timeout_bootstrap', spy)
    r = train(_finishable(policy=policy), total_timesteps=512, seed=0, num_steps=128,
              minibatch_size=64)
    assert any(r.episode_finished)                  # episodes did reach the end ...
    assert not any(r.episode_lengths[i] >= 400 for i in range(len(r.episode_lengths)))
    assert fired == []                              # ... and none of them bootstrapped
