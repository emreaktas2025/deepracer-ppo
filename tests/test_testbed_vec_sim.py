import numpy as np
import pytest

from testbed.env import RacingTestbedEnv, TestbedConfig, required_length
from testbed.vec_sim import VecTestbed


def _v8(**kw):
    base = dict(random_track=True, texture_period=4.0, ray_scale=0.1, reward='delta',
                cap_mode='timeout', max_episode_steps=120, num_rays=12, mean_corner_spacing=40.0)
    base.update(kw)
    base['length'] = required_length(base['max_episode_steps'], base['num_rays'])
    return TestbedConfig(**base)


@pytest.mark.parametrize('reward_scale', [1.0, 0.01])
@pytest.mark.parametrize('sigma', [0.0, 0.02])
@pytest.mark.parametrize('k,mode,vel', [(1, 'ordered', False), (4, 'ordered', False),
                                        (4, 'repeated', False), (1, 'ordered', True)])
def test_vec_matches_the_gym_env_step_for_step(sigma, k, mode, vel, reward_scale):
    seeds = [101, 102, 103, 104]
    cfg = _v8(speed_noise_sigma=sigma, num_frames=k, stack_mode=mode, include_velocity=vel,
              reward_scale=reward_scale)
    vec = VecTestbed(cfg, 4, iter(seeds), num_frames=k, stack_mode=mode,
                     include_velocity=vel, auto_reset=False)
    envs = [RacingTestbedEnv(cfg) for _ in seeds]
    obs_env = [e.reset(seed=0, options={'episode_seed': s})[0] for e, s in zip(envs, seeds)]
    actions = np.random.default_rng(0).integers(0, 3, size=(cfg.max_episode_steps, 4))
    np.testing.assert_array_equal(vec.observe(), np.stack(obs_env))
    alive = [True] * 4
    for t in range(cfg.max_episode_steps):
        obs, rew, crashed, trunc, final_obs, eps = vec.step(actions[t])
        for i, env in enumerate(envs):
            if not alive[i]:
                continue
            o, r, te, tr, info = env.step(int(actions[t, i]))
            assert r == rew[i] and te == crashed[i] and tr == trunc[i]
            np.testing.assert_array_equal(o, final_obs[i])
            if te or tr:
                alive[i] = False
                ep = [e for e in eps if e['seed'] == seeds[i]][0]
                assert ep['distance'] == info['episode']['distance']
        if not any(alive):
            break
    assert not any(alive)


def test_shuffled_observation_is_a_permutation_of_the_ordered_frames():
    cfg = _v8()
    rng = np.random.default_rng(0)
    vec = VecTestbed(cfg, 8, iter(range(8)), num_frames=4, stack_mode='shuffled', rng=rng)
    for _ in range(10):
        vec.step(np.full(8, 1))
    shuffled = vec.observe().reshape(8, 4, -1)
    ordered = vec.frames
    for i in range(8):
        assert sorted(map(tuple, shuffled[i])) == sorted(map(tuple, ordered[i]))


def test_auto_reset_draws_fresh_seeds_and_reports_episodes():
    cfg = _v8(max_episode_steps=20)
    vec = VecTestbed(cfg, 2, iter(range(10)), auto_reset=True)
    seen = []
    all_eps = []
    for _ in range(45):
        *_, eps = vec.step(np.zeros(2, dtype=int))
        seen += [e['seed'] for e in eps]
        all_eps += eps
    assert seen[:4] == [0, 1, 2, 3]
    assert len(all_eps) > 0 and all(e['steps'] == 20 for e in all_eps)


@pytest.mark.parametrize('sigma', [0.0, 0.02])
@pytest.mark.parametrize('k', [1, 4])
def test_auto_reset_matches_the_gym_env_step_for_step(sigma, k):
    n_envs = 3
    max_steps = 40
    cfg = _v8(speed_noise_sigma=sigma, num_frames=k, stack_mode='ordered',
              max_episode_steps=max_steps, mean_corner_spacing=6.0)
    seed_pool = range(2000, 2000 + 400)
    vec = VecTestbed(cfg, n_envs, iter(seed_pool), num_frames=k, stack_mode='ordered',
                     auto_reset=True)
    seed_iter = iter(seed_pool)
    current_seed = [next(seed_iter) for _ in range(n_envs)]
    envs = [RacingTestbedEnv(cfg) for _ in range(n_envs)]
    obs_env = [e.reset(seed=0, options={'episode_seed': s})[0]
               for e, s in zip(envs, current_seed)]
    np.testing.assert_array_equal(vec.observe(), np.stack(obs_env))

    actions_rng = np.random.default_rng(7)
    n_steps = 150
    episode_counts = [0] * n_envs
    saw_crash = saw_cap = False

    for t in range(n_steps):
        actions = actions_rng.integers(0, 3, size=n_envs)
        obs, rew, crashed, trunc, final_obs, eps = vec.step(actions)
        saw_crash = saw_crash or bool(np.any(crashed))
        saw_cap = saw_cap or bool(np.any(trunc))

        expected_obs = [None] * n_envs
        done_idxs = []
        done_records = {}
        for i, env in enumerate(envs):
            o, r, te, tr, info = env.step(int(actions[i]))
            assert r == rew[i] and te == crashed[i] and tr == trunc[i]
            np.testing.assert_array_equal(o, final_obs[i])
            if te or tr:
                done_idxs.append(i)
                done_records[i] = (info, te, current_seed[i])
                episode_counts[i] += 1
                new_seed = next(seed_iter)
                new_obs, _ = env.reset(options={'episode_seed': new_seed})
                expected_obs[i] = new_obs
                current_seed[i] = new_seed
            else:
                expected_obs[i] = o
            assert vec.v[i] == env._speed
        np.testing.assert_array_equal(obs, np.stack(expected_obs))

        # VecTestbed draws replacement seeds for envs that finish within the
        # same step in increasing index order (np.nonzero returns ascending
        # indices), so `eps` lines up positionally with `done_idxs`.
        assert len(eps) == len(done_idxs)
        for idx, ep in zip(done_idxs, eps):
            info, te, seed_before_reset = done_records[idx]
            assert ep['distance'] == info['episode']['distance']
            assert ep['steps'] == info['episode']['l']
            assert ep['crashed'] == te
            assert ep['seed'] == seed_before_reset

    assert all(c >= 2 for c in episode_counts)
    assert saw_crash and saw_cap


def test_vec_requires_random_tracks():
    with pytest.raises(ValueError):
        VecTestbed(TestbedConfig(), 2, iter(range(2)))


@pytest.mark.parametrize('reward_scale', [0.0, -1.0])
def test_vec_requires_a_positive_reward_scale(reward_scale):
    with pytest.raises(ValueError):
        VecTestbed(_v8(reward_scale=reward_scale), 2, iter(range(2)))


@pytest.mark.parametrize('inertia', [-0.1, 1.0, 1.5])
def test_vec_rejects_inertia_outside_the_unit_interval(inertia):
    # Matches dynamics.step_speed, which the gym env calls on every step.
    with pytest.raises(ValueError, match='inertia'):
        VecTestbed(_v8(inertia=inertia), 2, iter(range(2)))
