import numpy as np

from benchmarks.envs import make_env
from benchmarks.vec import ListVecEnv, RunningMeanStd


def test_running_mean_std_matches_numpy():
    rms = RunningMeanStd((3,))
    rng = np.random.default_rng(0)
    data = rng.normal(2.0, 3.0, size=(1000, 3))
    for chunk in np.array_split(data, 7):
        rms.update(chunk)
    np.testing.assert_allclose(rms.mean, data.mean(0), rtol=1e-6)
    np.testing.assert_allclose(rms.var, data.var(0), rtol=1e-6)


def test_auto_reset_returns_the_new_episode_obs_and_keeps_the_final_obs():
    envs = [make_env('CartPole-v1', 'full', seed=s) for s in (0, 1)]
    ref = [make_env('CartPole-v1', 'full', seed=s) for s in (0, 1)]
    vec = ListVecEnv(envs, seed=10, normalize=False, gamma=0.99)
    obs = vec.reset()
    ref_obs = [e.reset(seed=10 + i)[0] for i, e in enumerate(ref)]
    np.testing.assert_array_equal(obs, np.stack(ref_obs))
    episode_count = 0
    reset_counter = [1, 1]
    for t in range(300):
        a = np.array([t % 2, (t // 3) % 2])
        obs, rew, te, tr, final_obs, eps = vec.step(a)
        for i, e in enumerate(ref):
            o, r, t_e, t_r, _ = e.step(int(a[i]))
            assert rew[i] == r and te[i] == t_e and tr[i] == t_r
            np.testing.assert_array_equal(final_obs[i], o)
            if t_e or t_r:
                o, _ = e.reset(seed=10 + i + 2 * reset_counter[i]); reset_counter[i] += 1
                episode_count += 1
            np.testing.assert_array_equal(obs[i], o)
    assert episode_count >= 4


def test_normalized_rewards_and_obs_are_clipped_and_raw_returns_reported():
    envs = [make_env('Acrobot-v1', 'full', seed=s) for s in range(4)]
    vec = ListVecEnv(envs, seed=0, normalize=True, gamma=0.99)
    vec.reset()
    raw_returns = []
    for _ in range(1200):
        obs, rew, *_, eps = vec.step(np.random.default_rng(0).integers(0, 3, 4))
        assert np.all(np.abs(obs) <= 10.0) and np.all(np.abs(rew) <= 10.0)
        raw_returns += [e['ret'] for e in eps]
    assert raw_returns and all(-500 <= r <= 0 for r in raw_returns)
