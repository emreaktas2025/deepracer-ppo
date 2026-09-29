import numpy as np
import pytest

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
    episodes = []
    for _ in range(1200):
        obs, rew, *_, eps = vec.step(np.random.default_rng(0).integers(0, 3, 4))
        assert np.all(np.abs(obs) <= 10.0) and np.all(np.abs(rew) <= 10.0)
        raw_returns += [e['ret'] for e in eps]
        episodes += eps
    assert raw_returns and all(-500 <= r <= 0 for r in raw_returns)
    # The action sequence is constant across steps (same rng seed drawn fresh every call),
    # so every Acrobot episode runs the full 500-step time-out without reaching the goal.
    # Asserting the exact raw return/length pins episode stats to the RAW (pre-normalisation)
    # reward stream -- a bug that accumulated normalised rewards into `ep_ret` would not be
    # caught by the loose bound check alone.
    assert episodes
    for e in episodes:
        assert e['ret'] == -500.0
        assert e['length'] == 500


def test_matches_sb3_vecnormalize():
    vn_mod = pytest.importorskip('stable_baselines3.common.vec_env')
    VecEnv, VecNormalize = vn_mod.VecEnv, vn_mod.VecNormalize

    B, T = 4, 2000
    rng = np.random.default_rng(1)
    n_act = make_env('Acrobot-v1', 'full', 0).action_space.n
    acts = rng.integers(0, n_act, (T, B))

    raw = ListVecEnv([make_env('Acrobot-v1', 'full', s) for s in range(B)], seed=0,
                      normalize=False, gamma=0.99)
    o0 = raw.reset()
    stream = [raw.step(acts[t]) for t in range(T)]

    class Stub(VecEnv):
        def __init__(s):
            e = make_env('Acrobot-v1', 'full', 0)
            super().__init__(B, e.observation_space, e.action_space)
            s.t = 0

        def reset(s):
            return o0.copy()

        def step_async(s, a):
            pass

        def step_wait(s):
            obs, r, te, tr, fin, _ = stream[s.t]
            s.t += 1
            d = te | tr
            infos = [
                dict(terminal_observation=fin[i].copy(),
                     **({'TimeLimit.truncated': True} if tr[i] and not te[i] else {}))
                if d[i] else {}
                for i in range(B)
            ]
            return obs.copy(), r.astype(np.float32), d, infos

        def close(s):
            pass

        def get_attr(s, *a, **k):
            return [None] * B

        def set_attr(s, *a, **k):
            pass

        def env_method(s, *a, **k):
            return [None] * B

        def env_is_wrapped(s, *a, **k):
            return [False] * B

    vn = VecNormalize(Stub(), norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=10.0,
                       gamma=0.99, epsilon=1e-8)
    ours = ListVecEnv([make_env('Acrobot-v1', 'full', s) for s in range(B)], seed=0,
                       normalize=True, gamma=0.99)
    a0, b0 = vn.reset(), ours.reset()
    np.testing.assert_allclose(a0, b0, atol=1e-5)
    for t in range(T):
        ob, r, d, inf = vn.step(acts[t])
        o2, r2, te, tr, fin, eps = ours.step(acts[t])
        np.testing.assert_allclose(ob, o2, atol=1e-5)
        np.testing.assert_allclose(r, r2, atol=1e-5)
        for i in np.flatnonzero(d):
            np.testing.assert_allclose(inf[i]['terminal_observation'], fin[i], atol=1e-5)
