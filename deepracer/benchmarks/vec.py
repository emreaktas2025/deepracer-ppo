"""
A minimal vector of gymnasium envs for the benchmark tier (Revision 8 spec §5).

Manual auto-reset, so the pre-reset final observation of a time-out is
available for bootstrapping. gymnasium 1.x's SyncVectorEnv defers resets to
the following step, which breaks PPO's done bookkeeping. Env i's k-th
episode is reset with seed = seed + i + n_envs * k.
Optional VecNormalize-style running normalisation (the zoo's
`normalize: true`): observations standardised and clipped to +-10, rewards
divided by the running std of the discounted return and clipped to +-10.
Episode returns are reported RAW.
"""
from __future__ import annotations

import numpy as np

CLIP = 10.0
EPS = 1e-8


class RunningMeanStd:
    def __init__(self, shape):
        self.mean = np.zeros(shape, np.float64)
        self.var = np.ones(shape, np.float64)
        self.count = 1e-4

    def update(self, x) -> None:
        x = np.asarray(x, np.float64)
        b_mean, b_var, b_n = x.mean(0), x.var(0), x.shape[0]
        delta, tot = b_mean - self.mean, self.count + b_n
        self.mean = self.mean + delta * b_n / tot
        m2 = self.var * self.count + b_var * b_n + delta ** 2 * self.count * b_n / tot
        self.var, self.count = m2 / tot, tot


class ListVecEnv:
    def __init__(self, envs, seed: int, normalize: bool, gamma: float):
        self.envs, self.B, self.seed = envs, len(envs), seed
        self.normalize, self.gamma = normalize, gamma
        self.resets = [0] * self.B
        self.obs_rms = RunningMeanStd(envs[0].observation_space.shape)
        self.ret_rms = RunningMeanStd(())
        self.disc_ret = np.zeros(self.B)
        self.ep_ret = np.zeros(self.B); self.ep_len = np.zeros(self.B, dtype=np.int64)

    def _reset_one(self, i):
        o, _ = self.envs[i].reset(seed=self.seed + i + self.B * self.resets[i])
        self.resets[i] += 1
        return np.asarray(o, np.float32)

    def _norm_obs(self, raw):
        if not self.normalize:
            return raw.astype(np.float32)
        return np.clip((raw - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + EPS), -CLIP, CLIP).astype(np.float32)

    def reset(self):
        raw = np.stack([self._reset_one(i) for i in range(self.B)])
        if self.normalize:
            self.obs_rms.update(raw)
        return self._norm_obs(raw)

    def step(self, actions):
        raw_final, rew, te, tr, eps = [], np.zeros(self.B), np.zeros(self.B, bool), np.zeros(self.B, bool), []
        raw_next = []
        for i, env in enumerate(self.envs):
            o, r, t_e, t_r, _ = env.step(int(actions[i]))
            o = np.asarray(o, np.float32)
            raw_final.append(o); rew[i], te[i], tr[i] = r, t_e, t_r
            self.ep_ret[i] += r; self.ep_len[i] += 1
            if t_e or t_r:
                eps.append(dict(ret=float(self.ep_ret[i]), length=int(self.ep_len[i])))
                self.ep_ret[i] = 0.0; self.ep_len[i] = 0
                o = self._reset_one(i)
            raw_next.append(o)
        raw_final, raw_next = np.stack(raw_final), np.stack(raw_next)
        if self.normalize:
            self.obs_rms.update(raw_final)
            self.disc_ret = self.disc_ret * self.gamma + rew
            self.ret_rms.update(self.disc_ret)
            out_rew = np.clip(rew / np.sqrt(self.ret_rms.var + EPS), -CLIP, CLIP)
            self.disc_ret[te | tr] = 0.0
        else:
            out_rew = rew
        return (self._norm_obs(raw_next), out_rew, te, tr, self._norm_obs(raw_final), eps)
