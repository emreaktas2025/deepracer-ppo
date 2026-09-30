"""
Vectorised Revision 8 testbed for the ceiling gate (spec §4.2).

Runs B episodes of RacingTestbedEnv's random-track dynamics in NumPy arrays.
Tracks, noise, reward, crash rule and observation layout are identical to the
gym env, step for step (tests/test_testbed_vec_sim.py). The ceilings computed
on this simulator therefore describe the same MDP PPO trains on.

Scope: Revision 8 pairs random tracks with the 'delta' reward form
exclusively (env.py commit history), so this simulator implements only that
reward. `absolute`/`ratio` are gym-env-only and rejected here.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

from src.framestack import STACK_MODES
from testbed.dynamics import G, SPEED_TIERS
from testbed.env import TestbedConfig
from testbed.observation import observation_dim
from testbed.track import make_random_track


class VecTestbed:
    def __init__(self, cfg: TestbedConfig, n_envs: int, seeds: Iterable[int],
                 num_frames: int = 1, stack_mode: str = 'ordered',
                 include_velocity: bool = False, auto_reset: bool = True,
                 rng: np.random.Generator | None = None):
        if not cfg.random_track:
            raise ValueError('VecTestbed models Revision 8 random tracks only')
        if cfg.reward != 'delta':
            raise ValueError(f"VecTestbed only implements reward='delta', got {cfg.reward!r}")
        if cfg.reward_scale <= 0:
            raise ValueError(f'reward_scale must be > 0, got {cfg.reward_scale}')
        if not 0.0 <= cfg.inertia < 1.0:          # as dynamics.step_speed, which the gym env calls
            raise ValueError(f'inertia must be in [0, 1), got {cfg.inertia}')
        if stack_mode not in STACK_MODES:
            raise ValueError(f'stack_mode must be one of {STACK_MODES}, got {stack_mode!r}')
        self.cfg, self.B, self.K, self.mode = cfg, n_envs, num_frames, stack_mode
        self.include_velocity, self.auto_reset = include_velocity, auto_reset
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self._seeds = iter(seeds)
        self.L, self.T = cfg.length, cfg.max_episode_steps
        self.tiers = np.asarray(SPEED_TIERS, dtype=np.float64)
        self.alpha = (1.0 - cfg.inertia) * 1.0
        self.D = observation_dim(include_velocity, cfg.num_rays, cfg.texture_period is not None)
        self.obs_dim = self.K * self.D
        self._rows = np.arange(n_envs)
        self.tracks = np.zeros((n_envs, self.L))
        self.limits = np.full((n_envs, self.L), np.inf)
        self.noise = np.zeros((n_envs, self.T))
        self.x = np.zeros(n_envs); self.v = np.zeros(n_envs); self.dist = np.zeros(n_envs)
        self.t = np.zeros(n_envs, dtype=np.int64); self.seed = np.zeros(n_envs, dtype=np.int64)
        self.active = np.ones(n_envs, dtype=bool)
        self.frames = np.zeros((n_envs, self.K, self.D))
        for i in range(n_envs):
            self._start_episode(i)

    def _start_episode(self, i: int) -> None:
        cfg = self.cfg
        s = int(next(self._seeds))
        track = make_random_track(np.random.default_rng([s, 0]), length=self.L,
                                  mean_spacing=cfg.mean_corner_spacing,
                                  limit_range=tuple(cfg.limit_range),
                                  first_severe_corner_at=cfg.first_severe_corner_at, mu=cfg.mu)
        self.tracks[i] = track
        safe_c = np.where(track > 0, track, 1.0)
        self.limits[i] = np.where(track > 0, np.sqrt(cfg.mu * G / safe_c), np.inf)
        self.noise[i] = (np.random.default_rng([s, 1]).normal(0.0, cfg.speed_noise_sigma, size=self.T)
                         if cfg.speed_noise_sigma > 0 else 0.0)
        self.x[i] = self.v[i] = self.dist[i] = 0.0
        self.t[i] = 0; self.seed[i] = s; self.active[i] = True
        self.frames[i] = self._features(np.array([i]))[0]

    def _features(self, idx: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        pos = self.x[idx].astype(np.int64)
        cells = pos[:, None] + 1 + np.arange(cfg.num_rays)
        valid = cells < self.L
        rays = np.where(valid, self.tracks[idx[:, None], np.minimum(cells, self.L - 1)], 0.0)
        parts = [rays * cfg.ray_scale if cfg.ray_scale != 1.0 else rays]
        if cfg.texture_period is not None:
            angle = 2.0 * np.pi * self.x[idx] / cfg.texture_period
            parts += [np.sin(angle)[:, None], np.cos(angle)[:, None]]
        if self.include_velocity:
            parts.append(self.v[idx][:, None])
        return np.concatenate(parts, axis=1).astype(np.float32).astype(np.float64)

    def observe(self) -> np.ndarray:
        f = self.frames
        if self.mode == 'repeated':
            f = np.repeat(f[:, -1:, :], self.K, axis=1)
        elif self.mode == 'shuffled':
            order = np.argsort(self.rng.random((self.B, self.K)), axis=1)
            f = np.take_along_axis(f, order[:, :, None], axis=1)
        return f.reshape(self.B, self.obs_dim).astype(np.float32)

    def step(self, actions):
        a = np.asarray(actions, dtype=np.int64)
        act, rows = self.active, self._rows
        v_new = np.maximum(0.0, self.v + self.alpha * (self.tiers[a] - self.v))
        if self.cfg.speed_noise_sigma > 0:
            v_new = np.maximum(0.0, v_new + self.noise[rows, np.minimum(self.t, self.T - 1)])
        x_new = np.minimum(self.x + v_new, self.L - 1)
        crashed = act & (v_new > self.limits[rows, x_new.astype(np.int64)])
        moved = np.where(act & ~crashed, x_new - self.x, 0.0)
        reward = moved * self.cfg.reward_scale     # cfg.reward == 'delta' is enforced in __init__; dist stays raw
        self.v = np.where(act, v_new, self.v)
        self.x = np.where(act, x_new, self.x)
        self.dist += moved
        self.t = np.where(act, self.t + 1, self.t)
        reached_end = self.x >= self.L - 1
        truncated = act & ~crashed & ((self.t >= self.T) | reached_end)
        idx = np.nonzero(act)[0]
        if idx.size:
            self.frames[idx, :-1] = self.frames[idx, 1:]
            self.frames[idx, -1] = self._features(idx)
        final_obs = self.observe()
        done = crashed | truncated
        episodes = [dict(distance=float(self.dist[i]), crashed=bool(crashed[i]),
                         seed=int(self.seed[i]), steps=int(self.t[i])) for i in np.nonzero(done)[0]]
        for i in np.nonzero(done)[0]:
            if self.auto_reset:
                self._start_episode(int(i))
            else:
                self.active[i] = False
        return self.observe(), reward, crashed, truncated, final_obs, episodes
