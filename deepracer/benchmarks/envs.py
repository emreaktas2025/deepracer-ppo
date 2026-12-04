"""
Standard benchmarks with velocity removed (Revision 8 spec §5, §0.6).

Masks follow gymnasium's documented observation layouts:
  CartPole-v1     [x, x_dot, theta, theta_dot]                       keep x, theta
  Acrobot-v1      [cos t1, sin t1, cos t2, sin t2, t1_dot, t2_dot]   keep the four angles
  LunarLander-v3  [x, y, vx, vy, angle, ang_vel, leg1, leg2]         keep x, y, angle, legs
The zoo hyperparameters are verbatim from rl-baselines3-zoo hyperparams/ppo.yml
(master, 2026-09-29). Unlisted fields take stable-baselines3 defaults.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.framestack import StackBuffer

_SB3 = dict(learning_rate=3e-4, lr_linear=False, batch_size=64, clip_range=0.2, clip_linear=False,
            normalize=False, vf_coef=0.5, max_grad_norm=0.5, hidden=64)

ENV_SPECS: dict[str, dict] = {
    'CartPole-v1': dict(id='CartPole-v1', keep=[0, 2], zoo_score=500.000, zoo={
        **_SB3, 'n_envs': 8, 'n_timesteps': 100_000, 'n_steps': 32, 'batch_size': 256,
        'gae_lambda': 0.8, 'gamma': 0.98, 'n_epochs': 20, 'ent_coef': 0.0,
        'learning_rate': 0.001, 'lr_linear': True, 'clip_range': 0.2, 'clip_linear': True}),
    'Acrobot-v1': dict(id='Acrobot-v1', keep=[0, 1, 2, 3], zoo_score=-73.506, zoo={
        **_SB3, 'normalize': True, 'n_envs': 16, 'n_timesteps': 1_000_000, 'n_steps': 256,
        'gae_lambda': 0.94, 'gamma': 0.99, 'n_epochs': 4, 'ent_coef': 0.0}),
    'LunarLander-v3': dict(id='LunarLander-v3', keep=[0, 1, 4, 6, 7], zoo_score=242.119, zoo={
        **_SB3, 'n_envs': 16, 'n_timesteps': 1_000_000, 'n_steps': 1024, 'batch_size': 64,
        'gae_lambda': 0.98, 'gamma': 0.999, 'n_epochs': 4, 'ent_coef': 0.01}),
}

ARMS: dict[str, dict] = {
    'full': dict(mask=False, num_frames=1, stack_mode='ordered', policy='mlp'),
    'masked_k1': dict(mask=True, num_frames=1, stack_mode='ordered', policy='mlp'),
    'masked_k2': dict(mask=True, num_frames=2, stack_mode='ordered', policy='mlp'),
    'masked_k4': dict(mask=True, num_frames=4, stack_mode='ordered', policy='mlp'),
    'masked_k4_repeated': dict(mask=True, num_frames=4, stack_mode='repeated', policy='mlp'),
    'masked_k4_shuffled': dict(mask=True, num_frames=4, stack_mode='shuffled', policy='mlp'),
    'masked_gru': dict(mask=True, num_frames=1, stack_mode='ordered', policy='gru'),
}


def gate_threshold(name: str) -> float:
    s = ENV_SPECS[name]['zoo_score']
    return s - 0.10 * abs(s)


class FrameWrapper(gym.Wrapper):
    """Keep the declared components (or all), then stack `num_frames` of them."""

    def __init__(self, env: gym.Env, keep, num_frames: int, stack_mode: str, rng):
        super().__init__(env)
        self.keep = None if keep is None else np.asarray(keep)
        dim = env.observation_space.shape[0] if keep is None else len(keep)
        self.stack = StackBuffer(per_frame_dim=dim, num_frames=num_frames, mode=stack_mode, rng=rng)
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.stack.stacked_dim,), np.float32)

    def _frame(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        return obs if self.keep is None else obs[self.keep]

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        return self.stack.reset(self._frame(obs)), info

    def step(self, action):
        obs, r, te, tr, info = self.env.step(action)
        return self.stack.step(self._frame(obs)), r, te, tr, info


def make_env(name: str, arm: str, seed: int, spec: dict | None = None) -> gym.Env:
    """`spec` replaces the `ENV_SPECS[name]` entry; its optional 'kwargs' go to `gym.make`."""
    spec, a = (ENV_SPECS[name] if spec is None else spec), ARMS[arm]
    env = gym.make(spec['id'], **spec.get('kwargs', {}))
    env.action_space.seed(seed)
    return FrameWrapper(env, spec['keep'] if a['mask'] else None, a['num_frames'], a['stack_mode'],
                        np.random.default_rng(seed))
