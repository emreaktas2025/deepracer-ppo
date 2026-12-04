"""
CartPole with its reward changed and nothing else.

CartPole pays 1 on every step, the step where the pole falls included. That is the
constant-reward case of analysis/reset_theory.py: at leak 1 every policy is worth the same.
Here every step pays `step_reward`, and the step where the pole falls pays `fall_penalty`
less. The cart, the pole, the observations and the 500-step time limit are CartPole-v1's.

Two things the theory says about these rewards at leak 1, where no episode ever ends as far
as the trainer can tell:

  - with any `fall_penalty` above 0, falling less often is better again;
  - adding a constant to every reward adds the same amount to every policy's value, so
    `step_reward` no longer matters: (1, p) and (0, p) are the same problem.

At leak 0 neither holds. `step_reward` = 1 with `fall_penalty` = 0 is CartPole-v1 itself.
"""
from __future__ import annotations

import gymnasium as gym
from gymnasium.envs.classic_control import CartPoleEnv

from benchmarks.envs import ENV_SPECS

ENV_ID = 'CartPoleRewards-v0'
TIME_LIMIT = 500


class StepAndFallReward(gym.Wrapper):
    def __init__(self, env: gym.Env, step_reward: float, fall_penalty: float):
        super().__init__(env)
        self.step_reward, self.fall_penalty = float(step_reward), float(fall_penalty)

    def step(self, action):
        obs, _, fell, truncated, info = self.env.step(action)
        return obs, self.step_reward - (self.fall_penalty if fell else 0.0), fell, truncated, info


def _make(step_reward: float = 1.0, fall_penalty: float = 0.0) -> gym.Env:
    return StepAndFallReward(CartPoleEnv(), step_reward, fall_penalty)


if ENV_ID not in gym.registry:
    gym.register(id=ENV_ID, entry_point=_make, max_episode_steps=TIME_LIMIT)


def cartpole_spec(step_reward: float, fall_penalty: float) -> dict:
    """A trainer spec for `benchmarks.train.train_benchmark(..., spec=...)`, with CartPole's
    published PPO settings."""
    return dict(id=ENV_ID, keep=None, kwargs=dict(step_reward=step_reward, fall_penalty=fall_penalty),
                zoo=dict(ENV_SPECS['CartPole-v1']['zoo']))
