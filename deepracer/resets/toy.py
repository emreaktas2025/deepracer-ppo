"""
Sprint or cruise: the smallest problem in which the reset leak changes the best policy.

One state, two actions. Cruise pays 1 and the episode carries on. Sprint pays `sprint_reward`
and ends the episode. A time limit cuts cruising off. It is `analysis.reset_theory.
sprint_or_cruise` as a gymnasium environment, so the leak at which a trained agent switches
from cruising to sprinting can be compared with `sprint_threshold`.

With `sprint_reward` = 1 every step pays the same, which is the constant-reward case: cruising
is best for every leak below 1, and at leak 1 nothing is.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from benchmarks.envs import ENV_SPECS

ENV_ID = 'SprintOrCruise-v0'
CRUISE, SPRINT = 0, 1


class SprintOrCruise(gym.Env):
    def __init__(self, sprint_reward: float = 10.0):
        self.sprint_reward = float(sprint_reward)
        self.observation_space = spaces.Box(0.0, 1.0, (1,), np.float32)
        self.action_space = spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.ones(1, np.float32), {}

    def step(self, action):
        sprint = int(action) == SPRINT
        return np.ones(1, np.float32), (self.sprint_reward if sprint else 1.0), sprint, False, {}


if ENV_ID not in gym.registry:
    gym.register(id=ENV_ID, entry_point=SprintOrCruise)


def toy_spec(sprint_reward: float, horizon: int = 200, n_timesteps: int = 30_000) -> dict:
    """A trainer spec for `benchmarks.train.train_benchmark(..., spec=...)`. The PPO settings
    are the CartPole ones, so the discount is 0.98."""
    return dict(id=ENV_ID, keep=None, kwargs=dict(sprint_reward=sprint_reward, max_episode_steps=horizon),
                zoo={**ENV_SPECS['CartPole-v1']['zoo'], 'n_timesteps': n_timesteps})
