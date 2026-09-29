"""SB3's default MlpPolicy for the benchmark tier: separate 64-64 tanh actor and critic."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from testbed.policy import initialize


def _mlp(inp: int, hidden: int, out: int, out_std: float) -> nn.Sequential:
    return nn.Sequential(
        initialize(nn.Linear(inp, hidden)), nn.Tanh(),
        initialize(nn.Linear(hidden, hidden)), nn.Tanh(),
        initialize(nn.Linear(hidden, out), std=out_std),
    )


class SeparateMLPActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64):
        super().__init__()
        self.actor = _mlp(obs_dim, hidden, n_actions, 0.01)
        self.critic = _mlp(obs_dim, hidden, 1, 1.0)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.actor(x)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x)

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor = None):
        dist = Categorical(logits=self.actor(x))
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(x)
