"""
MLP actor-critic for the testbed.

Exposes exactly the interface src/ppo_core.py consumes, and the same four
methods as src/agents.py PPOAgent, so both tiers drive one PPO implementation.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def initialize(layer: nn.Module, bias_const: float = 0.01, std: float = np.sqrt(2)) -> nn.Module:
    """Orthogonal init — the PPO convention: sqrt(2) **std** gain in the trunk, 0.01 **std** on the
    policy head so the initial action distribution is near-uniform, 1.0 **std** on the value
    head. Defined here rather than imported from src.transforms, which pulls in
    deepracer_gym and would couple the testbed tier to the simulator package."""
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class MLPActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 256):
        super().__init__()
        self.trunk = nn.Sequential(
            initialize(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
        )
        self.actor = nn.Sequential(
            initialize(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            initialize(nn.Linear(hidden, n_actions), std=0.01),
        )
        self.critic = nn.Sequential(
            initialize(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            initialize(nn.Linear(hidden, 1), std=1.0),
        )

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return self.trunk(x)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(self._encode(x))

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor = None):
        latent = self._encode(x)
        dist = Categorical(logits=self.actor(latent))
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(latent)

    def get_action(self, x: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            dist = Categorical(logits=self.actor(self._encode(x)))
            return dist.sample().cpu().numpy()
