"""
Recurrent actor-critic for T3's third route to recovering velocity (study
design §5.1): "GRU at k=1".

The other two T3 routes make velocity recoverable either explicitly (append
speed to the observation) or via a *bounded* window (k=4 frame stacking,
concatenated). A GRU at k=1 is architecturally different from both: the raw
per-step observation is never stacked (`num_frames=1`), and the network's own
hidden state -- carried forward every environment step for the life of the
episode, not just across a fixed window -- is what would have to encode
velocity as an implicit finite difference. If shuffled k=4 stacking (the
capacity control) fails to escape while this does, capacity-with-order-intact
is what mattered, not raw capacity -- excluding H_capacity the same way the
other two routes do, but through unbounded rather than bounded memory.

Training implication (see testbed/train.py `_train_gru`): `src/ppo_core.py`'s
shared `ppo_update` assumes a stateless `agent.get_action_and_value(obs,
action)` and trains on randomly-shuffled minibatches, which would sever the
GRU's hidden-state chain. Rather than weaken that shared, DeepRacer-facing
module to accommodate a testbed-only architecture, this module is driven by a
separate, segment-aware update in `train.py` that keeps `ppo_core.py`
untouched and still implements the identical clipped-PPO objective.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from testbed.policy import initialize


class GRUActorCritic(nn.Module):
    """
    Same trunk/actor/critic shapes as `testbed.policy.MLPActorCritic`, with a
    single-layer GRU inserted between the encoder and the two heads so the
    latent handed to the heads is a function of the whole episode's history,
    not just the current frame.
    """

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 256):
        super().__init__()
        self.hidden_dim = hidden
        self.encoder = nn.Sequential(
            initialize(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
        )
        self.gru = nn.GRU(input_size=hidden, hidden_size=hidden, batch_first=True)
        for name, param in self.gru.named_parameters():
            if 'weight' in name:
                nn.init.orthogonal_(param, 1.0)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)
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

    def initial_state(self) -> torch.Tensor:
        """(num_layers=1, batch=1, hidden_dim) zero hidden state -- episode start."""
        return torch.zeros(1, 1, self.hidden_dim)

    def step(self, obs: torch.Tensor, hidden: torch.Tensor):
        """
        One environment step. `obs`: (1, obs_dim). `hidden`: (1, 1, hidden_dim).
        Returns (latent (1, hidden_dim), new_hidden (1, 1, hidden_dim)).
        """
        x = self.encoder(obs).unsqueeze(1)          # (1, 1, hidden)
        out, new_hidden = self.gru(x, hidden)        # out: (1, 1, hidden)
        return out.squeeze(1), new_hidden

    def forward_sequence(self, obs_seq: torch.Tensor, hidden0: torch.Tensor) -> torch.Tensor:
        """
        A whole contiguous, done-free segment in one call (vectorized inside
        `nn.GRU`'s backend rather than a Python-level per-step loop, which is
        what keeps a 300k-step run tractable). `obs_seq`: (1, T, obs_dim).
        `hidden0`: (1, 1, hidden_dim). Returns latents (T, hidden_dim).
        """
        x = self.encoder(obs_seq)                     # (1, T, hidden)
        out, _ = self.gru(x, hidden0)                  # (1, T, hidden)
        return out.squeeze(0)

    def act(self, obs: torch.Tensor, hidden: torch.Tensor):
        """Sample an action for rollout collection. No gradient."""
        with torch.no_grad():
            latent, new_hidden = self.step(obs, hidden)
            dist = Categorical(logits=self.actor(latent))
            action = dist.sample()
            logp = dist.log_prob(action)
            value = self.critic(latent).squeeze(-1)
        return action, logp, value, new_hidden

    def value_of(self, obs: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            latent, _ = self.step(obs, hidden)
            return self.critic(latent).squeeze(-1)

    def get_action(self, x: torch.Tensor, hidden: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            latent, new_hidden = self.step(x, hidden)
            dist = Categorical(logits=self.actor(latent))
            return dist.sample().cpu().numpy(), new_hidden
