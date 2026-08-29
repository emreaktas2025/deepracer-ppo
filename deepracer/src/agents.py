import abc
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from src.transforms import EncodeObservation, initialize


class Agent(nn.Module, abc.ABC):
    '''Boilerplate class for providing interface'''
    def __init__(self, name):
        super().__init__()
        self.name = name

    @abc.abstractmethod
    def get_action(self, x):
        raise NotImplementedError


class RandomAgent(Agent):
    '''A random agent for demonstrating usage of the environment'''
    def __init__(self, environment, name='random'):
        super().__init__(name=name)
        self.action_space = environment.action_space

    def get_action(self, x):
        return self.action_space.sample()


class PPOAgent(Agent):
    '''
    PPO agent with shared CNN encoder for stereo cameras + LiDAR.
    Discrete action space only (matches agent_params.json).
    '''
    def __init__(self, obs_dim: int, n_actions: int, name: str = 'ppo_agent'):
        super().__init__(name=name)

        # shared encoder: stereo CNN + LiDAR encoder → 128-dim latent
        self.encoder = EncodeObservation()
        latent_dim = 96 + 32  # CAMERA_LATENT_DIMENSION + LIDAR_LATENT_DIMENSION

        # actor head
        self.actor = nn.Sequential(
            initialize(nn.Linear(latent_dim, 256)),
            nn.Tanh(),
            initialize(nn.Linear(256, n_actions), std=0.01),
        )

        # critic head
        self.critic = nn.Sequential(
            initialize(nn.Linear(latent_dim, 256)),
            nn.Tanh(),
            initialize(nn.Linear(256, 1), std=1.0),
        )

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, obs_dim) flat observation
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return self.encoder(x)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(self._encode(x))

    def get_action_and_value(
        self, x: torch.Tensor, action: torch.Tensor = None
    ):
        latent = self._encode(x)
        logits = self.actor(latent)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(latent)

    def get_action(self, x: torch.Tensor) -> np.ndarray:
        '''Interface required by utils.evaluate and utils.demo.'''
        with torch.no_grad():
            latent = self._encode(x)
            logits = self.actor(latent)
            dist = Categorical(logits=logits)
            action = dist.sample()
        return action.cpu().numpy()