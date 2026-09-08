"""
Environment-agnostic PPO: GAE and the clipped-surrogate update.

Shared by the DeepRacer tier (src/run.py) and the testbed (testbed/train.py).
A second PPO implementation would confound every cross-tier comparison the
study makes, so this module has no environment imports and must keep none.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class PPOConfig:
    clip_coef: float
    ent_coef: float
    vf_coef: float
    max_grad_norm: float
    num_epochs: int
    minibatch_size: int


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_value: torch.Tensor,
    last_done: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalized advantage estimation over a single rollout of length T."""
    num_steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros((), device=rewards.device, dtype=rewards.dtype)
    for t in reversed(range(num_steps)):
        if t == num_steps - 1:
            next_nonterminal = 1.0 - last_done
            next_value = last_value
        else:
            next_nonterminal = 1.0 - dones[t + 1]
            next_value = values[t + 1]
        delta = rewards[t] + gamma * next_value * next_nonterminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
        advantages[t] = last_gae
    return advantages, advantages + values


def ppo_update(
    agent: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    cfg: PPOConfig,
) -> dict[str, float]:
    """Clipped-surrogate PPO update. Returns the last minibatch's statistics."""
    batch_size = batch['obs'].shape[0]
    indices = np.arange(batch_size)
    stats: dict[str, float] = {}

    for _ in range(cfg.num_epochs):
        np.random.shuffle(indices)
        for start in range(0, batch_size, cfg.minibatch_size):
            mb = indices[start:start + cfg.minibatch_size]

            _, new_logprob, entropy, new_value = agent.get_action_and_value(
                batch['obs'][mb], batch['actions'][mb]
            )
            log_ratio = new_logprob - batch['logprobs'][mb]
            ratio = log_ratio.exp()

            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean()
                clipfrac = ((ratio - 1.0).abs() > cfg.clip_coef).float().mean()

            mb_adv = batch['advantages'][mb]
            if mb_adv.numel() > 1:
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

            policy_loss = torch.max(
                -mb_adv * ratio,
                -mb_adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef),
            ).mean()
            value_loss = 0.5 * ((new_value.view(-1) - batch['returns'][mb]) ** 2).mean()
            entropy_loss = entropy.mean()

            loss = policy_loss - cfg.ent_coef * entropy_loss + cfg.vf_coef * value_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
            optimizer.step()

            stats = {
                'policy_loss': policy_loss.item(),
                'value_loss': value_loss.item(),
                'entropy': entropy_loss.item(),
                'approx_kl': approx_kl.item(),
                'clipfrac': clipfrac.item(),
            }
    return stats
