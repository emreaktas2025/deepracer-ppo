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
    clip_value_loss: bool = True
    # SB3 normalizes advantages per-minibatch rather than once over the whole
    # rollout; the original DeepRacer update rule (and this module's default)
    # normalizes once over the whole batch. False keeps every existing
    # caller's output bit-identical -- see
    # test_ppo_update_matches_the_pre_extraction_rule_bit_for_bit.
    normalize_advantage_per_minibatch: bool = False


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
    """Clipped-surrogate PPO update. With the default flags
    (`clip_value_loss=True`, `normalize_advantage_per_minibatch=False`) it
    matches the original DeepRacer update rule exactly (whole-batch advantage
    normalization, PPO2-style clipped value loss, torch RNG shuffling); the
    non-default flags (unclipped value loss, SB3-style per-minibatch
    advantage normalization, used by the benchmark tier) depart from that
    rule by design. Returns policy_loss/value_loss/entropy/
    total_loss/approx_kl from the last minibatch of the last epoch, and
    clip_frac averaged over every minibatch of every epoch.
    """
    batch_size = batch['obs'].shape[0]
    device = batch['obs'].device

    advantages = batch['advantages']
    if not cfg.normalize_advantage_per_minibatch and advantages.numel() > 1:
        # numel() == 1 skips normalization rather than dividing by a
        # single-element std (which is 0 by definition), which the original
        # rule would have turned into a nan; guarded here so the "matches the
        # original exactly" claim above holds for every batch size, not just
        # the ones the original was ever actually run with.
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    clip_fracs: list[float] = []
    stats: dict[str, float] = {}

    for _ in range(cfg.num_epochs):
        indices = torch.randperm(batch_size, device=device)
        for start in range(0, batch_size, cfg.minibatch_size):
            mb = indices[start:start + cfg.minibatch_size]

            _, new_logprob, entropy, new_value = agent.get_action_and_value(
                batch['obs'][mb], batch['actions'][mb]
            )
            log_ratio = new_logprob - batch['logprobs'][mb]
            ratio = log_ratio.exp()

            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean()
                clip_fracs.append(
                    ((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item()
                )

            mb_adv = advantages[mb]
            if cfg.normalize_advantage_per_minibatch and mb_adv.numel() > 1:
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

            policy_loss = torch.max(
                -mb_adv * ratio,
                -mb_adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef),
            ).mean()

            new_value = new_value.reshape(-1)
            mb_returns = batch['returns'][mb]
            if cfg.clip_value_loss:
                mb_values = batch['values'][mb]
                v_loss_unclipped = (new_value - mb_returns) ** 2
                v_clipped = mb_values + torch.clamp(
                    new_value - mb_values, -cfg.clip_coef, cfg.clip_coef
                )
                v_loss_clipped = (v_clipped - mb_returns) ** 2
                value_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
            else:
                value_loss = 0.5 * ((new_value - mb_returns) ** 2).mean()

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
                'total_loss': loss.item(),
                'approx_kl': approx_kl.item(),
            }
    # np.mean of an empty list is a silent nan plus a RuntimeWarning; make the
    # nan explicit instead (num_epochs == 0 or an empty batch are the only
    # ways to get here) rather than letting numpy warn about it.
    stats['clip_frac'] = float(np.mean(clip_fracs)) if clip_fracs else float('nan')
    return stats
