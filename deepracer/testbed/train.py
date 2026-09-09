"""
PPO training on the testbed, driving src/ppo_core.py.

Hyperparameters default to the v2 values held constant across the whole study
(study design §5.2) so a testbed cell differs from a DeepRacer cell only in the
environment, never in the algorithm.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import torch

from src.ppo_core import PPOConfig, compute_gae, ppo_update
from testbed.env import RacingTestbedEnv, TestbedConfig
from testbed.policy import MLPActorCritic


@dataclass
class TrainResult:
    episode_lengths: list[int] = field(default_factory=list)
    episode_returns: list[float] = field(default_factory=list)
    episode_end_steps: list[int] = field(default_factory=list)
    # Diagnostic only -- not consumed by final_window_mean_length or any
    # reward path. Distinguishes *why* an episode ended (crash vs. reaching
    # the end of the track vs. hitting max_episode_steps), because episode
    # length alone is ambiguous once a step cap exists: a short episode can
    # mean "crashed early" (bad) or "finished fast" (good), and a long one
    # can mean "survived longer before crashing" (partial) or "never
    # finished, idled to the cap" (gave up).
    episode_terminated: list[bool] = field(default_factory=list)
    # Revision 3 (spec §0): whether each episode ended by reaching the end
    # of the track (a finish) as opposed to crashing or idling out the step
    # cap. This is what `finish_rate` below is computed from, and it is the
    # testbed tier's pre-registered primary endpoint -- episode length is
    # reported only descriptively now, since the step cap made "longer"
    # ambiguous between "survived further" and "gave up before finishing".
    episode_finished: list[bool] = field(default_factory=list)
    global_steps: int = 0


def finish_rate(finished: list[bool]) -> float:
    """
    Fraction of episodes in `finished` that reached the end of the track
    (Revision 3 primary endpoint for the testbed tier, spec §0). Takes a
    plain list rather than a TrainResult so callers can pass any window --
    e.g. `finish_rate(result.episode_finished[:20])` for a first-N window,
    matching how the length-based first-20/last-20 comparison is written
    elsewhere in this module's tests.
    """
    if not finished:
        return 0.0
    return float(np.mean(finished))


def final_window_mean_length(
    result: TrainResult, fraction: float = 0.1, total_timesteps: int | None = None
) -> float:
    """
    The study's pre-declared primary endpoint (§6): mean episodic length over
    the final `fraction` of training *steps* — not the final `fraction` of the
    *episode list*. Declared in advance so the measurement point cannot be
    chosen after seeing the curves.

    Episodes lengthen over training, so the last `fraction` of the episode
    list spans well over `fraction` of the steps and biases the endpoint
    toward the (longer) training tail more than a step-based window would.
    Selecting by each episode's terminating `global_step` avoids that bias.

    `total_timesteps` should normally be the run's configured step budget; if
    omitted, `result.global_steps` (the steps actually completed) is used.

    If no episode's terminating step falls in the window — e.g. a single
    episode spans more than `fraction` of training — this falls back to the
    single last episode rather than returning 0.0 or raising, since "the most
    recent episode" is still a well-defined measurement in that case.
    """
    if not result.episode_lengths:
        return 0.0
    total = total_timesteps if total_timesteps is not None else result.global_steps
    threshold = (1.0 - fraction) * total
    window_lengths = [
        length
        for length, end_step in zip(result.episode_lengths, result.episode_end_steps)
        if end_step >= threshold
    ]
    if not window_lengths:
        window_lengths = [result.episode_lengths[-1]]
    return float(np.mean(window_lengths))


def train(
    cfg: TestbedConfig,
    total_timesteps: int,
    seed: int,
    num_steps: int = 512,
    learning_rate: float = 1.0e-4,
    anneal_lr: bool = True,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.2,
    ent_coef: float = 0.015,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    num_epochs: int = 4,
    minibatch_size: int = 128,
    log_dir: str | None = None,
) -> TrainResult:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = RacingTestbedEnv(cfg)
    obs_dim = env.observation_space.shape[0]
    agent = MLPActorCritic(obs_dim=obs_dim, n_actions=env.action_space.n)
    optimizer = torch.optim.Adam(agent.parameters(), lr=learning_rate, eps=1e-5)
    writer = None
    if log_dir:
        # Lazy import: tensorboard is only needed for this off-by-default
        # feature, and the testbed tier must collect and run on any machine
        # with plain Python — it should not require tensorboard to be
        # installed just to import this module.
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir)

    ppo_cfg = PPOConfig(
        clip_coef=clip_coef, ent_coef=ent_coef, vf_coef=vf_coef,
        max_grad_norm=max_grad_norm, num_epochs=num_epochs,
        minibatch_size=minibatch_size,
    )

    obs_buf = torch.zeros((num_steps, obs_dim))
    act_buf = torch.zeros(num_steps, dtype=torch.long)
    logp_buf = torch.zeros(num_steps)
    rew_buf = torch.zeros(num_steps)
    done_buf = torch.zeros(num_steps)
    val_buf = torch.zeros(num_steps)

    result = TrainResult()
    num_updates = total_timesteps // num_steps

    observation, _ = env.reset(seed=seed)
    next_obs = torch.tensor(observation, dtype=torch.float32)
    next_done = torch.zeros(())

    for update in range(1, num_updates + 1):
        if anneal_lr:
            frac = 1.0 - (update - 1.0) / num_updates
            optimizer.param_groups[0]['lr'] = frac * learning_rate

        for step in range(num_steps):
            result.global_steps += 1
            obs_buf[step] = next_obs
            done_buf[step] = next_done

            with torch.no_grad():
                action, logp, _, value = agent.get_action_and_value(
                    next_obs.unsqueeze(0)
                )
            act_buf[step] = action
            logp_buf[step] = logp
            val_buf[step] = value.squeeze()

            observation, reward, terminated, truncated, info = env.step(
                int(action.item())
            )
            rew_buf[step] = float(reward)
            done = terminated or truncated

            if done:
                episode = info.get('episode')
                if episode is not None:
                    result.episode_lengths.append(int(episode['l']))
                    result.episode_returns.append(float(episode['r']))
                    result.episode_end_steps.append(result.global_steps)
                    result.episode_terminated.append(bool(terminated))
                    result.episode_finished.append(bool(episode.get('finished', False)))
                    if writer:
                        writer.add_scalar(
                            'charts/episodic_length', episode['l'],
                            result.global_steps,
                        )
                        writer.add_scalar(
                            'charts/episodic_return', episode['r'],
                            result.global_steps,
                        )
                observation, _ = env.reset()

            next_obs = torch.tensor(observation, dtype=torch.float32)
            next_done = torch.tensor(1.0 if done else 0.0)

        with torch.no_grad():
            last_value = agent.get_value(next_obs.unsqueeze(0)).squeeze()
        advantages, returns = compute_gae(
            rewards=rew_buf, values=val_buf, dones=done_buf,
            last_value=last_value, last_done=next_done,
            gamma=gamma, gae_lambda=gae_lambda,
        )
        stats = ppo_update(
            agent, optimizer,
            batch={
                'obs': obs_buf, 'actions': act_buf, 'logprobs': logp_buf,
                'advantages': advantages, 'returns': returns, 'values': val_buf,
            },
            cfg=ppo_cfg,
        )
        if writer:
            for key, value in stats.items():
                writer.add_scalar(f'losses/{key}', value, result.global_steps)

    if writer:
        writer.close()
    return result
