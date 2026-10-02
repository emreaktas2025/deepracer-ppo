"""
PPO training on the testbed, driving src/ppo_core.py.

Hyperparameters default to the v2 values held constant across the whole study
(study design §5.2) so a testbed cell differs from a DeepRacer cell only in the
environment, never in the algorithm.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
from torch.distributions import Categorical

from src.ppo_core import PPOConfig, compute_gae, ppo_update
from src.run_config import done_after_reset
from testbed.env import RacingTestbedEnv, TestbedConfig
from testbed.policy import MLPActorCritic
from testbed.recurrent_policy import GRUActorCritic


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
    # The cell index each episode ended at (spec §0 Revision 4, T4). Parallel
    # to episode_lengths/episode_terminated -- filter by episode_terminated
    # to get crash positions specifically; unfiltered it includes finishes
    # (should sit near length-1) and cap truncations (short of it).
    episode_end_positions: list[int] = field(default_factory=list)
    # Revision 8: the credited distance (endpoint numerator) and the episode's
    # track seed (for the per-track reference denominator), parallel to
    # episode_lengths.
    episode_distances: list[float] = field(default_factory=list)
    episode_track_seeds: list = field(default_factory=list)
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


def final_window_indices(
    result: TrainResult, fraction: float = 0.1, total_timesteps: int | None = None
) -> list[int]:
    """
    Indices into `result`'s parallel per-episode lists (episode_lengths,
    episode_finished, episode_terminated, episode_end_positions, ...) for
    episodes whose terminating step falls in the final `fraction` of
    *training steps* — not the final `fraction` of the *episode list*.
    Declared in advance so the measurement point cannot be chosen after
    seeing the curves (spec §6), and factored out here so every windowed
    statistic (finish rate, mean length, crash rate, mean crash position)
    shares one definition of "the window" rather than re-deriving it.

    Episodes lengthen over training, so the last `fraction` of the episode
    list spans well over `fraction` of the steps and biases the endpoint
    toward the (longer) training tail more than a step-based window would.
    Selecting by each episode's terminating `global_step` avoids that bias.

    `total_timesteps` should normally be the run's configured step budget; if
    omitted, `result.global_steps` (the steps actually completed) is used.

    If no episode's terminating step falls in the window — e.g. a single
    episode spans more than `fraction` of training — this falls back to the
    single last episode rather than returning an empty window, since "the
    most recent episode" is still a well-defined measurement in that case.
    """
    if not result.episode_lengths:
        return []
    total = total_timesteps if total_timesteps is not None else result.global_steps
    threshold = (1.0 - fraction) * total
    indices = [
        i for i, end_step in enumerate(result.episode_end_steps)
        if end_step >= threshold
    ]
    if not indices:
        indices = [len(result.episode_lengths) - 1]
    return indices


def final_window_mean_length(
    result: TrainResult, fraction: float = 0.1, total_timesteps: int | None = None
) -> float:
    """
    The study's pre-declared primary endpoint (§6) for the DeepRacer tier,
    and a reported descriptive statistic for the testbed tier (Revision 3):
    mean episodic length over the final `fraction` of training *steps*. See
    `final_window_indices` for why the window is step-based, not list-based.
    """
    if not result.episode_lengths:
        return 0.0
    indices = final_window_indices(result, fraction=fraction, total_timesteps=total_timesteps)
    return float(np.mean([result.episode_lengths[i] for i in indices]))


def crash_rate(terminated: list[bool]) -> float:
    """
    Fraction of episodes in `terminated` that ended in a crash (as opposed to
    a finish or a cap truncation). Takes a plain list, matching `finish_rate`,
    so callers window it themselves (typically via `final_window_indices`).
    """
    if not terminated:
        return 0.0
    return float(np.mean(terminated))


def mean_crash_position(positions: list[int], terminated: list[bool]) -> float | None:
    """
    Mean track cell at which episodes in `terminated` that were crashes
    ended (spec §0 Revision 4, T4's restated prediction: this should equal
    `first_corner_at` and move with it). `positions` and `terminated` must be
    the same parallel per-episode window (e.g. both sliced by the same
    `final_window_indices`). Returns None, not 0.0 or nan, when the window
    contains no crashes -- "no crashes in this window" is a different fact
    than "crashes at position 0" and callers must not conflate them.
    """
    crashed_positions = [p for p, t in zip(positions, terminated) if t]
    if not crashed_positions:
        return None
    return float(np.mean(crashed_positions))


def timeout_bootstrap(
    reward: float, terminated: bool, capped: bool, cap_mode: str, gamma: float,
    final_value: Callable[[], float],
) -> float:
    """
    Revision 8 (spec §4.1; Pardo et al., ICML 2018). When the step cap cuts
    off an episode that did not crash, the cap is a time-out, not a terminal
    state. The return target bootstraps through it: r + gamma * V(s_final).
    The step is still marked done for GAE, so nothing is counted twice.
    cap_mode='terminal' (Revisions 1-7) returns the reward unchanged.

    `capped` is the env's `info['capped']`: True only when the step cap ended
    the episode. Reaching the end of the track also truncates, but it is a
    true terminal (a finish) and never bootstraps.
    """
    if cap_mode == 'timeout' and capped and not terminated:
        return reward + gamma * final_value()
    return reward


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
    archived_dones_bug: bool = False,
) -> TrainResult:
    """
    `archived_dones_bug` (exploratory E3, docs/exploratory/2026-10-02-dones-
    mechanism.md) is off by default and deliberately not a TestbedConfig
    field, so no frozen config hash changes. On, the MLP trainer reproduces
    the archived DeepRacer trainer's episode-boundary handling (src/run.py):
    after an episode ends and the env is reset, `next_done` is
    `done_after_reset(fix_dones=False)` = 0.0, so GAE bootstraps every
    episode end -- crash, time-out or finish alike -- with the next episode's
    first value. The archived trainer had no time-out bootstrap, so with the
    flag on the reward stays raw (`timeout_bootstrap` is skipped). Keeping it
    would bootstrap a time-out twice, gamma*V(s_final) in the reward plus
    gamma*V(s_0') through GAE, which neither trainer ever did. Off, training
    is bit-identical to before the flag existed
    (tests/test_testbed_dones_flag.py).
    """
    if cfg.cap_mode not in ('terminal', 'timeout'):
        raise ValueError(f"cfg.cap_mode must be 'terminal' or 'timeout', got {cfg.cap_mode!r}")
    if archived_dones_bug and cfg.policy != 'mlp':
        raise ValueError('archived_dones_bug is implemented for the MLP trainer only '
                         f'(cfg.policy={cfg.policy!r}).')
    if cfg.policy == 'gru':
        # T3's third route to velocity (spec §5.1) needs a hidden state
        # carried across the whole episode, which src/ppo_core.py's shared,
        # randomly-shuffled-minibatch `ppo_update` cannot preserve. Dispatched
        # to a separate segment-aware trainer rather than bending the shared
        # DeepRacer-facing update rule around a testbed-only architecture.
        return _train_gru(
            cfg, total_timesteps, seed, num_steps=num_steps,
            learning_rate=learning_rate, anneal_lr=anneal_lr, gamma=gamma,
            gae_lambda=gae_lambda, clip_coef=clip_coef, ent_coef=ent_coef,
            vf_coef=vf_coef, max_grad_norm=max_grad_norm,
            num_epochs=num_epochs, log_dir=log_dir,
        )
    if cfg.policy != 'mlp':
        raise ValueError(f"cfg.policy must be 'mlp' or 'gru', got {cfg.policy!r}")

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

            def _final_value(obs=observation):
                with torch.no_grad():
                    return float(agent.get_value(torch.tensor(obs, dtype=torch.float32).unsqueeze(0)).item())
            if archived_dones_bug:
                rew_buf[step] = float(reward)       # the archived trainer had no time-out bootstrap
            else:
                rew_buf[step] = timeout_bootstrap(float(reward), terminated, bool(info.get('capped', False)),
                                                  cfg.cap_mode, gamma, _final_value)
            done = terminated or truncated

            if done:
                episode = info.get('episode')
                if episode is not None:
                    result.episode_lengths.append(int(episode['l']))
                    result.episode_returns.append(float(episode['r']))
                    result.episode_end_steps.append(result.global_steps)
                    result.episode_terminated.append(bool(terminated))
                    result.episode_finished.append(bool(episode.get('finished', False)))
                    result.episode_end_positions.append(int(episode.get('position', -1)))
                    result.episode_distances.append(float(episode.get('distance', 0.0)))
                    result.episode_track_seeds.append(episode.get('track_seed'))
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
            if archived_dones_bug:
                # src/run.py, right after env.reset(): next_done = done_after_reset(fix_dones)
                next_done = torch.tensor(done_after_reset(fix_dones=False) if done else 0.0)
            else:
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


def _segments(done_buf: torch.Tensor) -> list[tuple[int, int]]:
    """
    Contiguous, reset-free ranges within a rollout buffer. `done_buf[t] == 1`
    means the observation at `t` is the first one after an episode reset (see
    `train`'s main loop), so it always starts a new segment; `t == 0` also
    always starts one, whether or not it happens to follow a reset, because
    it is the first index actually present in this buffer.
    """
    num_steps = done_buf.shape[0]
    starts = [0] + [t for t in range(1, num_steps) if done_buf[t] > 0.5]
    ends = starts[1:] + [num_steps]
    return list(zip(starts, ends))


def _gru_ppo_update(
    agent: GRUActorCritic,
    optimizer: torch.optim.Optimizer,
    obs_buf: torch.Tensor,
    act_buf: torch.Tensor,
    logp_buf: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    val_buf: torch.Tensor,
    done_buf: torch.Tensor,
    rollout_start_hidden: torch.Tensor,
    cfg: PPOConfig,
) -> dict[str, float]:
    """
    The same clipped-surrogate PPO objective as `src.ppo_core.ppo_update`,
    adapted for a recurrent agent: recomputed once per epoch over the whole
    rollout (segmented at episode boundaries so a reset never leaks hidden
    state across it), rather than over randomly-shuffled minibatches, because
    a GRU's latent at step t depends on everything since the last reset --
    shuffling the order would sever exactly the dependency this arm exists to
    test. `num_epochs` full-batch gradient steps replace `num_epochs *
    num_minibatches` per rollout; see the module docstring in
    `recurrent_policy.py` for why this trainer exists at all.
    """
    num_steps = obs_buf.shape[0]
    segments = _segments(done_buf)

    advantages = advantages.detach()
    if advantages.numel() > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    clip_fracs: list[float] = []
    stats: dict[str, float] = {}

    for _ in range(cfg.num_epochs):
        new_logprob = torch.zeros(num_steps)
        entropy = torch.zeros(num_steps)
        new_value = torch.zeros(num_steps)

        for start, end in segments:
            h0 = rollout_start_hidden if start == 0 else torch.zeros_like(rollout_start_hidden)
            latents = agent.forward_sequence(obs_buf[start:end].unsqueeze(0), h0)
            logits = agent.actor(latents)
            dist = Categorical(logits=logits)
            seg_actions = act_buf[start:end]
            new_logprob[start:end] = dist.log_prob(seg_actions)
            entropy[start:end] = dist.entropy()
            new_value[start:end] = agent.critic(latents).squeeze(-1)

        log_ratio = new_logprob - logp_buf
        ratio = log_ratio.exp()

        with torch.no_grad():
            approx_kl = ((ratio - 1.0) - log_ratio).mean()
            clip_fracs.append(
                ((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item()
            )

        policy_loss = torch.max(
            -advantages * ratio,
            -advantages * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef),
        ).mean()

        v_loss_unclipped = (new_value - returns) ** 2
        v_clipped = val_buf + torch.clamp(
            new_value - val_buf, -cfg.clip_coef, cfg.clip_coef
        )
        v_loss_clipped = (v_clipped - returns) ** 2
        value_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

        entropy_loss = entropy.mean()
        loss = policy_loss - cfg.ent_coef * entropy_loss + cfg.vf_coef * value_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
        optimizer.step()

        stats = {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'entropy': entropy_loss.item(),
            'total_loss': loss.item(),
            'approx_kl': approx_kl.item(),
        }

    stats['clip_frac'] = float(np.mean(clip_fracs)) if clip_fracs else float('nan')
    return stats


def _train_gru(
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
    log_dir: str | None = None,
) -> TrainResult:
    """
    Mirrors `train`'s rollout loop exactly (same seeding, same env, same GAE,
    same episode bookkeeping) but drives a `GRUActorCritic` whose hidden state
    is carried across every environment step of the whole run -- reset only
    at genuine episode boundaries -- and updated via `_gru_ppo_update` instead
    of `src.ppo_core.ppo_update`. `minibatch_size` has no recurrent analogue
    (see `_gru_ppo_update`'s docstring) and is intentionally not a parameter
    here.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = RacingTestbedEnv(cfg)
    obs_dim = env.observation_space.shape[0]
    agent = GRUActorCritic(obs_dim=obs_dim, n_actions=env.action_space.n)
    optimizer = torch.optim.Adam(agent.parameters(), lr=learning_rate, eps=1e-5)
    writer = None
    if log_dir:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir)

    ppo_cfg = PPOConfig(
        clip_coef=clip_coef, ent_coef=ent_coef, vf_coef=vf_coef,
        max_grad_norm=max_grad_norm, num_epochs=num_epochs,
        minibatch_size=0,  # unused by _gru_ppo_update; kept for dataclass parity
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
    next_hidden = agent.initial_state()

    for update in range(1, num_updates + 1):
        if anneal_lr:
            frac = 1.0 - (update - 1.0) / num_updates
            optimizer.param_groups[0]['lr'] = frac * learning_rate

        rollout_start_hidden = next_hidden

        for step in range(num_steps):
            result.global_steps += 1
            obs_buf[step] = next_obs
            done_buf[step] = next_done

            action, logp, value, new_hidden = agent.act(
                next_obs.unsqueeze(0), next_hidden
            )
            act_buf[step] = action
            logp_buf[step] = logp
            val_buf[step] = value.squeeze()
            next_hidden = new_hidden

            observation, reward, terminated, truncated, info = env.step(
                int(action.item())
            )

            def _final_value(obs=observation, hidden=next_hidden):
                return float(agent.value_of(torch.tensor(obs, dtype=torch.float32).unsqueeze(0), hidden).item())
            rew_buf[step] = timeout_bootstrap(float(reward), terminated, bool(info.get('capped', False)),
                                              cfg.cap_mode, gamma, _final_value)
            done = terminated or truncated

            if done:
                episode = info.get('episode')
                if episode is not None:
                    result.episode_lengths.append(int(episode['l']))
                    result.episode_returns.append(float(episode['r']))
                    result.episode_end_steps.append(result.global_steps)
                    result.episode_terminated.append(bool(terminated))
                    result.episode_finished.append(bool(episode.get('finished', False)))
                    result.episode_end_positions.append(int(episode.get('position', -1)))
                    result.episode_distances.append(float(episode.get('distance', 0.0)))
                    result.episode_track_seeds.append(episode.get('track_seed'))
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
                next_hidden = agent.initial_state()   # reset carried memory at episode end

            next_obs = torch.tensor(observation, dtype=torch.float32)
            next_done = torch.tensor(1.0 if done else 0.0)

        last_value = agent.value_of(next_obs.unsqueeze(0), next_hidden).squeeze()
        advantages, returns = compute_gae(
            rewards=rew_buf, values=val_buf, dones=done_buf,
            last_value=last_value, last_done=next_done,
            gamma=gamma, gae_lambda=gae_lambda,
        )
        stats = _gru_ppo_update(
            agent, optimizer,
            obs_buf=obs_buf, act_buf=act_buf, logp_buf=logp_buf,
            advantages=advantages, returns=returns, val_buf=val_buf,
            done_buf=done_buf, rollout_start_hidden=rollout_start_hidden.detach(),
            cfg=ppo_cfg,
        )
        next_hidden = next_hidden.detach()
        if writer:
            for key, value in stats.items():
                writer.add_scalar(f'losses/{key}', value, result.global_steps)

    if writer:
        writer.close()
    return result
