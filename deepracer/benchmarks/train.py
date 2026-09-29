"""
PPO on the velocity-masked benchmarks (Revision 8 spec §5, §0.6), driving the
study's PPO core with the zoo hyperparameters, separate actor/critic, and
value-loss clipping off. Time-outs bootstrap from the pre-reset final
observation; terminations do not.

Per-run env seeds are spaced by `seed * 1_000_003` (a controller ruling, not
the zoo recipe): `ListVecEnv` resets env i for its k-th time with
`seed + i + B*k`, so two runs whose base seeds differ by less than roughly
`B * (n_resets)` would otherwise draw overlapping reset-seed streams once
each run has done ~60 resets. Multiplying by a large prime keeps every run's
stream disjoint from every other run's, however many resets either does.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.distributions import Categorical

from benchmarks.envs import ARMS, ENV_SPECS, make_env
from benchmarks.policy import SeparateMLPActorCritic
from benchmarks.vec import ListVecEnv
from src.ppo_core import PPOConfig, compute_gae, ppo_update
from testbed.recurrent_policy import GRUActorCritic


@dataclass
class BenchResult:
    episode_returns: list = field(default_factory=list)
    episode_end_steps: list = field(default_factory=list)
    global_steps: int = 0


def final_window_mean_return(result: BenchResult, total_timesteps: int, fraction: float = 0.1) -> float:
    threshold = (1.0 - fraction) * total_timesteps
    window = [r for r, s in zip(result.episode_returns, result.episode_end_steps) if s >= threshold]
    if not window:
        window = result.episode_returns[-1:]
    return float(np.mean(window))


def gru_segments(done_col: torch.Tensor) -> list[tuple[int, int]]:
    n = done_col.shape[0]
    starts = [0] + [t for t in range(1, n) if done_col[t] > 0.5]
    return list(zip(starts, starts[1:] + [n]))


def _gru_update(agent, optimizer, buf, h0, adv, ret, cfg: PPOConfig) -> None:
    """Clipped PPO over whole segments per env column, so no hidden state crosses an episode start."""
    T, B = buf['actions'].shape
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    for _ in range(cfg.num_epochs):
        new_lp = torch.zeros(T, B); ent = torch.zeros(T, B); new_v = torch.zeros(T, B)
        for b in range(B):
            for s, e in gru_segments(buf['dones'][:, b]):
                h = h0[:, b:b + 1] if s == 0 else torch.zeros_like(h0[:, b:b + 1])
                lat = agent.forward_sequence(buf['obs'][s:e, b].unsqueeze(0), h)
                dist = Categorical(logits=agent.actor(lat))
                new_lp[s:e, b] = dist.log_prob(buf['actions'][s:e, b])
                ent[s:e, b] = dist.entropy()
                new_v[s:e, b] = agent.critic(lat).squeeze(-1)
        ratio = (new_lp - buf['logprobs']).exp()
        pl = torch.max(-adv * ratio, -adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)).mean()
        vl = 0.5 * ((new_v - ret) ** 2).mean()
        loss = pl - cfg.ent_coef * ent.mean() + cfg.vf_coef * vl
        optimizer.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
        optimizer.step()


def train_benchmark(name: str, arm: str, seed: int, total_timesteps: int | None = None,
                    reward_normalize: bool | None = None) -> BenchResult:
    z, a = ENV_SPECS[name]['zoo'], ARMS[arm]
    total = int(total_timesteps if total_timesteps is not None else z['n_timesteps'])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    B, T = z['n_envs'], z['n_steps']
    normalize = z['normalize'] if reward_normalize is None else (z['normalize'] or reward_normalize)
    vec = ListVecEnv([make_env(name, arm, seed * 1_000_003 + i) for i in range(B)], seed=seed * 1_000_003,
                     normalize=normalize, gamma=z['gamma'])
    obs_dim = vec.envs[0].observation_space.shape[0]
    n_act = vec.envs[0].action_space.n
    gru = a['policy'] == 'gru'
    agent = GRUActorCritic(obs_dim, n_act, hidden=z['hidden']) if gru else \
        SeparateMLPActorCritic(obs_dim, n_act, hidden=z['hidden'])
    optimizer = torch.optim.Adam(agent.parameters(), lr=z['learning_rate'], eps=1e-5)
    result = BenchResult()
    obs = torch.tensor(vec.reset())
    next_done = torch.zeros(B)
    hidden = torch.zeros(1, B, z['hidden']) if gru else None
    n_updates = max(1, total // (T * B))
    for update in range(n_updates):
        frac = 1.0 - update / n_updates
        optimizer.param_groups[0]['lr'] = z['learning_rate'] * (frac if z['lr_linear'] else 1.0)
        clip = z['clip_range'] * (frac if z['clip_linear'] else 1.0)
        buf = {k: [] for k in ('obs', 'actions', 'logprobs', 'rewards', 'dones', 'values')}
        h0 = hidden.clone() if gru else None
        for _ in range(T):
            with torch.no_grad():
                if gru:
                    action, logp, value, new_hidden = agent.act(obs, hidden)
                else:
                    action, logp, _, value = agent.get_action_and_value(obs)
            nobs, rew, te, tr, final_obs, eps = vec.step(action.numpy())
            rew = torch.tensor(rew, dtype=torch.float32)
            timeout = tr & ~te
            if timeout.any():
                with torch.no_grad():
                    fo = torch.tensor(final_obs[timeout])
                    v_final = (agent.value_of(fo, new_hidden[:, torch.tensor(timeout)]) if gru
                               else agent.get_value(fo)).reshape(-1)
                rew[torch.tensor(timeout)] += z['gamma'] * v_final
            for k, v in (('obs', obs), ('actions', action), ('logprobs', logp), ('rewards', rew),
                         ('dones', next_done), ('values', value.reshape(-1))):
                buf[k].append(v)
            result.global_steps += B
            for e in eps:
                result.episode_returns.append(e['ret']); result.episode_end_steps.append(result.global_steps)
            done = torch.tensor(te | tr, dtype=torch.float32)
            if gru:
                hidden = new_hidden * (1.0 - done).view(1, B, 1)       # zero state at episode starts
            obs, next_done = torch.tensor(nobs), done
        with torch.no_grad():
            last_value = (agent.value_of(obs, hidden) if gru else agent.get_value(obs)).reshape(-1)
        st = {k: torch.stack(v) for k, v in buf.items()}
        adv, ret = compute_gae(st['rewards'], st['values'], st['dones'], last_value, next_done,
                               z['gamma'], z['gae_lambda'])
        cfg = PPOConfig(clip_coef=clip, ent_coef=z['ent_coef'], vf_coef=z['vf_coef'],
                        max_grad_norm=z['max_grad_norm'], num_epochs=z['n_epochs'],
                        minibatch_size=z['batch_size'], clip_value_loss=False)
        if gru:
            _gru_update(agent, optimizer, st, h0, adv, ret, cfg)
        else:
            ppo_update(agent, optimizer, {
                'obs': st['obs'].reshape(T * B, -1), 'actions': st['actions'].reshape(-1),
                'logprobs': st['logprobs'].reshape(-1), 'advantages': adv.reshape(-1),
                'returns': ret.reshape(-1), 'values': st['values'].reshape(-1)}, cfg)
    return result
