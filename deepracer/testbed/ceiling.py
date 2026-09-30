"""
Observation-class ceilings for the instrument-validity gate (Revision 8 spec
§4.2, as amended in §0.6).

For each class of observation, find the best stochastic policy with a
large-budget vectorised PPO optimiser (1,024 environments, 100M steps,
entropy annealed to zero). These are best-found LOWER bounds. A weak
optimiser would understate a class's ceiling, and for the blind class that
biases gate G1 toward a false pass. The gate therefore requires the SAME
optimiser to clear G2 (ordered k=2) and G3 (sighted) on the neighbouring
classes (see gates.py).

The optimiser uses the study's PPO core (compute_gae and ppo_update run
unchanged on (T, B) batches), but not the study's hyperparameters: it is an
instrument, not an arm.

Step rewards are scaled by `OptimizerConfig.reward_scale` before GAE and the
update: positive scaling leaves optimal policies unchanged, but raw
discounted returns/values of ~64 (not the per-step reward) swamp the policy
gradient under the shared `clip_grad_norm` with the value gradient (fix
round 1: value grad ~34 vs. policy grad ~0.046, starving the policy of
gradient signal). `train_class_policy` divides `cfg.reward_scale` back out
before applying `opt.reward_scale`, so the optimiser's effective scale is
`opt.reward_scale` x raw cells, regardless of the env's own `reward_scale`,
up to float rounding: the division and re-multiplication is bit-exact only
for the configurations actually used here, `cfg.reward_scale` in {1.0,
`opt.reward_scale`} (for other pairings the round trip can differ by a ULP
from `raw * opt.reward_scale`).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import torch
from torch.distributions import Categorical

from src.ppo_core import PPOConfig, compute_gae, ppo_update
from testbed.env import TestbedConfig
from testbed.policy import MLPActorCritic
from testbed.vec_sim import VecTestbed

CLASSES: dict[str, dict] = {
    'blind_k1': dict(num_frames=1, stack_mode='ordered', include_velocity=False),
    'repeated_k4': dict(num_frames=4, stack_mode='repeated', include_velocity=False),
    'shuffled_k4': dict(num_frames=4, stack_mode='shuffled', include_velocity=False),
    'ordered_k2': dict(num_frames=2, stack_mode='ordered', include_velocity=False),
    'ordered_k3': dict(num_frames=3, stack_mode='ordered', include_velocity=False),
    'ordered_k4': dict(num_frames=4, stack_mode='ordered', include_velocity=False),
    'sighted_k1': dict(num_frames=1, stack_mode='ordered', include_velocity=True),
}
TRAIN_SEED_BASE = 1_000_000_000      # training tracks; evaluation tracks come from the caller


@dataclass(frozen=True)
class OptimizerConfig:
    total_steps: int = 100_000_000
    n_envs: int = 1024
    rollout: int = 128
    lr: float = 3e-4
    ent_start: float = 0.01
    ent_end: float = 0.0
    epochs: int = 4
    minibatch: int = 4096
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    hidden: int = 256
    reward_scale: float = 0.01


SMOKE_OPTIMIZER = OptimizerConfig(total_steps=16_384, n_envs=64, rollout=64, minibatch=1024,
                                  hidden=64)


def _vec(cfg, cls, n_envs, seeds, auto_reset, rng):
    return VecTestbed(cfg, n_envs, seeds, auto_reset=auto_reset, rng=rng, **CLASSES[cls])


def train_class_policy(cfg: TestbedConfig, cls: str, opt: OptimizerConfig, seed: int) -> MLPActorCritic:
    if cfg.cap_mode != 'timeout':
        raise ValueError(f"train_class_policy requires cfg.cap_mode == 'timeout', got {cfg.cap_mode!r}")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = _vec(cfg, cls, opt.n_envs, itertools.count(TRAIN_SEED_BASE + seed * 100_000_000), True, rng)
    agent = MLPActorCritic(env.obs_dim, 3, hidden=opt.hidden)
    optimizer = torch.optim.Adam(agent.parameters(), lr=opt.lr, eps=1e-5)
    T, B = opt.rollout, opt.n_envs
    n_updates = max(1, opt.total_steps // (T * B))
    obs = torch.tensor(env.observe())
    next_done = torch.zeros(B)
    for update in range(n_updates):
        frac = update / max(1, n_updates - 1)
        optimizer.param_groups[0]['lr'] = opt.lr * (1.0 - frac)
        ent = opt.ent_start + (opt.ent_end - opt.ent_start) * frac
        buf = {k: [] for k in ('obs', 'actions', 'logprobs', 'rewards', 'dones', 'values')}
        for _ in range(T):
            with torch.no_grad():
                action, logp, _, value = agent.get_action_and_value(obs)
            nobs, rew, crashed, trunc, final_obs, _ = env.step(action.numpy())
            # env-emitted reward is already cfg.reward_scale x raw cells; divide that back
            # out so the optimiser's effective scale is opt.reward_scale x raw cells, up to
            # float rounding -- bit-exact only for cfg.reward_scale in {1.0, opt.reward_scale},
            # the only configurations actually used here (module docstring).
            # Scale in float64 (numpy) before the single cast to float32 -- scaling after
            # the cast double-rounds and would break that bit-exactness even for those two.
            rew = torch.tensor(rew * (opt.reward_scale / cfg.reward_scale), dtype=torch.float32)
            # Also bootstraps on reached_end (unreachable in practice); frozen for the search, spec §0.6.
            if trunc.any():                       # time-out: bootstrap through the cap
                with torch.no_grad():
                    v_final = agent.get_value(torch.tensor(final_obs[trunc])).reshape(-1)
                rew[torch.tensor(trunc)] += opt.gamma * v_final
            for k, val in (('obs', obs), ('actions', action), ('logprobs', logp),
                           ('rewards', rew), ('dones', next_done), ('values', value.reshape(-1))):
                buf[k].append(val)
            obs = torch.tensor(nobs)
            next_done = torch.tensor(crashed | trunc, dtype=torch.float32)
        with torch.no_grad():
            last_value = agent.get_value(obs).reshape(-1)
        stacked = {k: torch.stack(v) for k, v in buf.items()}
        adv, ret = compute_gae(stacked['rewards'], stacked['values'], stacked['dones'],
                               last_value, next_done, opt.gamma, opt.lam)
        flat = {
            'obs': stacked['obs'].reshape(T * B, -1), 'actions': stacked['actions'].reshape(-1),
            'logprobs': stacked['logprobs'].reshape(-1), 'advantages': adv.reshape(-1),
            'returns': ret.reshape(-1), 'values': stacked['values'].reshape(-1),
        }
        ppo_update(agent, optimizer, flat, PPOConfig(
            clip_coef=opt.clip, ent_coef=ent, vf_coef=0.5, max_grad_norm=0.5,
            num_epochs=opt.epochs, minibatch_size=opt.minibatch))
    return agent


def _act(agent, obs, greedy):
    with torch.no_grad():
        logits = agent.actor(agent._encode(torch.tensor(obs)))
    if greedy:
        return logits.argmax(-1).numpy()
    return Categorical(logits=logits).sample().numpy()


def evaluate_class_policy(cfg, cls, agent, eval_seeds, greedy: bool) -> np.ndarray:
    torch.manual_seed(12345)
    env = _vec(cfg, cls, len(eval_seeds), iter(eval_seeds), False, np.random.default_rng(12345))
    obs = env.observe()
    while env.active.any():
        obs, *_ = env.step(_act(agent, obs, greedy))
    return env.dist.copy()


def knn_r2(X, y, k: int = 10, folds: int = 5, rng=None) -> float:
    rng = rng if rng is not None else np.random.default_rng(0)
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    idx = rng.permutation(len(y))
    pred = np.empty_like(y, dtype=float)
    for fold in np.array_split(idx, folds):
        train = np.setdiff1d(idx, fold)
        sq = (X ** 2).sum(1)
        d = sq[fold, None] + sq[None, train] - 2.0 * X[fold] @ X[train].T   # no (n, m, D) tensor
        nn = np.argpartition(d, k, axis=1)[:, :k]
        pred[fold] = y[train][nn].mean(1)
    return float(1.0 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def speed_decoding_r2(cfg, cls, agent, seeds, n_points: int = 4000) -> float:
    """How well the class's own observation predicts the true speed, over
    states its best policy visits (spec §4.2 item 3)."""
    torch.manual_seed(54321)
    rng = np.random.default_rng(54321)
    env = _vec(cfg, cls, len(seeds), iter(seeds), False, rng)
    X, y = [], []
    obs = env.observe()
    while env.active.any():
        live = env.active.copy()
        X.append(obs[live]); y.append(env.v[live].copy())
        obs, *_ = env.step(_act(agent, obs, False))
    X, y = np.concatenate(X), np.concatenate(y)
    take = rng.choice(len(y), size=min(n_points, len(y)), replace=False)
    return knn_r2(X[take].astype(np.float64), y[take], rng=rng)
