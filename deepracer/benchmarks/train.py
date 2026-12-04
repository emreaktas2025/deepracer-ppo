"""
PPO on the velocity-masked benchmarks (Revision 8 spec §5, §0.6), driving the
study's PPO core with the zoo hyperparameters, separate actor/critic, and
value-loss clipping off. Time-outs bootstrap from the pre-reset final
observation; terminations do not.

Per-run env seeds are spaced by `seed * 1_000_003` (my choice, not
the zoo recipe): `ListVecEnv` resets env i for its k-th time with
`seed + i + B*k`, so two runs whose base seeds differ by less than roughly
`B * (n_resets)` would otherwise draw overlapping reset-seed streams once
each run has done ~60 resets. Multiplying by a large prime keeps every run's
stream disjoint from every other run's, however many resets either does.

Known, deliberately-unfixed divergences from the SB3 zoo recipe this trainer
otherwise matches:

- The lr/clip schedule is keyed off the update *index* (`frac = 1 -
  update/n_updates`), not off timesteps already collected the way SB3's
  `progress_remaining` is. SB3 updates `progress_remaining` after collecting
  each rollout and before calling `train()`, so SB3's update `u` (0-indexed)
  trains at `frac = 1 - (u+1)/n_updates` -- already below 1.0 at `u=0`. This
  trainer's update `u` instead trains at `frac = 1 - u/n_updates`: it starts
  at exactly 1.0 and only reaches `1/n_updates` at the final update rather
  than decaying toward 0 the way SB3's does -- one update "late" relative to
  SB3's own schedule. That is 1/n_updates of training run at a
  laxer-than-intended clip/lr: CartPole 1/390 = 0.26%, Acrobot 1/244 =
  0.41%, LunarLander 1/61 = 1.64%.
- `n_updates = total // (T*B)` floors rather than ceils, so the run stops
  slightly under the requested `total_timesteps` rather than slightly over:
  CartPole runs 99,840 of 100,000 (160 steps short, 0.16%), Acrobot 999,424
  of 1,000,000 (576 short, 0.058%), LunarLander 999,424 of 1,000,000 (576
  short, 0.058%). Negligible either way, and consistent with
  `final_window_mean_return`'s step-indexed window rather than an
  episode-count window.
- `reward_normalize=True` (the gate fallback) does not normalize *only*
  reward: `ListVecEnv`'s `normalize` flag controls observation and reward
  normalization together as a single switch (see `benchmarks/vec.py`), so
  forcing it on also turns on observation normalization -- exactly what the
  Acrobot zoo recipe already does by default (`zoo['normalize'] = True`).

The reset study adds one dial, `reset_leak` (see `episode_end_inputs` and
analysis/reset_theory.py), and `channel`, which keeps one of the leak's two parts
(`keep_channel`). At a leak of 0 this trainer is unchanged.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.distributions import Categorical

from benchmarks.envs import ARMS, ENV_SPECS, make_env
from benchmarks.policy import SeparateMLPActorCritic
from benchmarks.vec import CLIP, EPS, ListVecEnv
from src.ppo_core import PPOConfig, compute_gae, ppo_update
from testbed.recurrent_policy import GRUActorCritic

# Evaluation env seeds start here, far above any training seed (training uses
# `seed * 1_000_003 + i` plus `n_envs * resets`), so eval episodes never replay
# a training reset.
EVAL_SEED_BASE = 10 ** 12


@dataclass
class BenchResult:
    episode_returns: list = field(default_factory=list)
    episode_lengths: list = field(default_factory=list)
    episode_end_steps: list = field(default_factory=list)
    global_steps: int = 0
    eval_returns: list = field(default_factory=list)
    # once per update, feed-forward arms only: the policy's entropy after the update, and the
    # critic's mean value over the first and over the last states of episodes in the rollout
    entropy: list = field(default_factory=list)
    start_values: list = field(default_factory=list)
    end_values: list = field(default_factory=list)


def final_window_mean_return(result: BenchResult, total_timesteps: int, fraction: float = 0.1) -> float:
    threshold = (1.0 - fraction) * total_timesteps
    window = [r for r, s in zip(result.episode_returns, result.episode_end_steps) if s >= threshold]
    if not window:
        window = result.episode_returns[-1:]
    return float(np.mean(window))


def bootstrap_timeouts(rew: torch.Tensor, te: np.ndarray, tr: np.ndarray, v_final_fn, gamma: float) -> torch.Tensor:
    """Add `gamma * V(final_obs)` to the reward of every env that timed out
    (`truncated & ~terminated`) and to no other: a termination is a true end
    (no bootstrap), and a step that is both terminated and truncated counts
    as terminated. `v_final_fn(mask)` returns the values of the pre-reset
    final observations of the envs selected by the boolean `mask`; it is only
    called when at least one env timed out. Modifies `rew` in place and
    returns it.
    """
    timeout = tr & ~te
    if timeout.any():
        with torch.no_grad():
            v_final = v_final_fn(timeout).reshape(-1)
        rew[torch.tensor(timeout)] += gamma * v_final
    return rew


LEAK_AT = ('all', 'terminations')


def episode_end_inputs(rew: torch.Tensor, te: np.ndarray, tr: np.ndarray, v_final_fn, gamma: float,
                       leak: float = 0.0, leak_at: str = 'all') -> tuple[torch.Tensor, torch.Tensor]:
    """What GAE is given at an episode end: (reward, done flag for the next step).

    `leak` mixes the correct trainer (0) with the one that clears the done flag after a reset
    (1). At an ending where the leak applies, the flag is `1 - leak`, so GAE takes `leak` of
    the next episode's first value and of its advantage. `leak_at` says where it applies:

      'all'           every episode end, as in the bug. A time-out then bootstraps
                      `1 - leak` of the cut-off state's value and `leak` of the start state's.
      'terminations'  real endings only. Time-outs keep the correct bootstrap.

    At leak 0 both are the trainer as it was: time-outs bootstrap from the cut-off state
    (`bootstrap_timeouts`) and the flag after any ending is 1. Modifies `rew` in place.
    """
    everywhere = leak_at == 'all'
    rew = bootstrap_timeouts(rew, te, tr, v_final_fn, gamma * (1.0 - leak) if everywhere else gamma)
    done = torch.tensor(te | tr, dtype=torch.float32)
    leaking = done if everywhere else torch.tensor(te, dtype=torch.float32)
    return rew, done - leak * leaking


CHANNELS = ('both', 'value', 'trace')


def keep_channel(channel: str, rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor,
                 last_value: torch.Tensor, last_done: torch.Tensor, leaked: torch.Tensor,
                 last_leaked: torch.Tensor, gamma: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep one of the two things the leak does at an ending: (rewards, dones, last_done) for GAE.

    With flag `1 - leak`, GAE gives the last step of an episode two things from the next one:
    `leak * gamma * V(start)` in its TD error (the value channel), and `leak * gamma * lambda`
    times the next episode's advantage (the trace channel). `leaked` is laid out like `dones`
    and holds the leak at each ending: 1 minus the flag where an episode ended, else 0.

      'value'  pay the start value as reward and restore the flag to 1, so nothing is carried back
      'trace'  keep the flag and take the start value back out of the reward
      'both'   the leak as it is

    Only meaningful where the leak applies at real endings ('terminations'): at a time-out
    the leak also removes part of the cut-off state's value, which is neither channel.
    """
    if channel == 'both':
        return rewards, dones, last_done
    start_value = gamma * torch.cat([leaked[1:], last_leaked[None]]) * torch.cat([values[1:], last_value[None]])
    if channel == 'value':
        return rewards + start_value, dones + leaked, last_done + last_leaked
    return rewards - start_value, dones, last_done


def gru_segments(done_col: torch.Tensor) -> list[tuple[int, int]]:
    n = done_col.shape[0]
    starts = [0] + [t for t in range(1, n) if done_col[t] > 0.5]
    return list(zip(starts, starts[1:] + [n]))


def _gru_chunks(dones: torch.Tensor, batch_size: int) -> list[tuple[int, int, int]]:
    """Cut every env column into contiguous, done-free chunks of at most
    `batch_size` steps (sb3-contrib's RecurrentPPO recipe): split first at
    episode starts (`gru_segments`), then again every `batch_size` steps
    within each episode-start-free segment. `dones`: (T, B). Returns (b, s,
    e) triples -- env column, start, end -- that partition every (t, b) in
    `dones` exactly once, so every rollout step is trained on exactly once
    per epoch regardless of how the chunks are later grouped into
    minibatches.
    """
    T, B = dones.shape
    chunks = []
    for b in range(B):
        for s, e in gru_segments(dones[:, b]):
            for cs in range(s, e, batch_size):
                chunks.append((b, cs, min(cs + batch_size, e)))
    return chunks


def _gru_chunk_terms(agent, buf, chunk: tuple[int, int, int]):
    """Recompute (log_prob, entropy, value) for one (b, s, e) chunk by
    replaying it from its own stored pre-step hidden state
    (`buf['hiddens'][s, b]`), which was already zeroed at episode starts
    during rollout collection -- so no hidden state crosses an episode
    boundary, and only the steps in this one chunk carry gradient, which is
    exactly what lets chunks be regrouped into minibatches smaller than a
    whole segment.
    """
    b, s, e = chunk
    h = buf['hiddens'][s, b].view(1, 1, -1)
    lat = agent.forward_sequence(buf['obs'][s:e, b].unsqueeze(0), h)
    dist = Categorical(logits=agent.actor(lat))
    log_prob = dist.log_prob(buf['actions'][s:e, b])
    value = agent.critic(lat).squeeze(-1)
    return log_prob, dist.entropy(), value


def _gru_group_chunks(chunks: list[tuple[int, int, int]], batch_size: int) -> list[list[tuple[int, int, int]]]:
    """Group a (shuffled) chunk list into minibatches of about `batch_size`
    steps each, best-fit: keep adding chunks to the current minibatch as
    long as doing so moves its running step count no further from
    `batch_size` than stopping now would; otherwise close the minibatch and
    start a new one with that chunk. (A naive "keep adding until count >=
    batch_size" rule overshoots by up to almost a whole chunk every time,
    which at Acrobot/LunarLander shapes gave noticeably fewer minibatches --
    and so fewer optimiser steps -- than the MLP arms' `ceil(N/batch_size)`;
    this rule tracks that target much more closely.) The very first chunk of
    a new minibatch is always accepted, so a chunk longer than `batch_size`
    (which `_gru_chunks` never produces, since it splits at `batch_size` too)
    still forms a minibatch on its own rather than looping forever.
    """
    groups: list[list[tuple[int, int, int]]] = []
    idx = 0
    while idx < len(chunks):
        mb: list[tuple[int, int, int]] = []
        count = 0
        while idx < len(chunks):
            length = chunks[idx][2] - chunks[idx][1]
            if mb and abs(count + length - batch_size) > abs(count - batch_size):
                break
            mb.append(chunks[idx])
            count += length
            idx += 1
        groups.append(mb)
    return groups


def _gru_update(agent, optimizer, buf, adv, ret, cfg: PPOConfig) -> None:
    """RecurrentPPO-style minibatch PPO for the GRU arm: chunk each env
    column at episode starts and at `cfg.minibatch_size` steps (computed
    once per update, not once per epoch), then each epoch shuffle the chunk
    list and best-fit group chunks into minibatches of about
    `cfg.minibatch_size` steps (`_gru_group_chunks`), taking one optimiser
    step per minibatch. This is what gives the GRU arm the same
    gradient-step count per update as the MLP arms' `ppo_update`
    minibatching, rather than one full-batch step per epoch regardless of
    `minibatch_size`.
    """
    # This path implements the unclipped value loss only (the zoo/SB3 default
    # the benchmark tier uses); refuse a config that asks for clipping rather
    # than silently ignoring it.
    assert not cfg.clip_value_loss
    chunks = _gru_chunks(buf['dones'], cfg.minibatch_size)
    if not cfg.normalize_advantage_per_minibatch and adv.numel() > 1:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    for _ in range(cfg.num_epochs):
        order = [chunks[i] for i in torch.randperm(len(chunks))]
        for mb_chunks in _gru_group_chunks(order, cfg.minibatch_size):
            lps, ents, vals, old_lps, advs, rets = [], [], [], [], [], []
            for chunk in mb_chunks:
                b, s, e = chunk
                lp, ent, v = _gru_chunk_terms(agent, buf, chunk)
                lps.append(lp); ents.append(ent); vals.append(v)
                old_lps.append(buf['logprobs'][s:e, b])
                advs.append(adv[s:e, b]); rets.append(ret[s:e, b])
            new_lp, ent, new_v = torch.cat(lps), torch.cat(ents), torch.cat(vals)
            old_lp, mb_ret = torch.cat(old_lps), torch.cat(rets)
            mb_adv = torch.cat(advs)
            if cfg.normalize_advantage_per_minibatch and mb_adv.numel() > 1:
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
            ratio = (new_lp - old_lp).exp()
            pl = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)).mean()
            vl = 0.5 * ((new_v - mb_ret) ** 2).mean()
            loss = pl - cfg.ent_coef * ent.mean() + cfg.vf_coef * vl
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
            optimizer.step()


def evaluate_policy(name: str, arm: str, agent, obs_rms, seed: int, n_episodes: int,
                    spec: dict | None = None) -> list[float]:
    """The zoo's `benchmark.md` score: the FINAL policy, run deterministically
    (argmax of the logits) for exactly `n_episodes` complete episodes, raw
    (unnormalised) returns. Episode k uses a fresh env built and reset with
    `EVAL_SEED_BASE + seed * 1_000_003 + k`, disjoint from every training
    seed. `obs_rms` is the training run's final observation statistics (or
    None when the run did not normalise); it is applied frozen -- never
    updated here -- and clipped to +-CLIP exactly as `ListVecEnv` does in
    training. The GRU arm carries its hidden state within an episode and
    starts each episode from zero.
    """
    gru = ARMS[arm]['policy'] == 'gru'
    returns = []
    with torch.no_grad():
        for k in range(n_episodes):
            ep_seed = EVAL_SEED_BASE + seed * 1_000_003 + k
            env = make_env(name, arm, ep_seed, spec)
            raw, _ = env.reset(seed=ep_seed)
            hidden = agent.initial_state() if gru else None
            ret, done = 0.0, False
            while not done:
                raw = np.asarray(raw, np.float32)[None]
                if obs_rms is not None:
                    raw = np.clip((raw - obs_rms.mean) / np.sqrt(obs_rms.var + EPS), -CLIP, CLIP)
                x = torch.tensor(raw.astype(np.float32))
                if gru:
                    latent, hidden = agent.step(x, hidden)
                    logits = agent.actor(latent)
                else:
                    logits = agent.logits(x)
                raw, r, te, tr, _ = env.step(int(logits.argmax(-1)[0]))
                ret += float(r)
                done = te or tr
            env.close()
            returns.append(ret)
    return returns


def start_and_end_values(values: torch.Tensor, started: torch.Tensor, last_started: torch.Tensor) -> tuple:
    """The critic's mean value over the first states of episodes and over their last states, in
    one rollout; None where there are none. `started` is laid out like `dones`."""
    first = started > 0.5
    last = torch.cat([first[1:], last_started[None] > 0.5])
    mean = lambda mask: float(values[mask].mean()) if bool(mask.any()) else None      # noqa: E731
    return mean(first), mean(last)


def _gae_inputs(channel, st, last_value, last_done, last_leaked, gamma):
    rewards, dones, last_done = keep_channel(channel, st['rewards'], st['values'], st['dones'], last_value,
                                             last_done, st['leaked'], last_leaked, gamma)
    return rewards, st['values'], dones, last_value, last_done


def train_benchmark(name: str, arm: str, seed: int, total_timesteps: int | None = None,
                    reward_normalize: bool | None = None, eval_episodes: int = 0, *,
                    reset_leak: float = 0.0, leak_at: str = 'all', channel: str = 'both',
                    spec: dict | None = None) -> BenchResult:
    """`spec` replaces the `ENV_SPECS[name]` entry, for environments outside the registered
    grid. `reset_leak` and `leak_at` are described in `episode_end_inputs`, `channel` in
    `keep_channel`."""
    if not 0.0 <= reset_leak <= 1.0 or leak_at not in LEAK_AT:
        raise ValueError(f'reset_leak must be in [0, 1] and leak_at one of {LEAK_AT}')
    if channel not in CHANNELS or (channel != 'both' and leak_at != 'terminations'):
        raise ValueError(f"channel must be one of {CHANNELS}, and one channel alone needs leak_at='terminations'")
    spec = ENV_SPECS[name] if spec is None else spec
    z, a = spec['zoo'], ARMS[arm]
    if a['policy'] == 'gru' and reset_leak != 0.0:
        raise NotImplementedError('the recurrent update splits sequences on the done flag; no leak there')
    total = int(total_timesteps if total_timesteps is not None else z['n_timesteps'])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    B, T = z['n_envs'], z['n_steps']
    normalize = z['normalize'] if reward_normalize is None else (z['normalize'] or reward_normalize)
    vec = ListVecEnv([make_env(name, arm, seed * 1_000_003 + i, spec) for i in range(B)], seed=seed * 1_000_003,
                     normalize=normalize, gamma=z['gamma'])
    obs_dim = vec.envs[0].observation_space.shape[0]
    n_act = vec.envs[0].action_space.n
    gru = a['policy'] == 'gru'
    agent = GRUActorCritic(obs_dim, n_act, hidden=z['hidden']) if gru else \
        SeparateMLPActorCritic(obs_dim, n_act, hidden=z['hidden'])
    optimizer = torch.optim.Adam(agent.parameters(), lr=z['learning_rate'], eps=1e-5)
    result = BenchResult()
    obs = torch.tensor(vec.reset())
    next_done = next_leaked = torch.zeros(B)
    hidden = torch.zeros(1, B, z['hidden']) if gru else None
    n_updates = max(1, total // (T * B))
    # SB3's PPO value loss is F.mse_loss(...) with no 1/2 factor, while
    # ppo_core's value loss keeps an explicit 0.5x on *both* its clipped and
    # unclipped paths (matching the original DeepRacer update rule -- see
    # src/ppo_core.py). This trainer always passes clip_value_loss=False, so
    # it is specifically the unclipped path's 0.5x being cancelled here.
    # Doubling vf_coef cancels it so the *effective* value-loss weight in the
    # total loss matches the zoo's vf_coef exactly. Used for both arms: the
    # GRU update below reuses this same cfg.vf_coef (and applies its own
    # matching 0.5x, see _gru_update).
    vf_coef = 2 * z['vf_coef']
    for update in range(n_updates):
        frac = 1.0 - update / n_updates
        optimizer.param_groups[0]['lr'] = z['learning_rate'] * (frac if z['lr_linear'] else 1.0)
        clip = z['clip_range'] * (frac if z['clip_linear'] else 1.0)
        buf = {k: [] for k in ('obs', 'actions', 'logprobs', 'rewards', 'dones', 'values', 'leaked')}
        if gru:
            buf['hiddens'] = []
        for _ in range(T):
            if gru:
                buf['hiddens'].append(hidden.squeeze(0))  # pre-step hidden, (B, H)
            with torch.no_grad():
                if gru:
                    action, logp, value, new_hidden = agent.act(obs, hidden)
                else:
                    action, logp, _, value = agent.get_action_and_value(obs)
            nobs, rew, te, tr, final_obs, eps = vec.step(action.numpy())
            rew, flag = episode_end_inputs(
                torch.tensor(rew, dtype=torch.float32), te, tr,
                lambda m: (agent.value_of(torch.tensor(final_obs[m]), new_hidden[:, torch.tensor(m)]) if gru
                           else agent.get_value(torch.tensor(final_obs[m]))),
                z['gamma'], reset_leak, leak_at)
            for k, v in (('obs', obs), ('actions', action), ('logprobs', logp), ('rewards', rew),
                         ('dones', next_done), ('values', value.reshape(-1)), ('leaked', next_leaked)):
                buf[k].append(v)
            result.global_steps += B
            for e in eps:
                result.episode_returns.append(e['ret']); result.episode_lengths.append(e['length'])
                result.episode_end_steps.append(result.global_steps)
            if gru:
                hidden = new_hidden * (1.0 - flag).view(1, B, 1)       # zero state at episode starts
            obs, next_done, next_leaked = torch.tensor(nobs), flag, torch.tensor(te | tr, dtype=torch.float32) - flag
        with torch.no_grad():
            last_value = (agent.value_of(obs, hidden) if gru else agent.get_value(obs)).reshape(-1)
        st = {k: torch.stack(v) for k, v in buf.items()}
        adv, ret = compute_gae(*_gae_inputs(channel, st, last_value, next_done, next_leaked, z['gamma']),
                               z['gamma'], z['gae_lambda'])
        cfg = PPOConfig(clip_coef=clip, ent_coef=z['ent_coef'], vf_coef=vf_coef,
                        max_grad_norm=z['max_grad_norm'], num_epochs=z['n_epochs'],
                        minibatch_size=z['batch_size'], clip_value_loss=False,
                        normalize_advantage_per_minibatch=True)
        if gru:
            _gru_update(agent, optimizer, st, adv, ret, cfg)
        else:
            stats = ppo_update(agent, optimizer, {
                'obs': st['obs'].reshape(T * B, -1), 'actions': st['actions'].reshape(-1),
                'logprobs': st['logprobs'].reshape(-1), 'advantages': adv.reshape(-1),
                'returns': ret.reshape(-1), 'values': st['values'].reshape(-1)}, cfg)
            result.entropy.append(stats['entropy'])
            start, end = start_and_end_values(st['values'], st['dones'] + st['leaked'], next_done + next_leaked)
            result.start_values.append(start); result.end_values.append(end)
    if eval_episodes > 0:
        result.eval_returns = evaluate_policy(name, arm, agent, vec.obs_rms if normalize else None,
                                              seed, eval_episodes, spec)
    return result
