import dataclasses
import math

import numpy as np
import pytest
import torch

import benchmarks.train as bt
from benchmarks.train import (
    BenchResult, _gru_chunks, _gru_chunk_terms, _gru_group_chunks, _gru_update,
    final_window_mean_return, gru_segments, train_benchmark,
)
from src.ppo_core import PPOConfig
from testbed.recurrent_policy import GRUActorCritic


def _synthetic_dones(T: int, B: int, mean_len: float, seed: int) -> torch.Tensor:
    """A (T, B) done matrix with, per env column, independent episode
    lengths drawn from an exponential distribution with the given mean
    (rounded to whole steps, minimum 1) -- unlike a fixed length, this gives
    chunk lengths that vary within and across columns, which is what
    exercises the minibatch grouper's bin-packing fragmentation."""
    rng = np.random.default_rng(seed)
    dones = torch.zeros(T, B)
    for b in range(B):
        cur = 0
        while cur < T:
            length = max(1, int(round(rng.exponential(mean_len))))
            cur += length
            if cur < T:
                dones[cur, b] = 1.0
    return dones


def test_final_window_uses_steps_not_episodes():
    r = BenchResult(episode_returns=[1.0, 5.0, 9.0], episode_end_steps=[100, 950, 1000], global_steps=1000)
    assert final_window_mean_return(r, 1000) == pytest.approx(7.0)


def test_gru_segments_split_at_episode_starts():
    # dones[t] == 1 marks the first obs of a new episode (it starts a segment)
    assert gru_segments(torch.tensor([0., 0., 1., 0., 1., 0.])) == [(0, 2), (2, 4), (4, 6)]
    assert gru_segments(torch.tensor([1., 0., 0.])) == [(0, 3)]


@pytest.mark.parametrize('arm', ['full', 'masked_k4_shuffled', 'masked_gru'])
def test_smoke_runs_and_records_episodes(arm):
    torch.set_num_threads(1)
    r = train_benchmark('CartPole-v1', arm, seed=0, total_timesteps=2048)
    assert r.global_steps >= 2048 and len(r.episode_returns) > 0
    assert len(r.episode_returns) == len(r.episode_end_steps)


def test_seeds_are_reproducible():
    torch.set_num_threads(1)
    a = train_benchmark('CartPole-v1', 'masked_k2', seed=3, total_timesteps=1024)
    b = train_benchmark('CartPole-v1', 'masked_k2', seed=3, total_timesteps=1024)
    assert a.episode_returns == b.episode_returns


def test_gru_chunks_split_at_episode_starts_and_batch_size():
    # T=6, B=2. Column 0: dones = [0,0,1,0,1,0] -> segments (0,2),(2,4),(4,6),
    # each already <= batch_size=3, so one chunk per segment. Column 1: dones
    # = [1,0,0,0,0,0] -> a single segment (0,6) (the leading 1 just marks the
    # buffer's own first step, not a mid-buffer split), split by batch_size=3
    # into (0,3) and (3,6).
    dones = torch.tensor([
        [0., 1.],
        [0., 0.],
        [1., 0.],
        [0., 0.],
        [1., 0.],
        [0., 0.],
    ])
    chunks = _gru_chunks(dones, batch_size=3)
    assert set(chunks) == {(0, 0, 2), (0, 2, 4), (0, 4, 6), (1, 0, 3), (1, 3, 6)}
    # Every (t, b) is covered exactly once.
    covered = sorted((t, b) for b, s, e in chunks for t in range(s, e))
    expected = sorted((t, b) for t in range(6) for b in range(2))
    assert covered == expected


def test_gru_update_takes_one_optimizer_step_per_chunk_when_chunks_equal_batch_size():
    # T=6, B=1, no episode boundaries in this buffer -> a single segment
    # (0, 6), split by batch_size=2 into exactly 3 chunks of length 2 each.
    # This is a degenerate case for the grouper (every chunk is already
    # exactly batch_size), so it does not exercise bin-packing fragmentation
    # -- see test_gru_group_chunks_stays_within_10pct_of_ceil_steps below for
    # that. What it does pin down: with every chunk's own length equal to
    # minibatch_size, _gru_group_chunks's best-fit rule closes a minibatch
    # right after its first chunk (adding a second chunk would move the
    # running count's distance from minibatch_size from 0 to minibatch_size,
    # which is strictly worse) -- so every minibatch is exactly one chunk,
    # giving a step count of len(chunks) * num_epochs deterministically,
    # independent of shuffle order.
    torch.manual_seed(0)
    T, B, H, batch_size, n_epochs = 6, 1, 4, 2, 5
    agent = GRUActorCritic(obs_dim=3, n_actions=2, hidden=H)
    optimizer = torch.optim.Adam(agent.parameters(), lr=1e-3)
    calls = {'n': 0}
    real_step = optimizer.step

    def counting_step(*a, **kw):
        calls['n'] += 1
        return real_step(*a, **kw)

    optimizer.step = counting_step

    buf = {
        'obs': torch.randn(T, B, 3),
        'actions': torch.randint(0, 2, (T, B)),
        'logprobs': torch.randn(T, B),
        'dones': torch.zeros(T, B),
        'hiddens': torch.zeros(T, B, H),
    }
    adv = torch.randn(T, B)
    ret = torch.randn(T, B)
    cfg = PPOConfig(clip_coef=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
                     num_epochs=n_epochs, minibatch_size=batch_size,
                     clip_value_loss=False, normalize_advantage_per_minibatch=True)

    _gru_update(agent, optimizer, buf, adv, ret, cfg)

    chunks = _gru_chunks(buf['dones'], batch_size)
    assert len(chunks) == 3
    assert calls['n'] == len(chunks) * n_epochs == 15


@pytest.mark.parametrize('mean_len', [15, 40, 150])
def test_gru_group_chunks_stays_within_10pct_of_ceil_steps_over_batch_size(mean_len):
    # Acrobot shape (T=256, B=16, batch_size=64): ceil(N/batch_size) = 64 is
    # exactly how many minibatches/epoch the MLP arms take via
    # ppo_core.ppo_update -- the step count the GRU arm
    # is required to match. Mixed chunk lengths (unlike the
    # single-episode-length test above) exercise real bin-packing
    # fragmentation: the old "keep adding until count >= batch_size" rule
    # gave 0.766-0.891x this target at these three mean lengths (measured
    # directly, see the fix-round-2 report); this asserts the current
    # best-fit rule stays within +-10%.
    T, B, batch_size = 256, 16, 64
    target = math.ceil(T * B / batch_size)
    dones = _synthetic_dones(T, B, mean_len, seed=mean_len)
    chunks = _gru_chunks(dones, batch_size)
    torch.manual_seed(0)
    order = [chunks[i] for i in torch.randperm(len(chunks))]
    n_minibatches = len(_gru_group_chunks(order, batch_size))
    assert n_minibatches == pytest.approx(target, rel=0.10)


def test_gru_recompute_matches_rollout_logprobs_before_any_update():
    # At the very start of any update's first epoch, before any optimiser
    # step of that update has run, recomputing every chunk's log-prob from
    # its stored pre-step hidden must reproduce the rollout-time log-prob the
    # buffer recorded (up to floating point: the rollout computed it with a
    # full-batch-across-envs GRU call, the recompute with a per-chunk
    # sequence call -- same math, different op order). Run several updates of
    # CartPole so later updates carry a nonzero rollout-start hidden (an env
    # column that hadn't terminated by the end of the previous update's
    # rollout) and so some chunks start mid-rollout at an episode boundary
    # (asserted below, not just assumed).
    torch.set_num_threads(1)
    torch.manual_seed(0)
    diffs = []
    saw_nonzero_start_hidden = {'flag': False}
    saw_mid_rollout_episode_start = {'flag': False}
    orig_update = bt._gru_update

    def probing_update(agent, optimizer, buf, adv, ret, cfg):
        with torch.no_grad():
            for chunk in bt._gru_chunks(buf['dones'], cfg.minibatch_size):
                b, s, e = chunk
                if buf['hiddens'][s, b].abs().sum() > 0:
                    saw_nonzero_start_hidden['flag'] = True
                if s > 0 and buf['dones'][s, b] > 0.5:
                    saw_mid_rollout_episode_start['flag'] = True
                lp, _, _ = _gru_chunk_terms(agent, buf, chunk)
                diffs.append((lp - buf['logprobs'][s:e, b]).abs().max().item())
        return orig_update(agent, optimizer, buf, adv, ret, cfg)

    bt._gru_update = probing_update
    try:
        bt.train_benchmark('CartPole-v1', 'masked_gru', seed=1, total_timesteps=256 * 6)
    finally:
        bt._gru_update = orig_update

    assert len(diffs) > 0
    assert saw_nonzero_start_hidden['flag']
    assert saw_mid_rollout_episode_start['flag']
    assert max(diffs) < 1e-5


def test_gru_recompute_matches_rollout_logprobs_with_small_batch_size():
    # Same check as above, but forces minibatch_size down to 8 (well under
    # CartPole's zoo batch_size=256) so _gru_chunks actually splits within an
    # episode segment on batch_size alone -- a chunk starting at s > 0 where
    # buf['dones'][s, b] is NOT set, i.e. not an episode start (asserted
    # below), which the zoo's own batch_size=256 never exercises since
    # CartPole episodes rarely reach 256 steps under a training policy.
    torch.set_num_threads(1)
    torch.manual_seed(0)
    diffs = []
    saw_batch_size_only_split = {'flag': False}
    orig_update = bt._gru_update

    def probing_update(agent, optimizer, buf, adv, ret, cfg):
        small_cfg = dataclasses.replace(cfg, minibatch_size=8)
        with torch.no_grad():
            for chunk in bt._gru_chunks(buf['dones'], small_cfg.minibatch_size):
                b, s, e = chunk
                if s > 0 and buf['dones'][s, b] <= 0.5:
                    saw_batch_size_only_split['flag'] = True
                lp, _, _ = _gru_chunk_terms(agent, buf, chunk)
                diffs.append((lp - buf['logprobs'][s:e, b]).abs().max().item())
        return orig_update(agent, optimizer, buf, adv, ret, small_cfg)

    bt._gru_update = probing_update
    try:
        bt.train_benchmark('CartPole-v1', 'masked_gru', seed=1, total_timesteps=256 * 3)
    finally:
        bt._gru_update = orig_update

    assert len(diffs) > 0
    assert saw_batch_size_only_split['flag']
    assert max(diffs) < 1e-5


@pytest.mark.slow
def test_full_cartpole_reaches_the_zoo_gate():
    torch.set_num_threads(2)
    r = train_benchmark('CartPole-v1', 'full', seed=0)
    assert final_window_mean_return(r, 100_000) >= 450.0


# --- deterministic evaluation of the final policy (the gate metric) ---

def _fresh_agent(name, arm):
    from benchmarks.envs import ENV_SPECS, make_env
    from benchmarks.policy import SeparateMLPActorCritic
    env = make_env(name, arm, 0)
    obs_dim, n_act = env.observation_space.shape[0], env.action_space.n
    env.close()
    h = ENV_SPECS[name]['zoo']['hidden']
    torch.manual_seed(0)
    if bt.ARMS[arm]['policy'] == 'gru':
        return GRUActorCritic(obs_dim, n_act, hidden=h)
    return SeparateMLPActorCritic(obs_dim, n_act, hidden=h)


@pytest.mark.parametrize('arm', ['full', 'masked_k4_shuffled', 'masked_gru'])
def test_evaluate_policy_is_deterministic_and_runs_exactly_n_episodes(arm):
    torch.set_num_threads(1)
    agent = _fresh_agent('CartPole-v1', arm)
    a = bt.evaluate_policy('CartPole-v1', arm, agent, None, seed=2, n_episodes=4)
    b = bt.evaluate_policy('CartPole-v1', arm, agent, None, seed=2, n_episodes=4)
    assert len(a) == 4 and a == b
    assert all(isinstance(x, float) and x > 0 for x in a)


def test_evaluate_policy_resets_each_episode_with_its_own_eval_seed(monkeypatch):
    seen = []
    real_make_env = bt.make_env

    def spy_make_env(name, arm, seed, spec=None):
        env = real_make_env(name, arm, seed, spec)
        real_reset = env.reset

        def reset(**kw):
            seen.append((seed, kw.get('seed')))
            return real_reset(**kw)
        env.reset = reset
        return env

    monkeypatch.setattr(bt, 'make_env', spy_make_env)
    agent = _fresh_agent('CartPole-v1', 'full')
    bt.evaluate_policy('CartPole-v1', 'full', agent, None, seed=3, n_episodes=3)
    base = bt.EVAL_SEED_BASE + 3 * 1_000_003
    assert bt.EVAL_SEED_BASE == 10 ** 12
    assert seen == [(base + k, base + k) for k in range(3)]


def test_evaluate_policy_applies_frozen_obs_stats():
    from benchmarks.envs import make_env
    from benchmarks.vec import CLIP, EPS, RunningMeanStd
    rms = RunningMeanStd((4,))
    rms.update(np.random.default_rng(0).normal(0.3, 0.05, size=(64, 4)))
    before = (rms.mean.copy(), rms.var.copy(), rms.count)
    inputs = []

    class Spy(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def logits(self, x):
            inputs.append(x.clone())
            return self.inner.logits(x)

    agent = Spy(_fresh_agent('CartPole-v1', 'full'))
    bt.evaluate_policy('CartPole-v1', 'full', agent, rms, seed=0, n_episodes=2)
    assert np.array_equal(rms.mean, before[0]) and np.array_equal(rms.var, before[1])
    assert rms.count == before[2]
    raw, _ = make_env('CartPole-v1', 'full', bt.EVAL_SEED_BASE).reset(seed=bt.EVAL_SEED_BASE)
    expected = np.clip((raw - before[0]) / np.sqrt(before[1] + EPS), -CLIP, CLIP).astype(np.float32)
    assert torch.equal(inputs[0].reshape(-1), torch.tensor(expected))


@pytest.mark.parametrize('arm,reward_normalize', [('full', None), ('full', True), ('masked_gru', None)])
def test_train_benchmark_evaluates_after_training(monkeypatch, arm, reward_normalize):
    torch.set_num_threads(1)
    calls = []
    real = bt.evaluate_policy

    def spy(name, arm_, agent, obs_rms, seed, n_episodes, spec=None):
        calls.append((name, arm_, obs_rms, seed, n_episodes))
        return real(name, arm_, agent, obs_rms, seed, n_episodes, spec)

    monkeypatch.setattr(bt, 'evaluate_policy', spy)
    r = train_benchmark('CartPole-v1', arm, seed=1, total_timesteps=512,
                        reward_normalize=reward_normalize, eval_episodes=3)
    assert len(r.eval_returns) == 3 and len(calls) == 1
    name, arm_, obs_rms, seed, n = calls[0]
    assert (name, arm_, seed, n) == ('CartPole-v1', arm, 1, 3)
    assert (obs_rms is not None) == bool(reward_normalize)


def test_train_benchmark_skips_evaluation_by_default():
    torch.set_num_threads(1)
    r = train_benchmark('CartPole-v1', 'full', seed=0, total_timesteps=512)
    assert r.eval_returns == []


# --- time-out bootstrap: gamma * V(final_obs) only where truncated & ~terminated ---

def test_bootstrap_timeouts_only_on_truncation_without_termination():
    rew = torch.tensor([1.0, 1.0, 1.0, 1.0])
    te = np.array([True, False, True, False])     # terminated, time-out, both, neither
    tr = np.array([False, True, True, False])
    values = np.array([100.0, 7.0, 100.0, 100.0], np.float32)
    masks = []

    def v_final_fn(mask):
        masks.append(mask.copy())
        return torch.tensor(values[mask])

    out = bt.bootstrap_timeouts(rew, te, tr, v_final_fn, gamma=0.5)
    assert torch.equal(out, torch.tensor([1.0, 1.0 + 0.5 * 7.0, 1.0, 1.0]))
    assert len(masks) == 1 and masks[0].tolist() == [False, True, False, False]


def test_bootstrap_timeouts_skips_the_value_call_without_timeouts():
    rew = torch.tensor([1.0, 2.0])
    out = bt.bootstrap_timeouts(rew, np.array([True, False]), np.array([True, False]),
                                lambda m: pytest.fail('value queried without a time-out'), gamma=0.9)
    assert torch.equal(out, torch.tensor([1.0, 2.0]))


def test_gru_update_refuses_clipped_value_loss():
    agent = GRUActorCritic(obs_dim=3, n_actions=2, hidden=4)
    cfg = PPOConfig(clip_coef=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
                    num_epochs=1, minibatch_size=2, clip_value_loss=True)
    buf = {'obs': torch.randn(2, 1, 3), 'actions': torch.zeros(2, 1, dtype=torch.long),
           'logprobs': torch.zeros(2, 1), 'dones': torch.zeros(2, 1), 'hiddens': torch.zeros(2, 1, 4)}
    with pytest.raises(AssertionError):
        _gru_update(agent, torch.optim.Adam(agent.parameters()), buf, torch.zeros(2, 1), torch.zeros(2, 1), cfg)
