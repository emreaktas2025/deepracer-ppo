import pytest
import torch

import benchmarks.train as bt
from benchmarks.train import (
    BenchResult, _gru_chunks, _gru_chunk_terms, _gru_update,
    final_window_mean_return, gru_segments, train_benchmark,
)
from src.ppo_core import PPOConfig
from testbed.recurrent_policy import GRUActorCritic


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
    # Because each chunk's own length equals minibatch_size, the greedy
    # minibatch grouping in _gru_update ends a minibatch as soon as it adds
    # one chunk (count reaches minibatch_size immediately) -- so every
    # minibatch is exactly one chunk, giving a step count of
    # len(chunks) * num_epochs deterministically, independent of shuffle
    # order.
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


def test_gru_recompute_matches_rollout_logprobs_before_any_update():
    # At the very start of any update's first epoch, before any optimiser
    # step of that update has run, recomputing every chunk's log-prob from
    # its stored pre-step hidden must reproduce the rollout-time log-prob the
    # buffer recorded (up to floating point: the rollout computed it with a
    # full-batch-across-envs GRU call, the recompute with a per-chunk
    # sequence call -- same math, different op order). Run several updates of
    # CartPole so later updates carry a nonzero rollout-start hidden (an env
    # column that hadn't terminated by the end of the previous update's
    # rollout) and so some chunks start mid-rollout at an episode boundary.
    torch.set_num_threads(1)
    torch.manual_seed(0)
    diffs = []
    saw_nonzero_start_hidden = {'flag': False}
    orig_update = bt._gru_update

    def probing_update(agent, optimizer, buf, adv, ret, cfg):
        with torch.no_grad():
            for chunk in bt._gru_chunks(buf['dones'], cfg.minibatch_size):
                b, s, e = chunk
                if buf['hiddens'][s, b].abs().sum() > 0:
                    saw_nonzero_start_hidden['flag'] = True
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
    assert max(diffs) < 1e-5


@pytest.mark.slow
def test_full_cartpole_reaches_the_zoo_gate():
    torch.set_num_threads(2)
    r = train_benchmark('CartPole-v1', 'full', seed=0)
    assert final_window_mean_return(r, 100_000) >= 450.0
