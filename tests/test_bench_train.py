import pytest
import torch

from benchmarks.train import BenchResult, final_window_mean_return, gru_segments, train_benchmark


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


@pytest.mark.slow
def test_full_cartpole_reaches_the_zoo_gate():
    torch.set_num_threads(2)
    r = train_benchmark('CartPole-v1', 'full', seed=0)
    assert final_window_mean_return(r, 100_000) >= 450.0
