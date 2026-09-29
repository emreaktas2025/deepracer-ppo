import json

import pytest

import benchmarks.sweep as bsweep


@pytest.fixture
def gate_file(tmp_path, monkeypatch):
    (tmp_path / 'benchmark_gate.json').write_text(json.dumps({
        'CartPole-v1': {'passed': True, 'dropped': False, 'variant_used': 'zoo'},
        'Acrobot-v1': {'passed': True, 'dropped': False, 'variant_used': 'zoo'},
        'LunarLander-v3': {'passed': False, 'dropped': True, 'variant_used': None},
    }))
    monkeypatch.setattr(bsweep, 'RESULTS', tmp_path)
    return tmp_path


def test_grid_skips_dropped_envs_and_covers_every_arm(gate_file):
    grid = bsweep.build_grid()
    assert len(grid) == 2 * 7 * 10
    assert {g[0] for g in grid} == {'CartPole-v1', 'Acrobot-v1'}
    assert {g[1] for g in grid} == {'full', 'masked_k1', 'masked_k2', 'masked_k4',
                                    'masked_k4_repeated', 'masked_k4_shuffled', 'masked_gru'}


def test_non_dry_run_calls_the_guard_first(gate_file, monkeypatch):
    def refuse():
        raise SystemExit('prereg-v8 missing')
    monkeypatch.setattr(bsweep, 'assert_preregistered', refuse)
    monkeypatch.setattr(bsweep, '_run', lambda job: pytest.fail('trained before the guard'))
    with pytest.raises(SystemExit, match='prereg-v8'):
        bsweep.main(['--workers', '1'])


def test_dry_run_needs_no_guard(gate_file, monkeypatch, capsys):
    monkeypatch.setattr(bsweep, 'assert_preregistered', lambda: pytest.fail('guard on dry run'))
    bsweep.main(['--dry-run'])
    assert '140 runs' in capsys.readouterr().out


def test_grid_refuses_a_gate_file_missing_an_env(tmp_path, monkeypatch):
    (tmp_path / 'benchmark_gate.json').write_text(json.dumps({
        'CartPole-v1': {'passed': True, 'dropped': False, 'variant_used': 'zoo'},
        'Acrobot-v1': {'passed': True, 'dropped': False, 'variant_used': 'zoo'},
    }))
    monkeypatch.setattr(bsweep, 'RESULTS', tmp_path)
    with pytest.raises(SystemExit, match='LunarLander-v3'):
        bsweep.build_grid()


def test_run_records_the_eval_return_descriptively(monkeypatch, tmp_path):
    import torch

    import benchmarks.train as bt
    calls = []

    def spy(name, arm, seed, **kw):
        calls.append(kw)
        return bt.BenchResult(episode_returns=[10.0, 20.0], episode_end_steps=[5, kw['total_timesteps']],
                              global_steps=kw['total_timesteps'], eval_returns=[30.0, 50.0])

    monkeypatch.setattr(bt, 'train_benchmark', spy)
    monkeypatch.setattr(torch, 'set_num_threads', lambda n: None)
    monkeypatch.setattr(bsweep, 'RAW', tmp_path)
    rec = bsweep._run(('CartPole-v1', 'masked_k2', 0, 'zoo'))
    assert calls[0]['eval_episodes'] == 50
    assert rec['final_window_return'] == 20.0 and rec['eval_return'] == 40.0
    assert rec['provenance']['eval_episodes'] == 50
