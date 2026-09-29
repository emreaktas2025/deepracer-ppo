import json

import pytest

import benchmarks.gate as gate


def test_gate_logic_and_negative_scores():
    assert gate.evaluate_env_gate([460.0, 470.0], 450.0)['passed'] is True
    assert gate.evaluate_env_gate([-85.0, -90.0], -80.8566)['passed'] is False
    assert gate.evaluate_env_gate([-75.0, -79.0], -80.8566)['passed'] is True


def test_fallback_order(monkeypatch, tmp_path):
    calls = []

    def fake_run(job):
        env, variant, seed, _ = job
        calls.append((env, variant))
        score = 470.0 if variant == 'rewnorm' else 100.0
        return {'eval_return': score, 'final_window_return': score}

    monkeypatch.setattr(gate, '_run', fake_run)
    monkeypatch.setattr(gate, 'RESULTS', tmp_path)
    gate.main(['--envs', 'CartPole-v1', '--workers', '1', '--serial'])
    out = json.loads((tmp_path / 'benchmark_gate.json').read_text())['CartPole-v1']
    assert out['variant_used'] == 'rewnorm' and out['passed'] and not out['dropped']
    assert [v for _, v in calls] == ['zoo'] * 5 + ['rewnorm'] * 5


def test_drop_after_both_variants_fail(monkeypatch, tmp_path):
    monkeypatch.setattr(gate, '_run', lambda job: {'eval_return': 0.0, 'final_window_return': 0.0})
    monkeypatch.setattr(gate, 'RESULTS', tmp_path)
    gate.main(['--envs', 'CartPole-v1', '--workers', '1', '--serial'])
    out = json.loads((tmp_path / 'benchmark_gate.json').read_text())['CartPole-v1']
    assert out['dropped'] and not out['passed'] and len(out['tried']) == 2


def test_cached_record_with_other_provenance_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(gate, 'RAW', tmp_path)
    (tmp_path / 'CartPole-v1__zoo__seed0.json').write_text(json.dumps(
        {'final_window_return': 500.0, 'provenance': {'budget': 1}}))
    with pytest.raises(SystemExit):
        gate._run(('CartPole-v1', 'zoo', 0, None))


def test_gate_metric_is_the_eval_return(monkeypatch, tmp_path):
    # final-window training return fails, the deterministic eval passes: the
    # gate must follow the eval return and pass on the zoo variant.
    monkeypatch.setattr(gate, '_run', lambda job: {'eval_return': 480.0, 'final_window_return': 100.0})
    monkeypatch.setattr(gate, 'RESULTS', tmp_path)
    gate.main(['--envs', 'CartPole-v1', '--serial'])
    out = json.loads((tmp_path / 'benchmark_gate.json').read_text())['CartPole-v1']
    assert out['variant_used'] == 'zoo' and out['passed']
    assert out['per_seed'] == [480.0] * 5
    assert out['tried'][0]['per_seed_final_window'] == [100.0] * 5


def test_acrobot_fallback_is_skipped_because_zoo_already_normalises(monkeypatch, tmp_path):
    calls = []

    def fake_run(job):
        calls.append(job[1])
        return {'eval_return': -500.0, 'final_window_return': -500.0}

    monkeypatch.setattr(gate, '_run', fake_run)
    monkeypatch.setattr(gate, 'RESULTS', tmp_path)
    gate.main(['--envs', 'Acrobot-v1', '--serial'])
    out = json.loads((tmp_path / 'benchmark_gate.json').read_text())['Acrobot-v1']
    assert calls == ['zoo'] * 5
    assert out['tried'][1] == {'variant': 'rewnorm', 'skipped': 'not applicable: zoo recipe already normalises'}
    assert out['dropped'] and not out['passed']


def test_partial_runs_merge_into_the_gate_file(monkeypatch, tmp_path):
    monkeypatch.setattr(gate, '_run', lambda job: {'eval_return': 1000.0, 'final_window_return': 1000.0})
    monkeypatch.setattr(gate, 'RESULTS', tmp_path)
    gate.main(['--envs', 'CartPole-v1', '--serial'])
    gate.main(['--envs', 'Acrobot-v1', '--serial'])
    out = json.loads((tmp_path / 'benchmark_gate.json').read_text())
    assert set(out) == {'CartPole-v1', 'Acrobot-v1'}
    assert out['CartPole-v1']['passed'] and out['Acrobot-v1']['passed']


@pytest.mark.parametrize('variant,expected', [('zoo', None), ('rewnorm', True)])
def test_run_maps_variant_to_train_benchmark_kwargs(monkeypatch, tmp_path, variant, expected):
    import torch

    import benchmarks.train as bt
    calls = []

    def spy(name, arm, seed, **kw):
        calls.append((name, arm, seed, kw))
        return bt.BenchResult(episode_returns=[10.0, 20.0], episode_end_steps=[5, kw['total_timesteps']],
                              global_steps=kw['total_timesteps'], eval_returns=[30.0, 50.0])

    monkeypatch.setattr(bt, 'train_benchmark', spy)
    monkeypatch.setattr(torch, 'set_num_threads', lambda n: None)
    monkeypatch.setattr(gate, 'RAW', tmp_path)
    rec = gate._run(('CartPole-v1', variant, 2, None))
    (name, arm, seed, kw), = calls
    assert (name, arm, seed) == ('CartPole-v1', 'full', 2)
    assert kw['reward_normalize'] is expected and kw['eval_episodes'] == 50
    assert rec['eval_return'] == 40.0 and rec['final_window_return'] == 20.0
    assert rec['provenance']['eval_episodes'] == 50
