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
        return {'final_window_return': 470.0 if variant == 'rewnorm' else 100.0}

    monkeypatch.setattr(gate, '_run', fake_run)
    monkeypatch.setattr(gate, 'RESULTS', tmp_path)
    gate.main(['--envs', 'CartPole-v1', '--workers', '1', '--serial'])
    out = json.loads((tmp_path / 'benchmark_gate.json').read_text())['CartPole-v1']
    assert out['variant_used'] == 'rewnorm' and out['passed'] and not out['dropped']
    assert [v for _, v in calls] == ['zoo'] * 5 + ['rewnorm'] * 5


def test_drop_after_both_variants_fail(monkeypatch, tmp_path):
    monkeypatch.setattr(gate, '_run', lambda job: {'final_window_return': 0.0})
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
