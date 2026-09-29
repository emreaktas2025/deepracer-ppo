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
