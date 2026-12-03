"""
Fix round 1 (see ceiling_search.py's f42a277): a raw cache entry in
learnability_gate.py must carry a `provenance` fingerprint (the adopted
overrides, base config, budget, seed and train() hyperparameters) and a
cached record whose provenance doesn't match the current run must raise
SystemExit *before* any training runs, rather than being silently reused or
overwritten.

Final fix wave: raw outputs live under RAW/<overrides_hash>/, so results for
a different adopted configuration are never overwritten or read, and the
gate file records the overrides it ran with, written atomically.
"""
import inspect
import json

import pytest

from src.run_record import config_hash
from testbed import learnability_gate
from testbed.gates import BASE_V8, CEILING_RULE

OVERRIDES = dict(speed_noise_sigma=0.02, mean_corner_spacing=40.0, num_rays=52)


def _train_must_not_be_called(monkeypatch):
    def _boom(*args, **kwargs):
        raise AssertionError('train() must not be called')
    monkeypatch.setattr('testbed.train.train', _boom)


def _raw_path(tmp_path, overrides=OVERRIDES, budget=1_000_000, seed=0):
    d = tmp_path / config_hash(overrides)
    d.mkdir(parents=True, exist_ok=True)
    return d / f'b{budget}_seed{seed}.json'


def test_raw_path_is_keyed_by_the_overrides_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(learnability_gate, 'RAW', tmp_path)
    assert learnability_gate.raw_path(OVERRIDES, 2_000_000, 3) == \
        tmp_path / config_hash(OVERRIDES) / 'b2000000_seed3.json'


def test_provenance_records_the_train_hyperparameters_but_no_commit():
    from testbed.train import train
    prov = learnability_gate._provenance(OVERRIDES, 1_000_000, 0)
    defaults = {k: p.default for k, p in inspect.signature(train).parameters.items()
                if p.default is not inspect.Parameter.empty and k != 'log_dir'}
    assert prov['train_hparams'] == defaults
    assert 'learning_rate' in prov['train_hparams']
    assert not any('commit' in k for k in prov)
    assert prov == json.loads(json.dumps(prov))


def test_stale_cached_provenance_raises_before_training(tmp_path, monkeypatch):
    monkeypatch.setattr(learnability_gate, 'RAW', tmp_path)
    _train_must_not_be_called(monkeypatch)

    stale = learnability_gate._provenance(OVERRIDES, 1_000_000, 0)
    stale['train_hparams'] = dict(stale['train_hparams'], learning_rate=3e-4)
    _raw_path(tmp_path).write_text(json.dumps(dict(
        budget=1_000_000, seed=0, overrides=OVERRIDES, endpoint=0.5, episodes=10,
        wall_clock_seconds=1.0, provenance=stale,
    )))

    with pytest.raises(SystemExit, match='train_hparams'):
        learnability_gate._run((OVERRIDES, 1_000_000, 0))


def test_cached_record_with_no_provenance_key_raises_before_training(tmp_path, monkeypatch):
    monkeypatch.setattr(learnability_gate, 'RAW', tmp_path)
    _train_must_not_be_called(monkeypatch)

    _raw_path(tmp_path).write_text(json.dumps(dict(
        budget=1_000_000, seed=0, overrides=OVERRIDES, endpoint=0.5, episodes=10,
        wall_clock_seconds=1.0,
    )))

    with pytest.raises(SystemExit):
        learnability_gate._run((OVERRIDES, 1_000_000, 0))


def test_matching_cached_record_is_returned_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(learnability_gate, 'RAW', tmp_path)
    _train_must_not_be_called(monkeypatch)

    rec = dict(budget=1_000_000, seed=0, overrides=OVERRIDES, endpoint=0.5, episodes=10,
               wall_clock_seconds=1.0,
               provenance=learnability_gate._provenance(OVERRIDES, 1_000_000, 0))
    _raw_path(tmp_path).write_text(json.dumps(rec))

    got = learnability_gate._run((OVERRIDES, 1_000_000, 0))
    assert got == rec


def test_legacy_flat_files_are_never_read_or_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(learnability_gate, 'RAW', tmp_path)
    flat = tmp_path / 'b1000000_seed0.json'
    flat.write_text('{"legacy": "sigma 0.02 run"}')

    class _Result:
        episode_lengths = [1, 2, 3]
    monkeypatch.setattr('testbed.train.train', lambda **kw: _Result())
    monkeypatch.setattr('testbed.endpoint.final_window_normalized_distance',
                        lambda result, cfg, budget: 0.42)
    rec = learnability_gate._run((OVERRIDES, 1_000_000, 0))
    assert rec['endpoint'] == 0.42
    assert flat.read_text() == '{"legacy": "sigma 0.02 run"}'
    new = learnability_gate.raw_path(OVERRIDES, 1_000_000, 0)
    assert json.loads(new.read_text())['endpoint'] == 0.42
    assert not list(new.parent.glob('*.tmp'))


def test_provenance_diff_lists_only_the_differing_keys():
    cached = dict(overrides={'a': 1}, base_v8={}, budget=1_000_000, seed=0)
    current = dict(overrides={'a': 2}, base_v8={}, budget=1_000_000, seed=0)
    assert learnability_gate._provenance_diff(cached, current) == ['overrides']


# main(): the gate file records the overrides and is written atomically.

def _adopted(results, sighted=0.95, **extra):
    results.mkdir(exist_ok=True)
    (results / 'ceiling_gate_adopted.json').write_text(json.dumps(
        dict(dict(overrides=OVERRIDES, ceiling_rule=CEILING_RULE, ceilings=dict(sighted_k1=sighted)),
             **extra)))


def _fake_run_all(endpoints_by_budget):
    def run_all(args, workers):
        return [dict(endpoint=endpoints_by_budget[b], budget=b, seed=s) for _, b, s in args]
    return run_all


def test_passing_gate_records_overrides_and_hash(tmp_path, monkeypatch):
    results = tmp_path / 'results'
    _adopted(results)
    monkeypatch.setattr(learnability_gate, 'RESULTS', results)
    monkeypatch.setattr(learnability_gate, '_run_all', _fake_run_all(
        {1_000_000: 0.5, 2_000_000: 0.7, 4_000_000: 0.9}))
    assert learnability_gate.main([]) == 0
    out = json.loads((results / 'learnability_gate.json').read_text())
    assert out['passed'] is True and out['budget'] == 2_000_000
    assert out['overrides'] == OVERRIDES and out['overrides_hash'] == config_hash(OVERRIDES)
    assert not list(results.glob('*.tmp'))


def test_blocked_gate_writes_a_clear_record(tmp_path, monkeypatch):
    results = tmp_path / 'results'
    _adopted(results)
    monkeypatch.setattr(learnability_gate, 'RESULTS', results)
    monkeypatch.setattr(learnability_gate, '_run_all', _fake_run_all(
        {1_000_000: 0.1, 2_000_000: 0.2, 4_000_000: 0.3}))
    assert learnability_gate.main([]) == 1
    out = json.loads((results / 'learnability_gate.json').read_text())
    assert out['passed'] is False and out['budget'] is None and out['status'] == 'BLOCKED'
    assert out['overrides'] == OVERRIDES and out['overrides_hash'] == config_hash(OVERRIDES)


def test_gate_refuses_to_run_without_an_adopted_configuration(tmp_path, monkeypatch):
    results = tmp_path / 'results'
    results.mkdir()
    (results / 'ceiling_gate_blocked.json').write_text('{}')
    monkeypatch.setattr(learnability_gate, 'RESULTS', results)
    with pytest.raises(SystemExit, match='ceiling_gate_adopted.json'):
        learnability_gate.main([])


# Plan 4 Task 9 ruling 6: the gate runs only on an adopted file that records
# the nested-observation dominance rule -- its ceilings are then the dominated
# ones, which is what the 0.70 x sighted-ceiling threshold must use.

def _adopted_without_rule(results, rule):
    _adopted(results)
    d = json.loads((results / 'ceiling_gate_adopted.json').read_text())
    if rule is None:
        d.pop('ceiling_rule')
    else:
        d['ceiling_rule'] = rule
    (results / 'ceiling_gate_adopted.json').write_text(json.dumps(d))


@pytest.mark.parametrize('rule', [None, 'raw ceilings'])
def test_gate_refuses_an_adopted_file_without_the_dominance_rule(tmp_path, monkeypatch, rule):
    results = tmp_path / 'results'
    _adopted_without_rule(results, rule)
    monkeypatch.setattr(learnability_gate, 'RESULTS', results)

    def _must_not_run(*a, **k):
        raise AssertionError('no training may start on a pre-dominance adopted file')
    monkeypatch.setattr(learnability_gate, '_run_all', _must_not_run)
    with pytest.raises(SystemExit, match='ceiling_rule'):
        learnability_gate.main([])
    assert not (results / 'learnability_gate.json').exists()


def test_gate_refuses_the_committed_pre_dominance_verdict(tmp_path, monkeypatch):
    import subprocess
    old = subprocess.run(['git', 'show', '724fe6d:results/ceiling_gate_adopted.json'],
                         capture_output=True, text=True, check=True,
                         cwd=learnability_gate._REPO).stdout
    results = tmp_path / 'results'
    results.mkdir()
    (results / 'ceiling_gate_adopted.json').write_text(old)
    monkeypatch.setattr(learnability_gate, 'RESULTS', results)
    monkeypatch.setattr(learnability_gate, '_run_all', lambda *a, **k: 1 / 0)
    with pytest.raises(SystemExit, match='ceiling_rule'):
        learnability_gate.main([])


@pytest.mark.parametrize('ceilings', [None, {}, {'blind_k1': 0.7}])
def test_gate_refuses_an_adopted_file_without_a_sighted_ceiling(tmp_path, monkeypatch, ceilings):
    # Fix round 1, item 7: a clear SystemExit, not a KeyError/TypeError.
    results = tmp_path / 'results'
    _adopted(results)
    d = json.loads((results / 'ceiling_gate_adopted.json').read_text())
    d['ceilings'] = ceilings
    (results / 'ceiling_gate_adopted.json').write_text(json.dumps(d))
    monkeypatch.setattr(learnability_gate, 'RESULTS', results)
    monkeypatch.setattr(learnability_gate, '_run_all', lambda *a, **k: 1 / 0)
    with pytest.raises(SystemExit, match='sighted_k1'):
        learnability_gate.main([])
