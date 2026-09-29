"""
Fix round 1 (see ceiling_search.py's fd7e8dd): a raw cache entry in
learnability_gate.py must carry a `provenance` fingerprint (the adopted
overrides, base config, budget and seed) and a cached record whose
provenance doesn't match the current run must raise SystemExit *before* any
training runs, rather than being silently reused or overwritten.
"""
import json

import pytest

from testbed import learnability_gate
from testbed.gates import BASE_V8

OVERRIDES = dict(speed_noise_sigma=0.02, mean_corner_spacing=40.0, num_rays=52)


def _train_must_not_be_called(monkeypatch):
    def _boom(*args, **kwargs):
        raise AssertionError('train() must not be called')
    monkeypatch.setattr('testbed.train.train', _boom)


def test_stale_cached_provenance_raises_before_training(tmp_path, monkeypatch):
    monkeypatch.setattr(learnability_gate, 'RAW', tmp_path)
    _train_must_not_be_called(monkeypatch)

    stale_overrides = dict(OVERRIDES, speed_noise_sigma=0.04)
    stale_provenance = dict(overrides=stale_overrides,
                            base_v8=json.loads(json.dumps(BASE_V8)), budget=1_000_000, seed=0)
    path = tmp_path / 'b1000000_seed0.json'
    path.write_text(json.dumps(dict(
        budget=1_000_000, seed=0, overrides=stale_overrides, endpoint=0.5, episodes=10,
        wall_clock_seconds=1.0, provenance=stale_provenance,
    )))

    with pytest.raises(SystemExit):
        learnability_gate._run((OVERRIDES, 1_000_000, 0))


def test_cached_record_with_no_provenance_key_raises_before_training(tmp_path, monkeypatch):
    monkeypatch.setattr(learnability_gate, 'RAW', tmp_path)
    _train_must_not_be_called(monkeypatch)

    path = tmp_path / 'b1000000_seed0.json'
    path.write_text(json.dumps(dict(
        budget=1_000_000, seed=0, overrides=OVERRIDES, endpoint=0.5, episodes=10,
        wall_clock_seconds=1.0,
    )))

    with pytest.raises(SystemExit):
        learnability_gate._run((OVERRIDES, 1_000_000, 0))


def test_matching_cached_record_is_returned_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(learnability_gate, 'RAW', tmp_path)
    _train_must_not_be_called(monkeypatch)

    provenance = dict(overrides=json.loads(json.dumps(OVERRIDES)),
                      base_v8=json.loads(json.dumps(BASE_V8)), budget=1_000_000, seed=0)
    rec = dict(budget=1_000_000, seed=0, overrides=OVERRIDES, endpoint=0.5, episodes=10,
               wall_clock_seconds=1.0, provenance=provenance)
    (tmp_path / 'b1000000_seed0.json').write_text(json.dumps(rec))

    got = learnability_gate._run((OVERRIDES, 1_000_000, 0))
    assert got == rec


def test_provenance_diff_lists_only_the_differing_keys():
    cached = dict(overrides={'a': 1}, base_v8={}, budget=1_000_000, seed=0)
    current = dict(overrides={'a': 2}, base_v8={}, budget=1_000_000, seed=0)
    assert learnability_gate._provenance_diff(cached, current) == ['overrides']
