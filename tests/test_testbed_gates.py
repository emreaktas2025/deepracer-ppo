import json

import pytest

from testbed.gates import (SEARCH_GRID, THRESHOLDS, config_id, evaluate_gates,
                           t5_predictions, v8_config)


def _c(**kw):
    base = dict(blind_k1=0.6, repeated_k4=0.61, ordered_k2=0.95, sighted_k1=0.96,
                blind_k1_inertia0=0.97, r2_blind_k1=0.1, r2_repeated_k4=0.12)
    base.update(kw)
    return base


def test_search_grid_is_the_declared_order():
    assert len(SEARCH_GRID) == 12
    assert SEARCH_GRID[0] == dict(speed_noise_sigma=0.01, mean_corner_spacing=80.0, num_rays=52)
    assert SEARCH_GRID[1] == dict(speed_noise_sigma=0.01, mean_corner_spacing=80.0, num_rays=64)
    assert SEARCH_GRID[2] == dict(speed_noise_sigma=0.01, mean_corner_spacing=40.0, num_rays=52)
    assert SEARCH_GRID[-1] == dict(speed_noise_sigma=0.04, mean_corner_spacing=40.0, num_rays=64)


def test_thresholds_are_the_spec_values():
    assert THRESHOLDS == dict(G1_blind_max=0.75, G2_k2_min=0.90, G3_sighted_min=0.90,
                              G4_ceiling_tol=0.03, G4_r2_tol=0.05, G5_inertia0_min=0.90)


def test_all_gates_pass_on_a_valid_instrument():
    assert evaluate_gates(_c())['passed'] is True


@pytest.mark.parametrize('field,value,gate', [
    ('blind_k1', 0.76, 'G1'), ('ordered_k2', 0.89, 'G2'), ('sighted_k1', 0.89, 'G3'),
    ('repeated_k4', 0.64, 'G4'), ('r2_repeated_k4', 0.2, 'G4'), ('blind_k1_inertia0', 0.89, 'G5'),
])
def test_each_gate_fails_on_its_own_criterion(field, value, gate):
    g = evaluate_gates(_c(**{field: value}))
    assert g[gate] is False and g['passed'] is False


def test_t5_prediction_rule():
    got = t5_predictions({0.0: dict(blind_k1=0.95, ordered_k4=0.96),
                          0.75: dict(blind_k1=0.85, ordered_k4=0.91),
                          0.96: dict(blind_k1=0.60, ordered_k4=0.95)})
    assert got == {0.0: 'absent', 0.75: 'descriptive', 0.96: 'present'}


def test_v8_config_applies_the_length_rule_and_base():
    cfg = v8_config(num_rays=64)
    assert cfg.length == 480 + 64 + 2 and cfg.random_track and cfg.cap_mode == 'timeout'
    assert cfg.reward_scale == 0.01
    assert config_id(SEARCH_GRID[0]) == 'sigma0.01_spacing80_rays52'


@pytest.mark.slow
def test_smoke_search_writes_its_outputs(tmp_path):
    from testbed import ceiling_search
    code = ceiling_search.main(['--smoke', '--out', str(tmp_path), '--workers', '2'])
    rows = (tmp_path / 'ceiling_search.csv').read_text().splitlines()
    assert rows[0].startswith('config_id,') and len(rows) >= 2
    raw = json.loads(next((tmp_path / 'raw').glob('*.json')).read_text())
    assert {'ceilings', 'r2', 'gates', 'reference_mean', 'provenance'} <= set(raw)
    assert code in (0, 1)


def test_smoke_without_out_is_refused():
    """`--smoke` must never be able to write into the real output
    directories (fix round 1, item 1): missing `--out` is an argparse error,
    not a run against `results/` or `sweeps/rev8/ceiling/`."""
    from testbed import ceiling_search
    with pytest.raises(SystemExit):
        ceiling_search.main(['--smoke'])


def test_cached_provenance_mismatch_raises_before_training(tmp_path, monkeypatch):
    """A raw cache entry from a different run (different smoke/n_eval/optimiser/
    base config/thresholds) must never be silently reused or overwritten --
    it must stop the run instead. Writing a fake record straight into
    `tmp_path/raw` and never invoking any training confirms the check fires
    before `_ceilings` (and therefore before `ProcessPoolExecutor`) runs."""
    from testbed import ceiling_search
    fake_grid = [dict(speed_noise_sigma=0.01, mean_corner_spacing=80.0, num_rays=52)]
    monkeypatch.setattr(ceiling_search, 'SEARCH_GRID', fake_grid)
    cid = ceiling_search.config_id(fake_grid[0])
    raw_dir = tmp_path / 'raw'
    raw_dir.mkdir()
    stale_provenance = dict(smoke=True, n_eval=999999, opt_seeds=[0, 1], optimizer={},
                            base_v8={}, thresholds={})
    (raw_dir / f'{cid}.json').write_text(json.dumps(dict(
        config_id=cid, overrides=fake_grid[0], ceilings={}, r2={}, gates={}, reference_mean={},
        raw=[], provenance=stale_provenance,
    )))
    with pytest.raises(SystemExit):
        ceiling_search.main(['--smoke', '--out', str(tmp_path), '--workers', '1'])


def test_provenance_diff_lists_only_the_differing_keys():
    from testbed import ceiling_search
    cached = dict(smoke=True, n_eval=32, optimizer={'hidden': 64})
    current = dict(smoke=True, n_eval=1024, optimizer={'hidden': 64})
    assert ceiling_search._provenance_diff(cached, current) == ['n_eval']


def test_reference_check_covers_gate_extra_and_t5_ceilings():
    from testbed import ceiling_search
    ceilings = {c: 0.5 for c in ceiling_search.GATE_JOBS + ceiling_search.EXTRA_JOBS}
    ceilings['sighted_k1'] = 1.01
    ceilings['blind_k1_inertia0'] = 0.97
    t5 = {0.0: dict(blind_k1=0.97, ordered_k4=0.99),
          0.75: dict(blind_k1=0.80, ordered_k4=1.03),
          0.96: dict(blind_k1=ceilings['blind_k1'], ordered_k4=ceilings['ordered_k4'])}
    overall, ok, by_inertia = ceiling_search._reference_check(ceilings, t5)
    assert overall == 1.03 and ok is False
    assert by_inertia == {'0.0': 0.99, '0.75': 1.03, '0.96': 1.01}


def test_write_outcome_removes_the_other_verdict_file(tmp_path):
    from testbed import ceiling_search
    (tmp_path / 'ceiling_gate_adopted.json').write_text('{"stale": true}')
    ceiling_search._write_outcome(tmp_path, 'blocked', {'evaluated': []})
    assert not (tmp_path / 'ceiling_gate_adopted.json').exists()
    assert json.loads((tmp_path / 'ceiling_gate_blocked.json').read_text()) == {'evaluated': []}
    assert not (tmp_path / 'ceiling_gate_blocked.json.tmp').exists()

    ceiling_search._write_outcome(tmp_path, 'adopted', {'ok': True})
    assert not (tmp_path / 'ceiling_gate_blocked.json').exists()
    assert json.loads((tmp_path / 'ceiling_gate_adopted.json').read_text()) == {'ok': True}


# ---------------------------------------------------------------------------
# Nested-observation dominance in the search decision (spec §0.6, ruling I2).
# Synthetic cached records only; no training runs.

def _gate_rec(ceiling_search, overrides, **ceilings):
    from testbed.ceiling import OptimizerConfig
    c = dict(blind_k1=0.70, repeated_k4=0.71, ordered_k2=0.95, sighted_k1=0.95,
             blind_k1_inertia0=0.97, r2_blind_k1=0.10, r2_repeated_k4=0.11)
    c.update(ceilings)
    cid = config_id(overrides)
    return cid, dict(config_id=cid, overrides=overrides, ceilings=c,
                     r2=dict(blind_k1=c['r2_blind_k1'], repeated_k4=c['r2_repeated_k4']),
                     gates=evaluate_gates(c), reference_mean={'0.96': 300.0, '0.0': 440.0}, raw=[],
                     provenance=ceiling_search._provenance(False, ceiling_search.N_EVAL,
                                                           OptimizerConfig()))


def _fake_ceilings(calls, gate_values):
    def fake(overrides, jobs, workers, n_eval, smoke):
        calls.append((config_id(overrides), list(jobs)))
        best = {j: gate_values.get(j[0], 0.9) if j[1] == 0.96 else
                (gate_values['blind_k1_inertia0'] if j == ('blind_k1', 0.0) else 0.9)
                for j in jobs}
        r2 = {j: 0.1 for j in jobs}
        return best, r2, [], {j[1]: 300.0 for j in jobs}
    return fake


def test_search_rejects_a_rays64_raw_pass_that_dominance_fails_and_adopts_the_next(tmp_path, monkeypatch):
    from testbed import ceiling_search
    a = dict(speed_noise_sigma=0.02, mean_corner_spacing=40.0, num_rays=52)
    b = dict(speed_noise_sigma=0.02, mean_corner_spacing=40.0, num_rays=64)
    c = dict(speed_noise_sigma=0.04, mean_corner_spacing=80.0, num_rays=52)
    monkeypatch.setattr(ceiling_search, 'SEARCH_GRID', [a, b, c])
    raw = tmp_path / 'raw'; raw.mkdir()
    for ov, blind in ((a, 0.769), (b, 0.746)):
        cid, rec = _gate_rec(ceiling_search, ov, blind_k1=blind, repeated_k4=blind + 0.005)
        (raw / f'{cid}.json').write_text(json.dumps(rec))
    before = {p.name: p.read_bytes() for p in raw.iterdir()}
    assert json.loads((raw / f'{config_id(b)}.json').read_text())['gates']['passed'] is True

    calls = []
    monkeypatch.setattr(ceiling_search, '_ceilings', _fake_ceilings(
        calls, dict(blind_k1=0.70, repeated_k4=0.71, ordered_k2=0.95, sighted_k1=0.95,
                    blind_k1_inertia0=0.97)))
    code = ceiling_search.main(['--out', str(tmp_path), '--workers', '1'])
    assert code == 0

    # Cached A and B were reused untouched; only C's gate jobs and the extra phase ran.
    assert {p.name: p.read_bytes() for p in raw.iterdir() if p.name in before} == before
    assert [cid for cid, _ in calls] == [config_id(c), config_id(c)]

    import csv
    rows = list(csv.DictReader((tmp_path / 'ceiling_search.csv').open()))
    assert [r['config_id'] for r in rows] == [config_id(a), config_id(b), config_id(c)]
    rb = rows[1]
    assert float(rb['blind_k1_raw']) == 0.746 and float(rb['blind_k1_dominated']) == 0.769
    assert rb['G1'] == 'False' and rb['passed'] == 'False' and rb['passed_raw'] == 'True'
    for cls in ('blind_k1', 'repeated_k4', 'ordered_k2', 'sighted_k1', 'blind_k1_inertia0'):
        assert f'{cls}_raw' in rb and f'{cls}_dominated' in rb
    assert rows[2]['passed'] == 'True'

    adopted = json.loads((tmp_path / 'ceiling_gate_adopted.json').read_text())
    assert adopted['overrides'] == c
    assert adopted['ceiling_rule'] == 'nested-observation dominance (§0.6)'
    assert set(adopted['raw_ceilings']) >= {'blind_k1', 'shuffled_k4', 'ordered_k3', 'ordered_k4'}
    assert set(adopted['ceilings']) >= {'blind_k1', 'shuffled_k4', 'ordered_k3', 'ordered_k4'}
    assert set(adopted['raw_t5_ceilings']) == set(adopted['t5_ceilings']) == {'0.0', '0.75', '0.96'}
    assert not (tmp_path / 'ceiling_gate_blocked.json').exists()


def test_search_blocked_records_the_rule_and_both_ceilings(tmp_path, monkeypatch):
    from testbed import ceiling_search
    a = dict(speed_noise_sigma=0.02, mean_corner_spacing=40.0, num_rays=52)
    b = dict(speed_noise_sigma=0.02, mean_corner_spacing=40.0, num_rays=64)
    monkeypatch.setattr(ceiling_search, 'SEARCH_GRID', [a, b])
    raw = tmp_path / 'raw'; raw.mkdir()
    for ov, blind in ((a, 0.769), (b, 0.746)):
        cid, rec = _gate_rec(ceiling_search, ov, blind_k1=blind, repeated_k4=blind + 0.005)
        (raw / f'{cid}.json').write_text(json.dumps(rec))

    def boom(*a, **k):
        raise AssertionError('every configuration is cached; nothing may train')
    monkeypatch.setattr(ceiling_search, '_ceilings', boom)
    assert ceiling_search.main(['--out', str(tmp_path), '--workers', '1']) == 1
    blocked = json.loads((tmp_path / 'ceiling_gate_blocked.json').read_text())
    assert blocked['ceiling_rule'] == 'nested-observation dominance (§0.6)'
    last = blocked['evaluated'][-1]
    assert last['blind_k1_raw'] == 0.746 and last['blind_k1_dominated'] == 0.769
    assert last['passed'] is False and last['passed_raw'] is True


def test_evaluate_search_rows_applies_gates_to_dominated_values_only():
    from testbed import ceiling_search
    a = dict(speed_noise_sigma=0.02, mean_corner_spacing=40.0, num_rays=52)
    b = dict(speed_noise_sigma=0.02, mean_corner_spacing=40.0, num_rays=64)
    _, ra = _gate_rec(ceiling_search, a, blind_k1=0.769, repeated_k4=0.774, r2_blind_k1=0.16)
    _, rb = _gate_rec(ceiling_search, b, blind_k1=0.746, repeated_k4=0.751, r2_blind_k1=0.07)
    rows = ceiling_search.search_rows([ra, rb])
    assert rows[1]['G1'] is False and rows[1]['passed_raw'] is True
    assert rows[1]['r2_blind_k1'] == 0.07                    # R^2 is never dominated
