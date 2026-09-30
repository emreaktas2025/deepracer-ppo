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


# ---------------------------------------------------------------------------
# Round 2 (controller ruling on concern 1): the extra classes and T5 inertia
# ceilings are also computed at the adopted configuration's evaluated
# smaller-ray sibling, so dominance covers every class ceiling.

A52 = dict(speed_noise_sigma=0.02, mean_corner_spacing=40.0, num_rays=52)
B64 = dict(speed_noise_sigma=0.02, mean_corner_spacing=40.0, num_rays=64)


def test_extra_phase_schedules_the_evaluated_smaller_ray_sibling():
    from testbed import ceiling_search
    other = dict(speed_noise_sigma=0.01, mean_corner_spacing=40.0, num_rays=52)
    recs = [_gate_rec(ceiling_search, ov)[1] for ov in (other, A52, B64)]
    assert [r['config_id'] for r in ceiling_search.extra_configs(recs)] == \
        [config_id(A52), config_id(B64)]


def test_extra_phase_for_a_rays52_adoption_is_that_config_only():
    from testbed import ceiling_search
    c = dict(speed_noise_sigma=0.04, mean_corner_spacing=80.0, num_rays=52)
    recs = [_gate_rec(ceiling_search, ov)[1] for ov in (A52, B64, c)]
    assert [r['config_id'] for r in ceiling_search.extra_configs(recs)] == [config_id(c)]


def test_extra_phase_jobs_cover_extra_classes_and_t5_inertias():
    from testbed import ceiling_search
    assert set(ceiling_search.EXTRA_PHASE_JOBS) == {
        ('shuffled_k4', 0.96), ('ordered_k3', 0.96), ('ordered_k4', 0.96),
        ('blind_k1', 0.75), ('ordered_k4', 0.75), ('ordered_k4', 0.0)}


def _sibling_search(tmp_path, monkeypatch, calls):
    """Grid [A52, B64]: A52 fails G3 only; B64 passes on dominated values.
    The extra phase then runs at A52 (sibling) and B64 (adopted)."""
    from testbed import ceiling_search
    monkeypatch.setattr(ceiling_search, 'SEARCH_GRID', [A52, B64])
    raw = tmp_path / 'raw'; raw.mkdir(exist_ok=True)
    for ov, kw in ((A52, dict(blind_k1=0.74, repeated_k4=0.745, sighted_k1=0.85)),
                   (B64, dict(blind_k1=0.70, repeated_k4=0.705, sighted_k1=0.95))):
        cid, rec = _gate_rec(ceiling_search, ov, **kw)
        (raw / f'{cid}.json').write_text(json.dumps(rec))
    extras = {
        config_id(A52): {('shuffled_k4', 0.96): 0.90, ('ordered_k3', 0.96): 0.93,
                         ('ordered_k4', 0.96): 0.95, ('blind_k1', 0.75): 0.80,
                         ('ordered_k4', 0.75): 0.86, ('ordered_k4', 0.0): 0.99},
        config_id(B64): {('shuffled_k4', 0.96): 0.91, ('ordered_k3', 0.96): 0.92,
                         ('ordered_k4', 0.96): 0.93, ('blind_k1', 0.75): 0.70,
                         ('ordered_k4', 0.75): 0.82, ('ordered_k4', 0.0): 0.98},
    }

    def fake(overrides, jobs, workers, n_eval, smoke):
        cid = config_id(overrides)
        calls.append((cid, sorted(jobs)))
        best = {j: extras[cid][j] for j in jobs}
        return best, {j: 0.2 for j in jobs}, [dict(cls=j[0], inertia=j[1]) for j in jobs], \
            {j[1]: 300.0 for j in jobs}
    monkeypatch.setattr(ceiling_search, '_ceilings', fake)
    return ceiling_search.main(['--out', str(tmp_path), '--workers', '1'])


def test_sibling_extras_are_computed_and_dominate_every_class_ceiling(tmp_path, monkeypatch):
    from testbed import ceiling_search
    calls = []
    assert _sibling_search(tmp_path, monkeypatch, calls) == 0
    jobs = sorted(ceiling_search.EXTRA_PHASE_JOBS)
    assert calls == [(config_id(A52), jobs), (config_id(B64), jobs)]
    adopted = json.loads((tmp_path / 'ceiling_gate_adopted.json').read_text())
    assert adopted['overrides'] == B64
    assert adopted['raw_ceilings']['ordered_k4'] == 0.93
    assert adopted['ceilings']['ordered_k4'] == 0.95           # from the rays-52 sibling
    assert adopted['ceilings']['shuffled_k4'] == 0.91          # adopted's own is larger
    assert adopted['ceilings']['ordered_k3'] == 0.93
    assert adopted['t5_ceilings']['0.0'] == dict(blind_k1=0.97, ordered_k4=0.99)
    assert set(adopted['extras_dominated_over']) == {config_id(A52), config_id(B64)}


def test_t5_gap_uses_dominated_values_on_both_sides(tmp_path, monkeypatch):
    # Inertia 0.75: raw gap 0.82-0.70 = 0.12 (present); dominated blind only
    # 0.82-0.80 = 0.02 (absent); dominated ordered only 0.86-0.70 = 0.16
    # (present); both dominated 0.86-0.80 = 0.06 (descriptive).
    calls = []
    _sibling_search(tmp_path, monkeypatch, calls)
    adopted = json.loads((tmp_path / 'ceiling_gate_adopted.json').read_text())
    assert adopted['raw_t5_ceilings']['0.75'] == dict(blind_k1=0.70, ordered_k4=0.82)
    assert adopted['t5_ceilings']['0.75'] == dict(blind_k1=0.80, ordered_k4=0.86)
    assert adopted['t5_predictions']['0.75'] == 'descriptive'
    # Inertia 0.96: dominated blind 0.74 (sibling), dominated ordered_k4 0.95 (sibling).
    assert adopted['t5_ceilings']['0.96'] == dict(blind_k1=0.74, ordered_k4=0.95)
    assert adopted['reference_check_by_inertia']['0.75'] == 0.86


def test_extra_phase_results_are_cached_and_reused(tmp_path, monkeypatch):
    calls = []
    _sibling_search(tmp_path, monkeypatch, calls)
    first = (tmp_path / 'ceiling_gate_adopted.json').read_text()
    assert sorted(p.name for p in (tmp_path / 'raw' / 'extras').iterdir()) == \
        sorted([f'{config_id(A52)}.json', f'{config_id(B64)}.json'])
    calls.clear()
    _sibling_search(tmp_path, monkeypatch, calls)
    assert calls == []
    assert (tmp_path / 'ceiling_gate_adopted.json').read_text() == first


def test_extra_phase_cache_with_foreign_provenance_is_refused(tmp_path, monkeypatch):
    calls = []
    _sibling_search(tmp_path, monkeypatch, calls)
    path = tmp_path / 'raw' / 'extras' / f'{config_id(A52)}.json'
    rec = json.loads(path.read_text()); rec['provenance']['n_eval'] = 7
    path.write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match='provenance'):
        _sibling_search(tmp_path, monkeypatch, calls)
