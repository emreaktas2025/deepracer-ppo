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
