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
    assert {'ceilings', 'r2', 'gates', 'reference_mean'} <= set(raw)
    assert code in (0, 1)
