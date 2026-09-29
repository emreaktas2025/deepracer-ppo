import numpy as np
import pytest

from analysis import testbed_v8_verdicts as tv


def _cells(spec):
    return {c: [dict(normalized_distance=v + 0.002 * i) for i in range(10)] for c, v in spec.items()}


def test_t2_step_at_k2():
    r = tv.t2(_cells({'k1': 0.60, 'k2': 0.95, 'k3': 0.955, 'k4': 0.95}), np.random.default_rng(0))
    assert r['prediction_holds']
    r = tv.t2(_cells({'k1': 0.60, 'k2': 0.75, 'k3': 0.85, 'k4': 0.95}), np.random.default_rng(0))
    assert not r['prediction_holds']          # smooth in k, not a step


def test_t3_capacity_control():
    good = _cells({'k1': 0.6, 'repeated_k4': 0.6, 'ordered_k4': 0.95, 'sighted_k1': 0.96,
                   'gru_k1': 0.9, 'shuffled_k4': 0.8})
    assert tv.t3(good, np.random.default_rng(0))['prediction_holds']
    bad = dict(good, repeated_k4=_cells({'x': 0.9})['x'])
    assert not tv.t3(bad, np.random.default_rng(0))['prediction_holds']


def test_t3_uses_external_k1_baseline_when_grid_has_none():
    t3_only = _cells({'repeated_k4': 0.6, 'ordered_k4': 0.95, 'sighted_k1': 0.96,
                       'gru_k1': 0.9, 'shuffled_k4': 0.8})
    k1_records = _cells({'k1': 0.6})['k1']
    r = tv.t3(t3_only, np.random.default_rng(0), k1_records=k1_records)
    assert r['prediction_holds']


def test_t3_raises_without_any_k1_baseline():
    t3_only = _cells({'repeated_k4': 0.6, 'ordered_k4': 0.95, 'sighted_k1': 0.96,
                       'gru_k1': 0.9, 'shuffled_k4': 0.8})
    with pytest.raises(ValueError, match="k=1"):
        tv.t3(t3_only, np.random.default_rng(0))


def test_t5_follows_the_ceiling_predictions():
    recs = _cells({'inertia0.0_k1': 0.95, 'inertia0.0_k4': 0.95, 'inertia0.75_k1': 0.8,
                   'inertia0.75_k4': 0.85, 'inertia0.96_k1': 0.6, 'inertia0.96_k4': 0.95})
    preds = {'0.0': 'absent', '0.75': 'descriptive', '0.96': 'present'}
    r = tv.t5(recs, preds, np.random.default_rng(0))
    assert r['prediction_holds'] and r['by_inertia']['0.75']['descriptive']


def test_t4_not_testable_below_five_percent_crashes():
    recs = {f'severe{c}': [dict(crash_rate_final_window=0.01, mean_crash_position_final_window=None)
                           for _ in range(10)] for c in (100, 150, 200)}
    assert tv.t4(recs, np.random.default_rng(0))['status'] == 'not testable'


def test_t4_slope_near_one():
    recs = {f'severe{c}': [dict(crash_rate_final_window=0.3, mean_crash_position_final_window=c + i % 3)
                           for i in range(10)] for c in (100, 150, 200)}
    r = tv.t4(recs, np.random.default_rng(0))
    assert r['status'] == 'tested' and r['prediction_holds'] and 0.8 <= r['slope'] <= 1.2
