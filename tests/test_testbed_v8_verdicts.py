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
    assert r['prediction_holds'] and r['clauses']['inertia 0.75: descriptive']['label'] == 'descriptive'
    assert r['clauses']['inertia 0.96: k4 > k1']['label'] == 'confirmed'
    assert r['clauses']['inertia 0.0: k4 equivalent to k1']['label'] == 'confirmed'


def test_t4_not_testable_below_five_percent_crashes():
    recs = {f'severe{c}': [dict(crash_rate_final_window=0.01, mean_crash_position_final_window=None)
                           for _ in range(10)] for c in (100, 150, 200)}
    assert tv.t4(recs, np.random.default_rng(0))['status'] == 'not testable'


def test_t4_slope_near_one():
    recs = {f'severe{c}': [dict(crash_rate_final_window=0.3, mean_crash_position_final_window=c + i % 3)
                           for i in range(10)] for c in (100, 150, 200)}
    r = tv.t4(recs, np.random.default_rng(0))
    assert r['status'] == 'tested' and r['prediction_holds'] and 0.8 <= r['slope'] <= 1.2


# ================================================ final fix wave (I1, I2, I6, minors)

from analysis import stats  # noqa: E402


def test_an_underpowered_equivalence_is_inconclusive_not_refuted():
    noisy = {c: [dict(normalized_distance=v + 0.08 * ((-1) ** i) * (i % 3)) for i in range(10)]
             for c, v in {'k1': 0.60, 'k2': 0.95, 'k3': 0.95, 'k4': 0.95}.items()}
    r = tv.t2(noisy, np.random.default_rng(0))
    eq = r['clauses']['k3 equivalent to k2']
    assert eq['lo'] < -tv.MARGIN < tv.MARGIN < eq['hi']                  # wider than the margin
    assert eq['label'] == stats.INCONCLUSIVE and r['label'] == stats.INCONCLUSIVE
    assert r['prediction_holds'] is False


def test_t2_emits_every_clause():
    r = tv.t2(_cells({'k1': 0.60, 'k2': 0.95, 'k3': 0.955, 'k4': 0.95}), np.random.default_rng(0))
    assert set(r['clauses']) == {'k2 > k1', 'k3 equivalent to k2', 'k4 equivalent to k2'}
    assert r['label'] == stats.CONFIRMED


def test_t3_family_is_holm_at_one_sided_0025_and_holds_is_the_decision():
    good = _cells({'k1': 0.6, 'repeated_k4': 0.6, 'ordered_k4': 0.95, 'sighted_k1': 0.96,
                   'gru_k1': 0.9, 'shuffled_k4': 0.8})
    r = tv.t3(good, np.random.default_rng(0))
    assert tv.T3_FAMILY == ('ordered_k4', 'sighted_k1', 'gru_k1') and tv.T3_FAMILY_ALPHA == 0.025
    fam = [r['clauses'][f'{c} > k1'] for c in tv.T3_FAMILY]
    assert sorted(c['level'] for c in fam) == pytest.approx(sorted(1 - 0.025 / k for k in (3, 2, 1)))
    assert all(c['holds'] == c['holm'] for c in fam)
    assert set(r['clauses']) == {'repeated equivalent to k1', 'ordered_k4 > k1', 'sighted_k1 > k1',
                                 'gru_k1 > k1', 'shuffled between k1 and ordered k4'}


def test_t5_without_a_present_or_absent_inertia_is_not_testable():
    recs = _cells({'inertia0.0_k1': 0.95, 'inertia0.0_k4': 0.95, 'inertia0.75_k1': 0.8,
                   'inertia0.75_k4': 0.85, 'inertia0.96_k1': 0.6, 'inertia0.96_k4': 0.95})
    preds = {'0.0': 'descriptive', '0.75': 'descriptive', '0.96': 'descriptive'}
    r = tv.t5(recs, preds, np.random.default_rng(0))
    assert r['status'] == 'not testable' and r['label'] == stats.NOT_TESTABLE
    assert r['prediction_holds'] is False


def test_t4_bootstrap_settings_are_constants():
    assert tv.T4_N_BOOT == 2000 and tv.T4_CI_QUANTILES == (0.025, 0.975)
    recs = {f'severe{c}': [dict(crash_rate_final_window=0.3, mean_crash_position_final_window=c + i % 3)
                           for i in range(10)] for c in (100, 150, 200)}
    r = tv.t4(recs, np.random.default_rng(0))
    assert r['clauses']['slope in [0.8, 1.2]']['label'] == stats.CONFIRMED and r['label'] == stats.CONFIRMED
