"""
Tests for the estimators in `analysis/phase2_testbed_results.py` against
hand-computable cases, per the task's instruction to test "the bootstrap/
permutation estimators against a hand-computable case" -- this is the part of
S2 that can be silently wrong (a bug here would misreport every T1-T5
verdict without any test ever training a model).
"""
import json

import numpy as np
import pytest

from analysis.phase2_testbed_results import (
    BLIND_FINISH_THRESHOLD,
    SIGHTED_FINISH_THRESHOLD,
    check_control_contrast_precondition,
    iqm,
    iqm_ci,
    iqm_diff_ci,
    load_experiment,
    permutation_test_interaction,
    probability_of_improvement,
    stratified_bootstrap_slope,
)


def test_iqm_trims_the_top_and_bottom_quarter():
    # n=10: lowercut=int(2.5)=2, uppercut=8 -> middle 6 values [3..8], mean 5.5.
    assert iqm(list(range(1, 11))) == pytest.approx(5.5)
    # n=5: lowercut=1, uppercut=4 -> middle 3 values [2,3,4], mean 3.
    assert iqm([1, 2, 3, 4, 5]) == pytest.approx(3.0)
    # Order-independent.
    assert iqm([5, 1, 4, 2, 3]) == pytest.approx(3.0)


def test_iqm_ignores_outliers_that_the_mean_would_not():
    values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 1000]
    assert iqm(values) < 6.0          # trimmed mean unaffected by the outlier
    assert np.mean(values) > 100.0    # sanity: the plain mean IS dominated by it


def test_iqm_ci_is_degenerate_for_a_constant_sample():
    # No variance across "seeds" -> every bootstrap resample is identical ->
    # the CI must collapse to the point estimate exactly.
    point, lo, hi = iqm_ci([7.0] * 10, n_boot=200, rng=np.random.default_rng(0))
    assert point == pytest.approx(7.0)
    assert lo == pytest.approx(7.0)
    assert hi == pytest.approx(7.0)


def test_iqm_ci_contains_the_point_estimate():
    point, lo, hi = iqm_ci([0.1, 0.9, 0.5, 0.6, 0.7, 0.2, 0.8, 0.4, 0.3, 0.55],
                            n_boot=2000, rng=np.random.default_rng(0))
    assert lo <= point <= hi


def test_iqm_diff_ci_of_identical_groups_is_centered_near_zero():
    same = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    point, lo, hi = iqm_diff_ci(same, same, n_boot=2000, rng=np.random.default_rng(0))
    assert point == pytest.approx(0.0)
    assert lo <= 0.0 <= hi


def test_probability_of_improvement_hand_computable_cases():
    # X strictly greater than Y everywhere -> certain improvement.
    assert probability_of_improvement([1, 2, 3], [0, 0, 0]) == pytest.approx(1.0)
    # X strictly less than Y everywhere -> certain non-improvement.
    assert probability_of_improvement([1, 2, 3], [4, 5, 6]) == pytest.approx(0.0)
    # All ties count as half a win: 4 pairs, all tied -> 0.5.
    assert probability_of_improvement([1, 1], [1, 1]) == pytest.approx(0.5)
    # Half of x beats all of y, half loses to all of y -> 0.5 overall.
    assert probability_of_improvement([0, 10], [5, 5]) == pytest.approx(0.5)


def test_permutation_test_detects_an_injected_interaction():
    # Hand-injected interaction: absolute jumps from 0 to 1 at k4, ratio does
    # not move at all. This is the maximum-separation assignment for the
    # absolute stratum's fixed {10 zeros, 10 ones} multiset, so it should be
    # essentially the most extreme value the permutation null can produce --
    # a real interaction test must call this significant.
    ratio_k1 = [0.0] * 10
    ratio_k4 = [0.0] * 10
    absolute_k1 = [0.0] * 10
    absolute_k4 = [1.0] * 10
    observed, p_value = permutation_test_interaction(
        ratio_k1, ratio_k4, absolute_k1, absolute_k4,
        n_perm=5000, rng=np.random.default_rng(0),
    )
    assert observed == pytest.approx(1.0)
    assert p_value < 0.01


def test_permutation_test_does_not_flag_a_pure_additive_effect_as_interaction():
    # Both strata move by the same amount (0 -> 1 at k4): no interaction by
    # construction. The observed contrast is exactly 0, which should sit
    # well within the null distribution's bulk, not out in its tail.
    ratio_k1 = [0.0] * 10
    ratio_k4 = [1.0] * 10
    absolute_k1 = [0.0] * 10
    absolute_k4 = [1.0] * 10
    observed, p_value = permutation_test_interaction(
        ratio_k1, ratio_k4, absolute_k1, absolute_k4,
        n_perm=5000, rng=np.random.default_rng(0),
    )
    assert observed == pytest.approx(0.0)
    assert p_value > 0.3


def test_stratified_bootstrap_slope_recovers_an_exact_linear_relationship():
    # mean_crash_position == first_corner_at exactly, no noise -> slope must
    # be exactly 1 with a CI that collapses to a point (every stratum has
    # zero variance, so every bootstrap resample reproduces the same data).
    x_to_ys = {100.0: [100.0, 100.0, 100.0], 150.0: [150.0, 150.0, 150.0],
               200.0: [200.0, 200.0, 200.0]}
    slope, lo, hi = stratified_bootstrap_slope(x_to_ys, n_boot=200, rng=np.random.default_rng(0))
    assert slope == pytest.approx(1.0)
    assert lo == pytest.approx(1.0)
    assert hi == pytest.approx(1.0)


def test_stratified_bootstrap_slope_on_a_flat_relationship():
    # mean_crash_position constant regardless of first_corner_at -> slope 0.
    x_to_ys = {100.0: [50.0, 52.0, 48.0], 150.0: [51.0, 49.0, 50.0], 200.0: [50.0, 50.0, 51.0]}
    slope, lo, hi = stratified_bootstrap_slope(x_to_ys, n_boot=2000, rng=np.random.default_rng(0))
    assert slope == pytest.approx(0.0, abs=0.1)
    assert lo <= 0.0 <= hi


def test_load_experiment_groups_by_cell_and_sorts_by_seed(tmp_path, monkeypatch):
    import analysis.phase2_testbed_results as mod

    experiment_dir = tmp_path / 'T1'
    experiment_dir.mkdir()
    for cell_id in ('ratio_k1', 'ratio_k4'):
        for seed in (1, 0):   # written out of order on purpose
            record = {
                'experiment': 'T1', 'cell_id': cell_id, 'seed': seed,
                'finish_rate': 0.5, 'mean_length_final_window': 400.0,
                'crash_rate_final_window': 0.0,
                'mean_crash_position_final_window': None,
            }
            (experiment_dir / f'{cell_id}__seed{seed}.json').write_text(json.dumps(record))

    monkeypatch.setattr(mod, 'SWEEP_DIR', tmp_path)
    by_cell = mod.load_experiment('T1')
    assert set(by_cell) == {'ratio_k1', 'ratio_k4'}
    assert [r['seed'] for r in by_cell['ratio_k1']] == [0, 1]
    assert [r['seed'] for r in by_cell['ratio_k4']] == [0, 1]


def _record(finish_rate: float, **cfg_overrides) -> dict:
    cfg = {'include_velocity': False, 'num_frames': 1, 'policy': 'mlp'}
    cfg.update(cfg_overrides)
    return {'config': cfg, 'finish_rate': finish_rate}


def test_control_contrast_precondition_passes_when_blind_fails_and_sighted_succeeds():
    loaded = {
        'T1': {'ratio_k1': [_record(0.05), _record(0.10)]},
        'T3': {'explicit_velocity_k1': [_record(0.85, include_velocity=True),
                                         _record(0.75, include_velocity=True)]},
    }
    assert check_control_contrast_precondition(loaded) is True


def test_control_contrast_precondition_fails_when_blind_finishes_too_often():
    # Blind mean 0.30 > BLIND_FINISH_THRESHOLD (0.15) -- the contrast the
    # whole instrument depends on isn't there even though sighted is fine.
    loaded = {
        'T1': {'ratio_k1': [_record(0.30), _record(0.30)]},
        'T3': {'explicit_velocity_k1': [_record(0.85, include_velocity=True)]},
    }
    assert check_control_contrast_precondition(loaded) is False


def test_control_contrast_precondition_fails_when_sighted_doesnt_clear_the_bar():
    # This is the Revision 5 dynamic-range failure mode: sighted mean 0.50
    # < SIGHTED_FINISH_THRESHOLD (0.70), even with a low blind rate.
    loaded = {
        'T1': {'ratio_k1': [_record(0.10), _record(0.10)]},
        'T3': {'explicit_velocity_k1': [_record(0.50, include_velocity=True)]},
    }
    assert check_control_contrast_precondition(loaded) is False


def test_control_contrast_precondition_ignores_cells_that_are_neither_pure_blind_nor_sighted():
    # T3's shuffled/GRU arms are neither pure-blind (k=1, mlp) nor the
    # explicit-velocity sighted condition -- they must not be pooled into
    # either side of the contrast.
    loaded = {
        'T1': {'absolute_k1': [_record(0.05), _record(0.05)]},
        'T3': {
            'explicit_velocity_k1': [_record(0.85, include_velocity=True)],
            'shuffled_k4': [_record(0.60, num_frames=4, shuffle_frames=True)],
            'gru_k1': [_record(0.40, policy='gru')],
        },
    }
    assert check_control_contrast_precondition(loaded) is True


def test_control_contrast_precondition_fails_when_either_side_is_missing():
    loaded = {'T3': {'explicit_velocity_k1': [_record(0.9, include_velocity=True)]}}
    assert check_control_contrast_precondition(loaded) is False
    loaded = {'T1': {'ratio_k1': [_record(0.05)]}}
    assert check_control_contrast_precondition(loaded) is False


def test_control_contrast_thresholds_are_documented_and_reused_by_the_gate():
    # Keeps the analysis-layer precondition and the trained-agent gate
    # script from silently drifting apart on what "fails" and "succeeds"
    # mean.
    import importlib
    gate = importlib.import_module('testbed.validity_gate_trained')
    assert BLIND_FINISH_THRESHOLD == gate.THRESHOLDS['blind'][1]
    assert SIGHTED_FINISH_THRESHOLD == gate.THRESHOLDS['sighted'][1]
