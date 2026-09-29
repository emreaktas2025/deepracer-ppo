import numpy as np
import pytest

from analysis import stats


def test_iqm_trims_quartiles():
    assert stats.iqm([0, 1, 2, 3, 4, 5, 6, 100]) == pytest.approx(3.5)
    assert stats.iqm([2.0]) == 2.0


def test_superiority_requires_ci_above_zero():
    rng = np.random.default_rng(0)
    clear = stats.superior([1.0, 1.1, 1.2, 1.05, 1.15], [0.0, 0.1, 0.05, 0.12, 0.08], rng)
    assert clear['holds'] and clear['lo'] > 0
    overlap = stats.superior([0.5, 0.1, 0.9, 0.3, 0.6], [0.4, 0.2, 0.8, 0.35, 0.5], np.random.default_rng(0))
    assert not overlap['holds']


def test_equivalence_requires_the_whole_ci_inside_the_margin():
    same = stats.equivalent([0.50, 0.51, 0.49, 0.50, 0.505], [0.50, 0.495, 0.51, 0.50, 0.49], 0.05,
                            np.random.default_rng(0))
    assert same['holds'] and -0.05 < same['lo'] and same['hi'] < 0.05
    shifted = stats.equivalent([0.56, 0.57, 0.55, 0.56, 0.565], [0.50, 0.495, 0.51, 0.50, 0.49], 0.05,
                               np.random.default_rng(0))
    assert not shifted['holds']


def test_between_needs_both_sides():
    rng = np.random.default_rng(0)
    low, high = [0.1, 0.12, 0.11, 0.09, 0.1], [0.9, 0.92, 0.91, 0.89, 0.9]
    assert stats.between(low, [0.5, 0.52, 0.49, 0.51, 0.5], high, rng)['holds']
    assert not stats.between(low, [0.12, 0.1, 0.11, 0.1, 0.12], high, np.random.default_rng(0))['holds']


def test_holm_step_down():
    got = stats.holm({'a': 0.001, 'b': 0.02, 'c': 0.04}, alpha=0.05)
    # thresholds: 0.05/3, 0.05/2, 0.05/1 -> a passes, b passes (0.02 <= 0.025), c passes (0.04 <= 0.05)
    assert got == {'a': True, 'b': True, 'c': True}
    got = stats.holm({'a': 0.001, 'b': 0.03, 'c': 0.04}, alpha=0.05)
    assert got == {'a': True, 'b': False, 'c': False}           # step-down stops at b


def test_bootstrap_pvalue_is_small_for_a_clear_difference():
    p = stats.bootstrap_pvalue_greater([1.0, 1.1, 1.2, 1.05, 1.15], [0.0, 0.1, 0.05, 0.12, 0.08],
                                       n_boot=2000, rng=np.random.default_rng(0))
    assert p < 0.01


def test_phase2_testbed_results_uses_the_shared_module():
    import analysis.phase2_testbed_results as p2
    assert p2.iqm is stats.iqm and p2.iqm_diff_ci is stats.iqm_diff_ci
