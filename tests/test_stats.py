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


# ================================================ final fix wave (I1, I2)

def test_superiority_labels_are_three_way():
    assert stats.superiority_label(0.1, 0.5) == stats.CONFIRMED
    assert stats.superiority_label(-0.5, 0.0) == stats.REFUTED           # upper bound <= 0
    assert stats.superiority_label(-0.1, 0.3) == stats.INCONCLUSIVE


def test_equivalence_labels_are_three_way():
    m = 0.05
    assert stats.equivalence_label(-0.04, 0.04, m) == stats.CONFIRMED    # CI inside (-m, m)
    assert stats.equivalence_label(0.06, 0.2, m) == stats.REFUTED        # CI misses [-m, m]
    assert stats.equivalence_label(-0.3, -0.051, m) == stats.REFUTED
    assert stats.equivalence_label(-0.1, 0.1, m) == stats.INCONCLUSIVE   # wide: underpowered, not refuted
    assert stats.equivalence_label(0.05, 0.2, m) == stats.INCONCLUSIVE   # touches the margin


def test_prediction_label_combines_clauses():
    C, R, I, N, D = (stats.CONFIRMED, stats.REFUTED, stats.INCONCLUSIVE, stats.NOT_TESTABLE,
                     stats.DESCRIPTIVE)
    assert stats.combine([C, C]) == C
    assert stats.combine([C, I, R]) == R
    assert stats.combine([C, I]) == I
    assert stats.combine([C, N]) == I
    assert stats.combine([N, N]) == N and stats.combine([D]) == N and stats.combine([]) == N
    assert stats.combine([C, D]) == C                                   # descriptive clauses do not count


def test_single_comparisons_carry_a_label_and_the_registered_95_ci():
    rng = np.random.default_rng(0)
    r = stats.superior([1.0, 1.1, 1.2, 1.05, 1.15], [0.0, 0.1, 0.05, 0.12, 0.08], rng)
    assert r['label'] == stats.CONFIRMED and r['holds'] and r['ci'] == stats.CI
    wide = stats.equivalent([0.3, 0.7, 0.5, 0.2, 0.8], [0.5, 0.1, 0.9, 0.4, 0.6], 0.05,
                            np.random.default_rng(0))
    assert wide['label'] == stats.INCONCLUSIVE and not wide['holds']


def _family_data():
    # 'a' clearly above the baseline; 'b' with a modest effect (p between 0.01 and 0.05);
    # 'c' clearly below.
    base = [0.0, 0.1, 0.05, 0.12, 0.08]
    return {'a': ([1.0, 1.1, 1.2, 1.05, 1.15], base),
            'b': ([0.06, 0.16, 0.11, 0.18, 0.22], base),
            'c': ([-1.0, -1.1, -0.9, -1.05, -0.95], base)}


def test_holm_family_decision_is_the_step_down_and_bounds_are_step_matched():
    fam = stats.holm_family(_family_data(), alpha=0.05, rng=np.random.default_rng(0))
    order = sorted(fam, key=lambda k: fam[k]['p'])
    for i, k in enumerate(order):
        assert fam[k]['step'] == i and fam[k]['level'] == pytest.approx(1 - 0.05 / (3 - i))
    decisions = stats.holm({k: v['p'] for k, v in fam.items()}, alpha=0.05)
    for k, r in fam.items():
        assert r['holds'] == decisions[k] == (r['label'] == stats.CONFIRMED)
        if r['holds']:
            assert r['lo'] > 0                  # a Holm rejection always has its bound above 0
    assert fam['a']['label'] == stats.CONFIRMED and fam['c']['label'] == stats.REFUTED


def test_holds_and_the_holm_decision_can_no_longer_disagree():
    # A modest effect whose 95% two-sided CI excludes 0 but whose p is above the
    # strictest Holm threshold (0.05/5): the old code reported holds=True with
    # holm_significant=False. Now holds IS the Holm decision.
    base = [0.0, 0.1, 0.05, 0.12, 0.08]
    x = [0.09, 0.17, 0.14, 0.10, 0.19]
    single = stats.superior(x, base, np.random.default_rng(0))
    p = stats.bootstrap_pvalue_greater(x, base, rng=np.random.default_rng(0))
    assert single['holds'] and p > 0.01                       # the old disagreement
    far = [-5.0, -5.1, -4.9, -5.2, -4.8]
    fam = stats.holm_family({'x': (x, base), 'n1': (far, base), 'n2': (far, base), 'n3': (far, base),
                             'n4': (far, base)}, alpha=0.05, rng=np.random.default_rng(0))
    assert fam['x']['step'] == 0 and fam['x']['p'] > 0.01
    assert fam['x']['holds'] is False and fam['x']['label'] != stats.CONFIRMED


def test_holm_family_keeps_untestable_members_in_the_family_size():
    data = _family_data()
    fam = stats.holm_family(data, alpha=0.05, rng=np.random.default_rng(0), untestable=('b',))
    assert fam['b']['label'] == stats.NOT_TESTABLE and fam['b']['holds'] is False
    assert fam['a']['level'] == pytest.approx(1 - 0.05 / 3)   # still m = 3 at the first step


def test_between_consumes_a_given_side():
    rng = np.random.default_rng(0)
    low, mid, high = [0.1, 0.12, 0.11, 0.09, 0.1], [0.5, 0.52, 0.49, 0.51, 0.5], [0.9, 0.92, 0.91, 0.89, 0.9]
    given = dict(diff=0.4, lo=-1.0, hi=1.0, holds=False, label=stats.INCONCLUSIVE)
    r = stats.between(low, mid, high, rng, lo_side=given)
    assert r['lo_side'] is given and r['label'] == stats.INCONCLUSIVE and not r['holds']
    assert stats.between(low, mid, high, np.random.default_rng(0))['label'] == stats.CONFIRMED


def test_equivalence_power_is_a_probability_that_grows_with_the_margin():
    small = stats.equivalence_power(1.0, n=5, margin=0.5, sims=60, n_boot=200, rng=np.random.default_rng(0))
    large = stats.equivalence_power(1.0, n=5, margin=5.0, sims=60, n_boot=200, rng=np.random.default_rng(0))
    assert 0.0 <= small < large <= 1.0 and large > 0.9
