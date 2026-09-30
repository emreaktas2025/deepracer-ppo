import numpy as np
import pytest

from analysis import deepracer_verdicts as dv


def _episodes(length_fn, budget=700_000):
    steps, lengths, t = [], [], 0
    while True:
        L = int(length_fn(t))
        t += L
        if t > budget:
            break
        steps.append(t); lengths.append(L)
    return np.array(steps), np.array(lengths)


def test_bins_are_complete_and_by_end_step():
    s, l = _episodes(lambda t: 34)
    b = dv.bin_means(s, l, 700_000)
    assert len(b) == 700_000 // 30_000 and all(abs(x - 34) < 1e-9 for x in b)


def test_flat_34_is_a_plateau_not_an_escape():
    c = dv.seed_criteria(*_episodes(lambda t: 34), 700_000)
    assert c['plateau'] and not c['escaped']


def test_late_rise_escapes_on_the_primary_rule():
    c = dv.seed_criteria(*_episodes(lambda t: 34 if t < 450_000 else 90), 700_000)
    assert c['escape_primary'] and c['escaped'] and not c['plateau']


def test_endpoint_is_the_final_10pct_window_mean():
    s, l = _episodes(lambda t: 34 if t < 630_000 else 60)
    assert abs(dv.endpoint(s, l, 700_000) - 60) < 2


def _cell(fn, n=5):
    return [dict(zip(('end_steps', 'lengths'), _episodes(fn))) for _ in range(n)]


def test_gates_and_descriptive_only_when_c_fails():
    runs = {'C': _cell(lambda t: 34), 'P': _cell(lambda t: 34 if t < 400_000 else 100),
            'A': _cell(lambda t: 34 if t < 300_000 else 100)}
    v = dv.cell_verdicts(runs)
    assert v['C']['reproduces'] and v['P']['escapes'] and v['gates_pass']
    runs['C'] = _cell(lambda t: 60)
    assert not dv.cell_verdicts(runs)['gates_pass']


def test_h_obs_pattern_is_recognised():
    esc = lambda t: 34 if t < 300_000 else 100
    runs = {'C': _cell(lambda t: 34), 'P': _cell(esc), 'A': _cell(esc), 'D': _cell(esc),
            'E': _cell(lambda t: 34), 'B': _cell(lambda t: 36), 'F': _cell(lambda t: 34)}
    v = dv.cell_verdicts(runs)
    comps = dv.comparisons(runs, np.random.default_rng(0))
    table = dv.hypothesis_table(v, comps)
    assert table['H_obs']['consistent'] and not table['H_reward']['consistent']
    assert not table['H_dones']['consistent']


def test_h_obs_inconsistent_when_b_also_escapes():
    """B escapes while A and D escape and E, F stay flat: H_obs's "B at most a
    small effect" clause (B does not escape) is violated, so H_obs is inconsistent
    even though every other H_obs clause holds."""
    esc = lambda t: 34 if t < 300_000 else 100
    runs = {'C': _cell(lambda t: 34), 'P': _cell(esc), 'A': _cell(esc), 'D': _cell(esc),
            'E': _cell(lambda t: 34), 'B': _cell(esc), 'F': _cell(lambda t: 34)}
    v = dv.cell_verdicts(runs)
    comps = dv.comparisons(runs, np.random.default_rng(0))
    table = dv.hypothesis_table(v, comps)
    assert not table['H_obs']['consistent']


def test_h_capacity_inconsistent_when_d_stays_with_c():
    """D stays at C's level while A and E escape: D is not between C and A
    (it's equal to C), so H_capacity is inconsistent."""
    esc = lambda t: 34 if t < 300_000 else 100
    runs = {'C': _cell(lambda t: 34), 'P': _cell(esc), 'A': _cell(esc), 'D': _cell(lambda t: 34),
            'E': _cell(esc), 'B': _cell(lambda t: 34), 'F': _cell(lambda t: 34)}
    v = dv.cell_verdicts(runs)
    comps = dv.comparisons(runs, np.random.default_rng(0))
    table = dv.hypothesis_table(v, comps)
    assert not table['H_capacity']['consistent']


def test_h_capacity_consistent_when_d_lies_between_c_and_a():
    """D lies between C and A (a mid-level plateau shift) while A and E escape:
    H_capacity holds."""
    esc_a = lambda t: 34 if t < 300_000 else 100
    mid_d = lambda t: 34 if t < 300_000 else 65
    runs = {'C': _cell(lambda t: 34), 'P': _cell(esc_a), 'A': _cell(esc_a), 'D': _cell(mid_d),
            'E': _cell(esc_a), 'B': _cell(lambda t: 34), 'F': _cell(lambda t: 34)}
    v = dv.cell_verdicts(runs)
    comps = dv.comparisons(runs, np.random.default_rng(0))
    table = dv.hypothesis_table(v, comps)
    assert table['H_capacity']['consistent']


def test_refuses_run_that_stopped_short():
    runs = {'C': _cell(lambda t: 34), 'P': _cell(lambda t: 34 if t < 400_000 else 100)}
    runs['C'][0] = dict(zip(('end_steps', 'lengths'), _episodes(lambda t: 34, budget=450_000)))
    with pytest.raises(ValueError):
        dv.cell_verdicts(runs)


def test_refuses_cell_with_wrong_seed_count():
    runs = {'C': _cell(lambda t: 34, n=4), 'P': _cell(lambda t: 34 if t < 400_000 else 100)}
    with pytest.raises(ValueError):
        dv.cell_verdicts(runs)


def test_comparisons_raises_on_missing_family_cell():
    runs = {'C': _cell(lambda t: 34), 'A': _cell(lambda t: 34)}   # D, E, B, F missing
    with pytest.raises(ValueError):
        dv.comparisons(runs, np.random.default_rng(0))


# ================================================ final fix wave (I1, I2, I4)

from analysis import stats  # noqa: E402

ESC = lambda t: 34 if t < 300_000 else 100      # noqa: E731


def _h_obs_runs():
    return {'C': _cell(lambda t: 34), 'P': _cell(ESC), 'A': _cell(ESC), 'D': _cell(ESC),
            'E': _cell(lambda t: 34), 'B': _cell(lambda t: 36), 'F': _cell(lambda t: 34)}


def test_family_is_holm_at_one_sided_005_and_holds_is_the_decision():
    runs = _h_obs_runs()
    comps = dv.comparisons(runs, np.random.default_rng(0))
    assert dv.FAMILY_ALPHA == 0.05
    fam = comps['family']
    assert sorted(r['level'] for r in fam.values()) == pytest.approx(sorted(1 - 0.05 / k for k in range(1, 6)))
    for r in fam.values():
        assert r['holds'] == r['holm_significant'] == (r['label'] == stats.CONFIRMED)


def test_d_between_consumes_the_family_result_for_d_vs_c():
    comps = dv.comparisons(_h_obs_runs(), np.random.default_rng(0))
    assert comps['d_between_c_a']['lo_side'] is comps['family']['D']


def test_hypotheses_emit_labelled_clauses():
    runs = _h_obs_runs()
    v = dv.cell_verdicts(runs)
    table = dv.hypothesis_table(v, dv.comparisons(runs, np.random.default_rng(0)))
    h = table['H_obs']
    assert set(h['clauses']) == {'A escapes', 'D escapes', 'D equivalent to A', 'E does not escape',
                                 'B does not escape', 'F does not escape'}
    assert h['label'] == stats.CONFIRMED and h['consistent']
    assert table['H_reward']['label'] == stats.REFUTED
    assert table['H_reward']['clauses']['B escapes']['label'] == stats.REFUTED


def test_a_recorded_run_failure_makes_the_cell_descriptive():
    runs = _h_obs_runs()
    runs['D'] = runs['D'][:4]
    with pytest.raises(ValueError):
        dv.cell_verdicts(runs)                                  # without the recorded failure
    v = dv.cell_verdicts(runs, failed={'D': [3]})
    assert v['D']['descriptive'] and v['D']['failed_seeds'] == [3] and v['D']['escapes'] is None
    assert v['D']['n'] == 4 and v['gates_pass']
    with pytest.raises(ValueError):
        dv.cell_verdicts(runs, failed={'D': [2, 3]})            # 4 seeds but 2 recorded failures


def test_every_clause_depending_on_a_failed_cell_is_not_testable():
    runs = _h_obs_runs()
    runs['D'] = runs['D'][:4]
    v = dv.cell_verdicts(runs, failed={'D': [3]})
    comps = dv.comparisons(runs, np.random.default_rng(0), descriptive=('D',))
    assert comps['family']['D']['label'] == stats.NOT_TESTABLE
    assert comps['family']['A']['label'] == stats.CONFIRMED
    assert comps['d_equiv_a']['label'] == stats.NOT_TESTABLE
    assert comps['d_between_c_a']['label'] == stats.NOT_TESTABLE
    table = dv.hypothesis_table(v, comps)
    assert table['H_obs']['clauses']['D escapes']['label'] == stats.NOT_TESTABLE
    assert table['H_obs']['label'] == stats.INCONCLUSIVE               # nothing refuted, not all confirmed
    assert table['H_dones']['label'] == stats.REFUTED                  # does not depend on D


def test_gates_failing_marks_every_clause_descriptive_not_confirmed_or_refuted():
    """Spec §6: when C does not reproduce or P does not escape, every other
    cell is descriptive only -- not just the overall hypothesis label but
    each individual clause (e.g. an escape-rule clause that would otherwise
    read confirmed/refuted off the actual seed counts)."""
    runs = {'C': _cell(lambda t: 60), 'P': _cell(lambda t: 34), 'A': _cell(ESC), 'D': _cell(ESC),
            'E': _cell(lambda t: 34), 'B': _cell(lambda t: 36), 'F': _cell(lambda t: 34)}
    v = dv.cell_verdicts(runs)
    assert not v['gates_pass']                                   # C fails to plateau, P fails to escape
    comps = dv.comparisons(runs, np.random.default_rng(0))
    table = dv.hypothesis_table(v, comps)
    for h in table.values():
        assert h['label'] == stats.NOT_TESTABLE
        for clause in h['clauses'].values():
            assert clause['label'] == stats.DESCRIPTIVE


def test_a_failed_c_or_p_run_leaves_every_hypothesis_not_testable():
    runs = _h_obs_runs()
    runs['C'] = runs['C'][:4]
    v = dv.cell_verdicts(runs, failed={'C': [0]})
    assert not v['gates_pass']
    comps = dv.comparisons(runs, np.random.default_rng(0), descriptive=('C',))
    assert all(r['label'] == stats.NOT_TESTABLE for r in comps['family'].values())
    table = dv.hypothesis_table(v, comps)
    assert {h['label'] for h in table.values()} == {stats.NOT_TESTABLE}
