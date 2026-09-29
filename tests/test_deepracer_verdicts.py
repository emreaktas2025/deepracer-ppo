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
    table = dv.hypothesis_table(v, comps, np.random.default_rng(0))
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
    table = dv.hypothesis_table(v, comps, np.random.default_rng(0))
    assert not table['H_obs']['consistent']


def test_h_capacity_inconsistent_when_d_stays_with_c():
    """D stays at C's level while A and E escape: D is not between C and A
    (it's equal to C), so H_capacity is inconsistent."""
    esc = lambda t: 34 if t < 300_000 else 100
    runs = {'C': _cell(lambda t: 34), 'P': _cell(esc), 'A': _cell(esc), 'D': _cell(lambda t: 34),
            'E': _cell(esc), 'B': _cell(lambda t: 34), 'F': _cell(lambda t: 34)}
    v = dv.cell_verdicts(runs)
    comps = dv.comparisons(runs, np.random.default_rng(0))
    table = dv.hypothesis_table(v, comps, np.random.default_rng(0))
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
    table = dv.hypothesis_table(v, comps, np.random.default_rng(0))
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
