import numpy as np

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
