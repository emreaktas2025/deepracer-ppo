"""The main reset study's pass rules, checked on made-up records. No real run is read here."""
import numpy as np
import pytest

from analysis import reset_main as rm
from resets import main_sweep as ms


MADE_ON = dict(system='Linux', machine='x86_64', cpu='A', python='3.12.3', torch='2.11.0', numpy='2.2.4', gymnasium='1.1.1')


def record(length=500.0, ret=0.0, late_length=None, start=0.0, end=0.0, entropy=0.6):
    late_length = length if late_length is None else late_length
    return dict(final_window_length=length, final_window_return=ret, eval_return=ret, episodes=100, made_on=dict(MADE_ON),
                curve=dict(length=[10.0] * 14 + [late_length] * 6, start_value=[start] + [0.0] * 19,
                           end_value=[end] + [0.0] * 19, entropy=[entropy] + [0.3] * 19,
                           full_length=[0.0] * 20, early_end_return=[None] * 20, ret=[ret] * 20))


def as_predicted(seed=0) -> dict:
    """Twenty records per setting, shaped the way every prediction says."""
    rng = np.random.default_rng(seed)
    noise = lambda: float(rng.normal(0, 1))                                            # noqa: E731
    cells = {}
    for s in ms.settings():
        env, leak, leak_at, channel = key = (s['env'], s['leak'], s['leak_at'], s['channel'])
        flat = leak == 1.0 and channel != 'trace'                                      # the value channel at full strength
        if env == 'CartPole-v1':
            make = lambda: record(length=12 + noise() if flat else 480 + noise(),      # noqa: E731
                                  start=10 + noise(), end=(13 if flat and leak_at == 'all' else 9) + noise(),
                                  entropy=(0.43 if flat and leak_at == 'all' else 0.60) + 0.01 * noise())
        elif env.startswith('CartPole'):
            make = lambda: record(length=400 + noise())                                # noqa: E731
        elif env == 'Acrobot-v1':
            make = lambda: record(length=80, ret=(-82 if leak == 1.0 and leak_at == 'all' else -78) + noise())  # noqa: E731
        else:
            shorter = leak > 0 and channel != 'trace'
            make = lambda: record(ret=(70 if leak == 1.0 else 160) + 5 * noise(),      # noqa: E731
                                  late_length=(400 if shorter else 900) + 20 * noise())
        cells[key] = [make() for _ in ms.SEEDS]
    return cells


def test_a_run_has_learned_cartpole_when_its_late_episodes_last_a_hundred_steps():
    assert rm.learned(record(length=100.0)) and not rm.learned(record(length=99.9))


def test_a_count_prediction_needs_sixteen_of_twenty():
    assert rm.at_least([True] * 16 + [False] * 4)['passed']
    assert not rm.at_least([True] * 15 + [False] * 5)['passed']


def test_late_length_averages_the_last_thirty_percent_and_skips_empty_slices():
    r = record(late_length=300.0)
    r['curve']['length'][15] = None
    assert rm.late_length(r) == 300.0
    assert rm.climb_gap(record(start=10.0, end=13.5)) == -3.5


def test_every_prediction_passes_on_records_shaped_as_predicted():
    v = rm.verdicts(as_predicted())
    assert len(v['counts']) == 15 and len(v['family']) == 10
    assert all(c['passed'] for c in v['counts'].values())
    assert all(f['holds'] for f in v['family'].values())


def test_a_count_prediction_fails_when_its_setting_goes_the_other_way():
    cells = as_predicted()
    cells[('CartPole-v1', 1.0, 'terminations', 'trace')] = [record(length=12.0) for _ in ms.SEEDS]
    v = rm.verdicts(cells)
    failed = [name for name, c in v['counts'].items() if not c['passed']]
    assert failed == ['CartPole learns with the trace channel alone']


def test_a_comparison_fails_when_there_is_no_difference_and_the_rest_still_hold():
    cells = as_predicted()
    cells[('LunarLander-v3', 0.5, 'all', 'both')] = cells[('LunarLander-v3', 0.0, 'all', 'both')]
    v = rm.verdicts(cells)
    failed = [name for name, f in v['family'].items() if not f['holds']]
    assert failed == ['LunarLander: late episodes are shorter at leak 0.5']


def test_the_comparisons_are_tested_as_one_family_of_ten():
    """Holm's first step tests the smallest p at alpha / 10, so that member's interval is the
    widest. (`stats.holm_family` has its own tests; this checks it is given the whole family.)"""
    family = rm.verdicts(as_predicted())['family']
    assert max(f['level'] for f in family.values()) == pytest.approx(1 - rm.ALPHA / 10)
    assert sorted(f['step'] for f in family.values()) == list(range(10))


def test_the_report_has_a_row_for_every_setting_and_every_prediction():
    text = rm.report(as_predicted())
    assert text.count('\n| ') >= 30 + 15 + 10
    assert 'yes' in text and 'Passed' in text


def test_missing_runs_stop_the_report():
    cells = as_predicted()
    cells[('Acrobot-v1', 0.5, 'all', 'both')] = cells[('Acrobot-v1', 0.5, 'all', 'both')][:19]
    with pytest.raises(SystemExit, match='19'):
        rm.report(cells)


def test_the_early_climb_prediction_counts_seeds_where_a_fresh_start_is_valued_below_the_state_before_a_fall():
    """Compared with the theory's answer for leak 1, which is no gap at all, not with leak 0."""
    cells = as_predicted()
    name = 'CartPole at leak 1: early on, the critic values the state before a fall above a fresh start'
    assert rm.verdicts(cells)['counts'][name]['passed']
    cells[('CartPole-v1', 1.0, 'all', 'both')] = [record(length=12.0, start=10.0, end=10.0 - 0.5 * (-1) ** i, entropy=0.4)
                                                  for i in range(20)]
    assert rm.verdicts(cells)['counts'][name] == dict(count=10, of=20, passed=False)


def test_the_report_says_when_two_settings_were_the_same_runs():
    """On CartPole a time-out only happens once the agent balances. If it never does, leaking
    at every ending and leaking at real endings are the same computation, and the second
    prediction is not separate evidence."""
    cells = as_predicted()
    assert rm.same_runs(cells[('CartPole-v1', 1.0, 'all', 'both')], cells[('CartPole-v1', 1.0, 'terminations', 'both')]) == 0
    cells[('CartPole-v1', 1.0, 'terminations', 'both')] = cells[('CartPole-v1', 1.0, 'all', 'both')]
    assert rm.same_runs(cells[('CartPole-v1', 1.0, 'all', 'both')], cells[('CartPole-v1', 1.0, 'terminations', 'both')]) == 20
    assert '20 of 20 seeds' in rm.report(cells)


def _made_on(cells, edits):
    for (setting, i), change in edits.items():
        cells[setting][i]['made_on'].update(change)
    return cells


def test_runs_made_with_different_software_or_machine_types_are_not_scored_together():
    """Every comparison is between settings. If one setting ran on other hardware or another
    library version, the two differences could not be told apart."""
    lander = ('LunarLander-v3', 1.0, 'all', 'both')
    for change in (dict(machine='arm64', system='Darwin'), dict(torch='2.12.0')):
        cells = _made_on(as_predicted(), edits={(lander, 4): change})
        with pytest.raises(SystemExit, match='more than one setup'):
            rm.report(cells)


def test_different_processors_of_one_type_are_allowed_and_counted():
    cells = _made_on(as_predicted(), edits={(('Acrobot-v1', 0.5, 'all', 'both'), 2): dict(cpu='B')})
    text = rm.report(cells)
    assert 'Linux x86_64' in text and 'torch 2.11.0' in text and '2 processor models' in text
