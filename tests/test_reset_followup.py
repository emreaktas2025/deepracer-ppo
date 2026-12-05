"""The exploratory second look at the main reset runs, checked on made-up records. No real run is read here."""
import pytest

from analysis import reset_followup as fu
from analysis import reset_main as rm
from resets import main_sweep as ms


def record(ret=0.0, late_length=500.0, to_limit=0.0, early=None, start=0.0, greedy=0.0, episodes=100):
    flat = lambda early_value, late_value: [early_value] * 14 + [late_value] * 6      # noqa: E731
    return dict(final_window_return=ret, final_window_length=late_length, eval_return=greedy, episodes=episodes,
                made_on=dict(system='Linux', machine='x86_64', cpu='A', python='3.12.5', torch='2.11.0',
                             numpy='2.2.4', gymnasium='1.1.1'),
                curve=dict(length=flat(10.0, late_length), full_length=flat(0.0, to_limit),
                           early_end_return=flat(-50.0, early), start_value=flat(-7.0, start)))


def grid(**kwargs) -> dict:
    return {rm.key(s['env'], s['leak'], s['leak_at'], s['channel']): [record(**kwargs) for _ in ms.SEEDS]
            for s in ms.settings()}


def test_late_averages_the_last_thirty_percent_of_a_curve_and_skips_empty_slices():
    r = record(to_limit=0.4)
    r['curve']['full_length'][16] = None
    r['curve']['full_length'][19] = 1.0            # five slices left: four at 0.4 and one at 1.0
    assert fu.late(r, 'full_length') == pytest.approx(0.52)


def test_a_curve_with_no_late_value_gives_none_and_is_left_out_of_the_mean():
    cells = grid(early=40.0)
    lander = rm.key(rm.LANDER)
    cells[lander][0] = record(early=None)          # every late episode of this run reached the time limit
    assert fu.late(cells[lander][0], 'early_end_return') is None
    row = fu.lander_rows(cells)[0]
    assert row['Return of the episodes that ended early'] == pytest.approx(40.0)


def test_the_lander_table_has_the_eight_settings_in_order_and_reports_interquartile_means():
    cells = grid(to_limit=0.2)
    # five runs far out: the interquartile mean drops them, a plain mean would give 0.4
    cells[rm.key(rm.LANDER, 0.5)] = [record(to_limit=0.2) for _ in range(15)] + [record(to_limit=1.0) for _ in range(5)]
    rows = fu.lander_rows(cells)
    assert [r['Setting'] for r in rows] == [
        'Correct trainer', 'Leak 0.5', 'Leak 0.9', 'Leak 0.99', 'Leak 1 (the bug)',
        'Leak 1, real endings only', 'Value part alone', 'Trace part alone']
    assert rows[1]['Ran to the time limit'] == pytest.approx(0.2)


def test_a_difference_is_the_first_setting_minus_the_second_with_an_interval_around_it():
    cells = grid(ret=100.0)
    trace, value = rm.key(rm.LANDER, 1.0, 'terminations', 'trace'), rm.key(rm.LANDER, 1.0, 'terminations', 'value')
    cells[trace] = [record(ret=200.0 + i) for i in range(20)]
    cells[value] = [record(ret=50.0 + i) for i in range(20)]
    d = fu.difference(cells, rm.final_return, trace, value)
    assert d['diff'] == pytest.approx(150.0) and 140 < d['lo'] <= d['diff'] <= d['hi'] < 160
    assert fu.difference(cells, rm.final_return, value, trace)['diff'] == pytest.approx(-150.0)


def test_a_difference_counts_the_seeds_whose_two_runs_were_the_same_computation():
    cells = grid()
    a, b = rm.key(rm.CARTPOLE, 1.0), rm.key(rm.CARTPOLE, 1.0, 'terminations')
    cells[b] = [record(episodes=100 if seed < 13 else 101) for seed in ms.SEEDS]
    assert fu.difference(cells, rm.final_return, a, b)['same'] == 3


def test_the_report_is_refused_on_a_grid_with_a_run_missing():
    cells = grid(early=1.0)
    cells[rm.key(rm.ACROBOT, 0.9)].pop()
    with pytest.raises(SystemExit, match='19 of 20'):
        fu.report(cells)


def test_the_report_says_it_is_exploratory_and_covers_every_benchmark():
    text = fu.report(grid(early=1.0))
    assert 'Exploratory' in text.splitlines()[2]
    assert all(f'| {env} |' in text for env in ms.BENCHMARKS)
