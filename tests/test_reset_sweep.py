"""The reset pilot's bookkeeping: its grid, the record it saves per run, and its pass rules."""
import pytest

from analysis.reset_pilot import _higher_mean, _lower, at_least, cruises, report
from benchmarks.train import BenchResult
from resets.sweep import pilot_grid, record_name, summarise


def test_the_grid_has_ten_seeds_per_setting_and_no_duplicates():
    grid = pilot_grid()
    names = [record_name(job) for job in grid]
    assert len(set(names)) == len(names)
    settings = {(job['env'], job['leak']) for job in grid}
    assert len(grid) == 10 * len(settings)
    assert {leak for env, leak in settings if env == 'CartPole-v1'} == {0.0, 1.0}
    # both sides of the predicted threshold (0.816) are in the sprint-reward-10 sweep
    r10 = sorted(leak for env, leak in settings if env == 'SprintOrCruise-R10')
    assert r10[0] == 0.0 and r10[-1] == 1.0 and any(0.7 < x < 0.816 for x in r10) and any(0.816 < x < 0.9 for x in r10)


def test_summarise_bins_episodes_by_the_step_they_ended_on():
    r = BenchResult(episode_returns=[1.0, 3.0, 10.0, 20.0], episode_lengths=[5, 5, 50, 50],
                    episode_end_steps=[10, 40, 60, 100], global_steps=100)
    s = summarise(r, budget=100, horizon=50, bins=2)
    assert s['curve']['step'] == [50, 100]
    assert s['curve']['ret'] == [2.0, 15.0]
    assert s['curve']['length'] == [5.0, 50.0]
    assert s['curve']['full_length'] == [0.0, 1.0]        # share of episodes that ran to the time limit
    assert s['episodes'] == 4


def test_summarise_marks_a_bin_with_no_finished_episode_as_missing():
    r = BenchResult(episode_returns=[7.0], episode_lengths=[3], episode_end_steps=[90], global_steps=100)
    assert summarise(r, budget=100, horizon=50, bins=2)['curve']['ret'] == [None, 7.0]


def test_cruises_reads_the_final_policy_from_its_evaluation_return():
    assert cruises(dict(eval_return=200.0), horizon=200)
    assert not cruises(dict(eval_return=10.0), horizon=200)       # sprinted on step one for reward 10


@pytest.mark.parametrize('flags, need, passed', [([True] * 8 + [False] * 2, 8, True), ([True] * 7 + [False] * 3, 8, False)])
def test_at_least_counts_seeds(flags, need, passed):
    assert at_least(flags, need) == dict(count=sum(flags), of=10, passed=passed)


def test_lower_passes_only_when_the_whole_interval_is_below_zero():
    correct = [100.0, 101.0, 99.0, 100.5, 99.5, 100.0, 101.0, 99.0, 100.0, 100.0]
    clearly_lower = [x - 50 for x in correct]
    assert _lower(clearly_lower, correct)['passed'] and _lower(clearly_lower, correct)['hi'] < 0
    assert not _lower(correct, correct)['passed']                 # no difference is not "lower"
    assert not _lower([x + 50 for x in correct], correct)['passed']


def test_higher_mean_passes_only_when_the_whole_interval_is_above_zero():
    base = [0.1, 0.2, 0.1, 0.2, 0.1, 0.2, 0.1, 0.2, 0.1, 0.2]
    assert _higher_mean([x + 0.5 for x in base], base)['passed']
    assert not _higher_mean(base, base)['passed']


def _record(env, leak, seed, final, greedy, horizon, full_length):
    return dict(final_window_return=final, eval_return=greedy, episodes=10,
                curve=dict(step=[], ret=[], length=[], full_length=[full_length] * 20),
                provenance=dict(env=env, leak=leak, seed=seed, horizon=horizon))


def test_report_scores_every_prediction_on_made_up_results_that_match_the_theory():
    cells = {}
    def fill(env, leak, final, greedy, horizon, full_length=0.0):
        cells[(env, leak)] = [_record(env, leak, s, final + s, greedy, horizon, full_length) for s in range(10)]
    for leak in (0.0, 0.5, 0.7, 0.78):
        fill('SprintOrCruise-R10', leak, 190.0, 200.0, 200)
    for leak in (0.86, 0.95, 1.0):
        fill('SprintOrCruise-R10', leak, 10.0, 10.0, 200)
    for leak in (0.0, 0.5, 0.9, 0.99):
        fill('SprintOrCruise-R1', leak, 190.0, 200.0, 200)
    fill('SprintOrCruise-R1', 1.0, 2.0, 1.0, 200)
    fill('CartPole-v1', 0.0, 490.0, 500.0, 500); fill('CartPole-v1', 1.0, 20.0, 20.0, 500)
    fill('Acrobot-v1', 0.0, -80.0, -80.0, 500); fill('Acrobot-v1', 1.0, -400.0, -400.0, 500)
    fill('LunarLander-v3', 0.0, 150.0, 150.0, 1000, 0.1); fill('LunarLander-v3', 1.0, -100.0, -100.0, 1000, 0.6)
    text = report(cells)
    rows = [line for line in text.splitlines() if line.endswith('| yes |') or line.endswith('| no |')]
    assert len(rows) == 16 and all(line.endswith('| yes |') for line in rows)
