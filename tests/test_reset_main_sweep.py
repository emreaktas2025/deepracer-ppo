"""The reset study's main grid: what is run, with which seeds, and what is kept from each run."""
import subprocess
from collections import Counter

import numpy as np
import pytest

from resets import main_sweep as ms
from resets import sweep as pilot


def test_the_grid_is_thirty_settings_of_twenty_seeds():
    grid = ms.grid()
    assert len(grid) == 600
    per_setting = Counter((j['env'], j['leak'], j['leak_at'], j['channel']) for j in grid)
    assert len(per_setting) == 30 and set(per_setting.values()) == {20}
    assert len({ms.record_name(j) for j in grid}) == 600


def test_no_seed_was_used_in_the_pilot_or_in_the_registered_runs():
    assert not set(ms.SEEDS) & set(pilot.SEEDS)
    assert min(ms.SEEDS) > 9                                   # the registered benchmark runs used seeds 0 to 9


def test_each_question_has_its_settings():
    cells = {(j['env'], j['leak'], j['leak_at'], j['channel']) for j in ms.grid()}
    for env in ('CartPole-v1', 'Acrobot-v1', 'LunarLander-v3'):
        for leak in (0.0, 0.5, 0.9, 0.99, 1.0):                # how much leak it takes
            assert (env, leak, 'all', 'both') in cells
        for channel in ('both', 'value', 'trace'):             # which part of the leak does it
            assert (env, 1.0, 'terminations', channel) in cells
    for env in ('CartPole-step0-fall1', 'CartPole-step1-fall1', 'CartPole-step1-fall10'):
        assert {(env, 0.0, 'all', 'both'), (env, 1.0, 'all', 'both')} <= cells      # does a penalty for falling undo it


def test_one_channel_alone_is_only_run_where_the_split_is_defined():
    for j in ms.grid():
        assert j['channel'] == 'both' or (j['leak_at'], j['leak']) == ('terminations', 1.0)


def test_the_correct_trainer_is_run_once_per_environment():
    """At leak 0 `leak_at` and `channel` change nothing, so one setting serves every comparison."""
    zero = Counter(j['env'] for j in ms.grid() if j['leak'] == 0.0)
    assert set(zero.values()) == {20}


def test_a_per_update_series_is_averaged_into_equal_slices_of_training():
    assert ms.in_slices([1.0, 3.0, None, 5.0, None, None], bins=3) == [2.0, 5.0, None]
    assert ms.in_slices([], bins=2) == [None, None]


def _git(tag_exists=True, descends=True, tagged=None, dirty=''):
    def fake_run(cmd, **kw):
        if cmd[:2] == ['git', 'rev-parse']:
            return subprocess.CompletedProcess(cmd, 0 if tag_exists else 1, stdout=b'', stderr=b'')
        if cmd[:2] == ['git', 'merge-base']:
            return subprocess.CompletedProcess(cmd, 0 if descends else 1, stdout=b'', stderr=b'')
        if cmd[:2] == ['git', 'ls-tree']:
            return subprocess.CompletedProcess(cmd, 0, stdout='\n'.join(ms.FROZEN), stderr='')
        if cmd[:2] == ['git', 'diff']:
            return subprocess.CompletedProcess(cmd, 0, stdout=dirty if tagged is None else tagged, stderr='')
        raise AssertionError(f'unexpected command {cmd}')
    return fake_run


def test_the_sweep_refuses_to_run_before_the_predictions_are_tagged(monkeypatch):
    monkeypatch.setattr(ms.subprocess, 'run', _git(tag_exists=False))
    with pytest.raises(SystemExit, match=ms.TAG):
        ms.assert_frozen()


def test_the_sweep_refuses_to_run_from_a_history_without_the_tag(monkeypatch):
    monkeypatch.setattr(ms.subprocess, 'run', _git(descends=False))
    with pytest.raises(SystemExit, match='descend'):
        ms.assert_frozen()


def test_the_sweep_refuses_to_run_if_a_frozen_file_changed_since_the_tag(monkeypatch):
    monkeypatch.setattr(ms.subprocess, 'run', _git(dirty='analysis/reset_main.py\n'))
    with pytest.raises(SystemExit, match='analysis/reset_main.py'):
        ms.assert_frozen()


def test_the_sweep_runs_when_nothing_frozen_has_changed(monkeypatch):
    monkeypatch.setattr(ms.subprocess, 'run', _git())
    ms.assert_frozen()


def test_the_frozen_files_are_the_ones_that_decide_a_result():
    for path in ('analysis/reset_main.py', 'analysis/reset_theory.py', 'analysis/stats.py',
                 'deepracer/resets/main_sweep.py', 'deepracer/resets/cartpole.py',
                 'deepracer/benchmarks/train.py', 'deepracer/benchmarks/envs.py', 'deepracer/benchmarks/vec.py',
                 'deepracer/src/ppo_core.py'):
        assert path in ms.FROZEN
    for path in ms.FROZEN:
        assert (ms.REPO / path).exists(), path


def test_a_dry_run_needs_no_tag(monkeypatch, capsys):
    monkeypatch.setattr(ms, 'assert_frozen', lambda: pytest.fail('guard on a dry run'))
    assert ms.main(['--dry-run']) == 0
    assert '600 runs' in capsys.readouterr().out


def test_the_return_of_episodes_that_ended_before_the_time_limit_is_kept_per_slice():
    """On LunarLander this says whether shorter episodes are landings (high) or crashes (low)."""
    from benchmarks.train import BenchResult
    r = BenchResult(episode_returns=[-100.0, 200.0, 50.0, 30.0], episode_lengths=[80, 300, 1000, 1000],
                    episode_end_steps=[100, 400, 450, 900])
    assert ms.early_end_return(r, budget=1000, horizon=1000, bins=2) == [50.0, None]


@pytest.fixture
def short_cartpole(monkeypatch, tmp_path):
    """CartPole with 40 updates in place of 390, written to a temporary folder."""
    spec, horizon = ms.ENVS['CartPole-v1']
    monkeypatch.setitem(ms.ENVS, 'CartPole-v1', ({**spec, 'zoo': {**spec['zoo'], 'n_timesteps': 40 * 8 * 32}}, horizon))
    monkeypatch.setattr(ms, 'RAW', tmp_path)
    return tmp_path


@pytest.mark.parametrize('leak_at, channel', [('all', 'both'), ('terminations', 'value'), ('terminations', 'trace')])
def test_a_real_run_leaves_everything_the_analysis_reads(short_cartpole, leak_at, channel):
    from analysis import reset_main as rm
    job = dict(env='CartPole-v1', leak=1.0, leak_at=leak_at, channel=channel, seed=0)
    rec = ms._run(job)
    assert rec['provenance']['budget'] == 40 * 8 * 32 and rec['episodes'] > 0
    for measure in (rm.learned, rm.late_length, rm.climb_gap, rm.early_entropy, rm.final_return):
        assert np.isfinite(float(measure(rec)))
    assert all(len(rec['curve'][k]) == ms.BINS for k in ('ret', 'length', 'full_length', 'entropy', 'start_value',
                                                         'end_value', 'early_end_return'))
    assert ms._run(job) == rec                                   # the saved record is read back, not rerun


def test_a_saved_record_made_with_other_settings_is_refused(short_cartpole):
    job = dict(env='CartPole-v1', leak=0.0, leak_at='all', channel='both', seed=0)
    ms._run(job)
    spec, horizon = ms.ENVS['CartPole-v1']
    ms.ENVS['CartPole-v1'] = ({**spec, 'zoo': {**spec['zoo'], 'gamma': 0.9}}, horizon)
    with pytest.raises(SystemExit, match='refusing'):
        ms._run(job)


@pytest.fixture
def tagged_repo(monkeypatch, tmp_path):
    """A real git repository holding the frozen files, tagged. No fake git here."""
    def git(*args):
        subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', *args], cwd=tmp_path, check=True,
                       capture_output=True)
    git('init', '-q')
    for path in ms.FROZEN:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text('frozen\n')
    git('add', '.'); git('commit', '-qm', 'freeze'); git('tag', ms.TAG)
    monkeypatch.setattr(ms, 'REPO', tmp_path)
    return tmp_path, git


def test_in_a_real_repository_the_guard_passes_at_the_tag_and_after_unrelated_commits(tagged_repo):
    repo, git = tagged_repo
    ms.assert_frozen()
    (repo / 'README.md').write_text('results\n')
    git('add', '.'); git('commit', '-qm', 'results')
    ms.assert_frozen()


def test_in_a_real_repository_an_edit_to_a_frozen_file_is_caught_committed_or_not(tagged_repo):
    repo, git = tagged_repo
    (repo / 'analysis/reset_main.py').write_text('a prediction changed after the fact\n')
    with pytest.raises(SystemExit, match='analysis/reset_main.py'):
        ms.assert_frozen()
    git('commit', '-qam', 'edit')
    with pytest.raises(SystemExit, match='analysis/reset_main.py'):
        ms.assert_frozen()


def test_in_a_real_repository_a_tag_that_lacks_a_frozen_file_is_refused(tmp_path, monkeypatch):
    """`git diff` does not list a file the tag never had, so this needs its own check."""
    def git(*args):
        subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', *args], cwd=tmp_path, check=True,
                       capture_output=True)
    git('init', '-q')
    (tmp_path / 'README.md').write_text('early\n')
    git('add', '.'); git('commit', '-qm', 'too early'); git('tag', ms.TAG)
    for path in ms.FROZEN:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text('written after the tag\n')
    monkeypatch.setattr(ms, 'REPO', tmp_path)
    with pytest.raises(SystemExit, match='not in'):
        ms.assert_frozen()


def test_a_record_says_what_made_it(short_cartpole):
    import platform
    import torch
    rec = ms._run(dict(env='CartPole-v1', leak=0.0, leak_at='all', channel='both', seed=1))
    made = rec['made_on']
    assert (made['system'], made['machine'], made['torch']) == (platform.system(), platform.machine(), torch.__version__)
    assert set(made) == {'system', 'machine', 'cpu', 'python', 'torch', 'numpy', 'gymnasium'}
    assert 'made_on' not in rec['provenance']                    # where it ran is not part of what was asked for


def test_shards_split_the_grid_without_overlap_and_each_holds_every_setting():
    """On a cluster the shards may land on different processors. Every setting is spread over
    all of them, so a difference between nodes cannot pass for a difference between settings."""
    shards = [ms.shard(ms.ordered(), i, 8) for i in range(8)]
    names = [ms.record_name(j) for s in shards for j in s]
    assert len(names) == len(set(names)) == 600
    for s in shards:
        assert len({(j['env'], j['leak'], j['leak_at'], j['channel']) for j in s}) == 30


def test_the_longest_runs_come_first():
    budgets = [ms.ENVS[j['env']][0]['zoo']['n_timesteps'] for j in ms.ordered()]
    assert budgets == sorted(budgets, reverse=True)


def test_a_dry_run_of_one_shard_counts_only_its_runs(monkeypatch, capsys):
    monkeypatch.setattr(ms, 'assert_frozen', lambda: pytest.fail('guard on a dry run'))
    assert ms.main(['--dry-run', '--shard', '3/8']) == 0
    assert '75 runs' in capsys.readouterr().out


@pytest.mark.parametrize('bad', ['8/8', '-1/8', '3', 'a/b'])
def test_a_shard_that_does_not_exist_is_refused(bad):
    with pytest.raises(SystemExit):
        ms.main(['--dry-run', '--shard', bad])
