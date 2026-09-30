"""run.py end to end against a fake simulator: flags, records, resume guard."""
import csv
import json
import os
import signal

import gymnasium as gym
import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), '..', 'deepracer')


class FakeDeepRacer(gym.Env):
    """Episodes of 7 steps; per-frame obs has DeepRacer's flat dimension."""
    def __init__(self, per_frame_dim):
        self.observation_space = gym.spaces.Box(0, 1, (per_frame_dim,), np.float32)
        self.action_space = gym.spaces.Discrete(15)
        self._t = 0
        self._rng = np.random.default_rng(0)

    def _obs(self):
        return self._rng.random(self.observation_space.shape[0], dtype=np.float32)

    def reset(self, **kw):
        self._t = 0
        return self._obs(), {}

    def step(self, action):
        self._t += 1
        done = self._t >= 7
        info = {'reward_params': {'progress': 5.0 * self._t, 'is_offtrack': done}}
        if done:
            info['episode'] = {'r': 1.0, 'l': self._t, 't': 0.5}
        return self._obs(), 0.1, done, False, info

    def close(self):
        pass


@pytest.fixture
def run_module(monkeypatch):
    monkeypatch.chdir(ROOT)
    import src.run as run_mod
    from src.transforms import FrameStack
    per_frame = FrameStack()._per_frame_dim
    monkeypatch.setattr(run_mod, 'make_environment',
                        lambda name, seed=0, **kw: FakeDeepRacer(per_frame))
    return run_mod


SMALL = dict(num_steps=16, minibatch_size=8, num_epochs=1, total_timesteps=32,
             save_every=1, seed=3, reward='v1', fix_dones=False)


def test_run_dir_gets_episodes_manifest_and_checkpoint(run_module, tmp_path, monkeypatch):
    monkeypatch.delenv('WORLD_NAME', raising=False)
    run_module.run(dict(SMALL), run_dir=str(tmp_path))
    rows = list(csv.DictReader(open(tmp_path / 'episodes.csv')))
    assert len(rows) == 4 and rows[0]['length'] == '7'      # 32 steps / 7-step episodes
    m = json.loads((tmp_path / 'manifest.json').read_text())
    assert m['completed'] is True
    assert m['config']['reward'] == 'v1' and m['config']['seed'] == 3
    assert m['config']['racing_line_world'] is None      # C1: v2's racing line pinned off
    assert (tmp_path / 'checkpoints' / 'ppo_agent_full.pt').exists()
    assert (tmp_path / 'final_model.pt').exists()


def test_resume_as_a_different_cell_is_refused(run_module, tmp_path):
    run_module.run(dict(SMALL), run_dir=str(tmp_path))
    with pytest.raises(RuntimeError, match='reward'):
        run_module.run(dict(SMALL, reward='v2'), resume=True, run_dir=str(tmp_path))


def test_sigusr1_stops_cleanly_with_a_checkpoint(run_module, tmp_path, monkeypatch):
    # SLURM sends USR1 before walltime; run.py must save and stop, not die
    real_step = FakeDeepRacer.step
    calls = {'n': 0}

    def step_then_signal(self, action):
        calls['n'] += 1
        if calls['n'] == 3:
            os.kill(os.getpid(), signal.SIGUSR1)
        return real_step(self, action)

    monkeypatch.setattr(FakeDeepRacer, 'step', step_then_signal)
    run_module.run(dict(SMALL, total_timesteps=160), run_dir=str(tmp_path))
    m = json.loads((tmp_path / 'manifest.json').read_text())
    assert m['completed'] is False
    assert m['sessions'][-1]['last_step'] == 16             # stopped after update 1
    assert (tmp_path / 'checkpoints' / 'ppo_agent_full.pt').exists()


def test_sigusr1_on_the_last_update_still_marks_the_manifest_completed(run_module, tmp_path, monkeypatch):
    # Regression for: a stop signal landing on the FINAL update recorded
    # completed=False even though every update ran, and since --resume then
    # starts past num_updates, the loop body never runs and never fixes it —
    # pace/run_cell.sh would requeue this cell forever.
    real_step = FakeDeepRacer.step
    calls = {'n': 0}

    def step_then_signal(self, action):
        calls['n'] += 1
        if calls['n'] == 20:      # SMALL: 2 updates of 16 steps; 20 is in update 2
            os.kill(os.getpid(), signal.SIGUSR1)
        return real_step(self, action)

    monkeypatch.setattr(FakeDeepRacer, 'step', step_then_signal)
    run_module.run(dict(SMALL), run_dir=str(tmp_path))
    m = json.loads((tmp_path / 'manifest.json').read_text())
    assert m['completed'] is True
    assert m['sessions'][-1]['last_step'] == 32

    # A --resume of an already-fully-run cell must be a safe no-op that
    # keeps completed True, not one that leaves it stuck or crashes.
    run_module.run(dict(SMALL), resume=True, run_dir=str(tmp_path))
    m2 = json.loads((tmp_path / 'manifest.json').read_text())
    assert m2['completed'] is True
    assert len(m2['sessions']) == 2


def test_checkpoints_are_written_atomically(run_module, tmp_path):
    # I2: torch.save goes to a same-directory temp file, then os.replace
    import torch
    run_module.run(dict(SMALL), run_dir=str(tmp_path))
    ckpts = tmp_path / 'checkpoints'
    assert not [p.name for p in ckpts.iterdir() if p.suffix == '.tmp']
    full = torch.load(ckpts / 'ppo_agent_full.pt', weights_only=False)
    assert full['global_step'] == 32 and full['update'] == 2


def test_a_failed_checkpoint_save_keeps_the_previous_file(run_module, tmp_path, monkeypatch):
    import torch
    path = tmp_path / 'ppo_agent_full.pt'
    run_module._atomic_torch_save({'update': 1}, str(path))
    real_save = torch.save

    def partial_then_die(obj, f):
        f.write(b'partial')
        raise OSError('disk full')

    monkeypatch.setattr(run_module.torch, 'save', partial_then_die)
    with pytest.raises(OSError, match='disk full'):
        run_module._atomic_torch_save({'update': 2}, str(path))
    monkeypatch.setattr(run_module.torch, 'save', real_save)
    assert torch.load(path, weights_only=False) == {'update': 1}
    assert [p.name for p in tmp_path.iterdir()] == ['ppo_agent_full.pt']


def test_a_session_that_died_before_its_first_checkpoint_does_not_block_retries(
        run_module, tmp_path, monkeypatch):
    # I3: run_cell.sh omits --resume when there is no full checkpoint, so the
    # retry is a fresh run that meets the dead session's episodes.csv.
    real_step = FakeDeepRacer.step
    calls = {'n': 0}

    def step_then_crash(self, action):
        calls['n'] += 1
        if calls['n'] == 25:                    # update 2; rows at steps 7, 14, 21
            raise RuntimeError('sim died')
        return real_step(self, action)

    monkeypatch.setattr(FakeDeepRacer, 'step', step_then_crash)
    with pytest.raises(RuntimeError, match='sim died'):
        run_module.run(dict(SMALL), run_dir=str(tmp_path))
    (tmp_path / 'checkpoints' / 'ppo_agent_full.pt').unlink()   # crash before the first save
    monkeypatch.setattr(FakeDeepRacer, 'step', real_step)

    run_module.run(dict(SMALL), run_dir=str(tmp_path))

    (aborted,) = tmp_path.glob('episodes.csv.aborted-*')
    assert [r['global_step'] for r in csv.DictReader(open(aborted))] == ['7', '14', '21']
    rows = list(csv.DictReader(open(tmp_path / 'episodes.csv')))
    assert [r['global_step'] for r in rows] == ['7', '14', '21', '28']
    m = json.loads((tmp_path / 'manifest.json').read_text())
    assert len(m['sessions']) == 2 and m['completed'] is True


def test_a_fresh_run_over_a_checkpointed_run_dir_is_still_refused(run_module, tmp_path):
    # the set-aside is only for a session that never checkpointed
    run_module.run(dict(SMALL), run_dir=str(tmp_path))
    with pytest.raises(FileExistsError):
        run_module.run(dict(SMALL), run_dir=str(tmp_path))
    assert not list(tmp_path.glob('episodes.csv.aborted-*'))


def test_a_retry_as_a_different_cell_is_refused_before_touching_the_run_dir(
        run_module, tmp_path):
    run_module.run(dict(SMALL), run_dir=str(tmp_path))
    (tmp_path / 'checkpoints' / 'ppo_agent_full.pt').unlink()
    with pytest.raises(RuntimeError, match='config_hash'):
        run_module.run(dict(SMALL, reward='v2'), run_dir=str(tmp_path))
    assert (tmp_path / 'episodes.csv').exists()
    assert not list(tmp_path.glob('episodes.csv.aborted-*'))


def test_stop_then_resume_gives_the_same_episode_count_as_one_uninterrupted_run(
        run_module, tmp_path, monkeypatch):
    # The requeue cycle end to end: SIGUSR1 mid-run, then --resume to completion.
    cfg = dict(SMALL, total_timesteps=160)              # 10 updates of 16 steps
    straight = tmp_path / 'straight'
    run_module.run(dict(cfg), run_dir=str(straight))
    expected = len(list(csv.DictReader(open(straight / 'episodes.csv'))))
    assert expected == 160 // 7

    real_step = FakeDeepRacer.step
    calls = {'n': 0}

    def step_then_signal(self, action):
        calls['n'] += 1
        if calls['n'] == 3:
            os.kill(os.getpid(), signal.SIGUSR1)
        return real_step(self, action)

    split = tmp_path / 'split'
    monkeypatch.setattr(FakeDeepRacer, 'step', step_then_signal)
    run_module.run(dict(cfg), run_dir=str(split))
    assert json.loads((split / 'manifest.json').read_text())['completed'] is False
    monkeypatch.setattr(FakeDeepRacer, 'step', real_step)
    run_module.run(dict(cfg), resume=True, run_dir=str(split))

    rows = list(csv.DictReader(open(split / 'episodes.csv')))
    steps = [int(r['global_step']) for r in rows]
    assert all(a < b for a, b in zip(steps, steps[1:]))          # strictly increasing
    assert len({tuple(r.values()) for r in rows}) == len(rows)    # no duplicate rows
    assert len(rows) == expected
    m = json.loads((split / 'manifest.json').read_text())
    assert m['completed'] is True and len(m['sessions']) == 2
    assert [s['start_step'] for s in m['sessions']] == [0, 16]


def test_manifest_hparams_are_exactly_run_records_shared_keys(run_module, tmp_path, monkeypatch):
    # Plan 4 Task 9 fix round 1: the PPO hyperparameters recorded in the
    # manifest are the ones named by src.run_record.MANIFEST_HPARAM_KEYS, the
    # single list protocol/build_protocol.py freezes and analysis/all.py checks.
    from src.run_record import HYPER_PARAMS_FILE, MANIFEST_HPARAM_KEYS
    monkeypatch.delenv('WORLD_NAME', raising=False)
    assert run_module.HYPER_PARAMS_PATH == HYPER_PARAMS_FILE
    run_module.run(dict(SMALL), run_dir=str(tmp_path))
    cfg = json.loads((tmp_path / 'manifest.json').read_text())['config']
    cell_keys = {'obs_dim', 'total_timesteps', 'seed', 'reward', 'stack_mode', 'num_frames',
                 'fix_dones', 'racing_line_world'}
    assert set(cfg) == cell_keys | set(MANIFEST_HPARAM_KEYS)
