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
