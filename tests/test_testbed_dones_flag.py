"""
`archived_dones_bug` on testbed.train.train (exploratory follow-up E3,
docs/exploratory/2026-10-02-dones-mechanism.md).

Off (the default) the trainer must be bit-identical to what it was before the
flag existed (pinned by tests/fixtures/testbed_dones_flag_golden.npz). On, it
mirrors the archived DeepRacer trainer (src/run.py): after an episode ends and
the env is reset, `next_done` is `done_after_reset(fix_dones=False)` = 0.0,
and, as in the archived trainer, no time-out bootstrap is added to the reward,
so every episode end (crash, time-out, finish) bootstraps from the next
episode's first value through GAE instead.
"""
import importlib.util
import platform
import sys
from pathlib import Path

import numpy as np
import pytest

import testbed.train as train_mod
from testbed.env import TestbedConfig

FIX = Path(__file__).resolve().parent / 'fixtures'
_spec = importlib.util.spec_from_file_location('dones_golden', FIX / 'make_testbed_dones_flag_golden.py')
golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(golden)
STORED = np.load(FIX / 'testbed_dones_flag_golden.npz')

# The stored arrays were recorded on an Apple Silicon Mac. Training on another kind of CPU gives
# floating-point results that differ in the last bits, so the exact comparison only runs there.
on_recording_cpu = pytest.mark.skipif(
    (sys.platform, platform.machine()) != ('darwin', 'arm64'),
    reason='stored arrays were recorded on Apple Silicon; exact float results differ by CPU')


def _assert_same(got: dict, want: dict, where: str):
    assert set(got) == set(want)
    for key in got:
        np.testing.assert_array_equal(got[key], want[key], err_msg=f'{where}/{key}')


@on_recording_cpu
@pytest.mark.parametrize('name', list(golden.CONFIGS))
def test_default_trainer_is_bit_identical_to_before_the_flag(name, monkeypatch):
    got = golden.capture(name, monkeypatch)
    _assert_same(got, {k.split('__', 1)[1]: STORED[k] for k in STORED.files if k.startswith(f'{name}__')},
                 name)


@pytest.mark.parametrize('name', list(golden.CONFIGS))
def test_explicit_false_is_bit_identical_to_the_default(name, monkeypatch):
    default = golden.capture(name, monkeypatch)
    explicit = golden.capture(name, monkeypatch, archived_dones_bug=False)
    _assert_same(explicit, default, name)


def _post_reset_indicator(end_steps, num_steps):
    """(done indicator for the first rollout's steps, last_done after it).
    An episode that ends at 1-based global step e makes 0-based step e the
    first observation of the next episode; e == num_steps lands on the
    rollout edge, i.e. on last_done."""
    ind = np.zeros(num_steps, dtype=np.float32)
    last = 0.0
    for e in end_steps:
        if e < num_steps:
            ind[e] = 1.0
        elif e == num_steps:
            last = 1.0
    return ind, last


@pytest.mark.parametrize('name', list(golden.CONFIGS))
def test_flag_changes_the_dones_buffer_exactly_at_post_reset_steps(name, monkeypatch):
    off = golden.capture(name, monkeypatch, archived_dones_bug=False)
    on = golden.capture(name, monkeypatch, archived_dones_bug=True)
    n = golden.NUM_STEPS
    # The first rollout is collected before any update, so both runs see the
    # same trajectory: same values, same post-reset positions.
    np.testing.assert_array_equal(on['values'][0], off['values'][0])
    ind, last = _post_reset_indicator(off['episode_end_steps'], n)
    assert ind.sum() > 0
    np.testing.assert_array_equal(off['dones'][0], ind)
    assert off['last_done'][0] == last
    changed = np.flatnonzero(off['dones'][0] != on['dones'][0])
    np.testing.assert_array_equal(changed, np.flatnonzero(ind))
    # Over the whole run the archived semantics never mark a done: every
    # post-reset step and every rollout-edge reset carries 0.0.
    assert not on['dones'].any() and not on['last_done'].any()
    # Same episode bookkeeping as the off run for the first rollout.
    first_on = [e for e in on['episode_end_steps'] if e <= n]
    first_off = [e for e in off['episode_end_steps'] if e <= n]
    assert first_on == first_off


def test_flag_drops_the_timeout_bootstrap_like_the_archived_trainer(monkeypatch):
    # 'capped': every episode is a 40-step time-out, so the first 128-step
    # rollout holds time-outs ending at steps 40, 80 and 120.
    off = golden.capture('capped', monkeypatch, archived_dones_bug=False)
    on = golden.capture('capped', monkeypatch, archived_dones_bug=True)
    n = golden.NUM_STEPS
    capped_idx = [e - 1 for e, te, fin in zip(off['episode_end_steps'], off['episode_terminated'],
                                               off['episode_finished']) if e <= n and not te and not fin]
    assert capped_idx == [39, 79, 119]
    diff = np.flatnonzero(off['rewards'][0] != on['rewards'][0])
    np.testing.assert_array_equal(diff, capped_idx)
    # Off: r + gamma * V(s_final) (> r here, the critic is positive); on: the raw reward.
    assert (off['rewards'][0][capped_idx] != on['rewards'][0][capped_idx]).all()


def test_timeout_bootstrap_is_not_called_with_the_flag_on(monkeypatch):
    calls = []
    monkeypatch.setattr(train_mod, 'timeout_bootstrap', lambda *a, **k: calls.append(a) or a[0])
    golden.capture('capped', monkeypatch, archived_dones_bug=True)
    assert calls == []


def test_flag_is_rejected_for_the_gru_trainer():
    with pytest.raises(ValueError, match='archived_dones_bug'):
        train_mod.train(TestbedConfig(policy='gru'), total_timesteps=128, seed=0, num_steps=64,
                        archived_dones_bug=True)
