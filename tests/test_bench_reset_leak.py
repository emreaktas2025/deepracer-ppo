"""The reset-leak dial on the benchmark trainer.

`episode_end_inputs` turns what the environments report at an episode end into what GAE is
given. These tests pin its two ends to the two trainers this project already has (the correct
one and the one with the bug) and check the arithmetic in between by hand.
"""
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks.train import (
    bootstrap_timeouts, episode_end_inputs, final_window_mean_return, keep_channel, start_and_end_values,
    train_benchmark,
)
from src.ppo_core import compute_gae

GAMMA = 0.5
RECORDS = Path(__file__).resolve().parent.parent / 'deepracer' / 'sweeps' / 'rev8' / 'bench'


def advantages(te, tr, leak, leak_at, lam=0.0, v_final=10.0):
    """One environment, four steps. The episode ends on step 1 as `te`/`tr` say; steps 2 and 3
    belong to the next episode. Values are 1, 2, 3, 4, then 5 after the rollout."""
    rewards, flags = [], [torch.zeros(1)]
    for t in range(4):
        ends = t == 1
        rew, flag = episode_end_inputs(
            torch.ones(1), np.array([te and ends]), np.array([tr and ends]),
            lambda mask: torch.full((int(mask.sum()),), v_final), GAMMA, leak, leak_at)
        rewards.append(rew); flags.append(flag)
    adv, _ = compute_gae(torch.stack(rewards), torch.tensor([[1.0], [2.0], [3.0], [4.0]]),
                         torch.stack(flags[:4]), torch.tensor([5.0]), flags[4], GAMMA, lam)
    return adv[:, 0].tolist()


@pytest.mark.parametrize('leak, expected', [
    (0.0, 1 - 2),                        # a real ending: nothing beyond the reward
    (1.0, 1 + GAMMA * 3 - 2),            # the bug: the next episode's first value, in full
    (0.4, 1 + 0.4 * GAMMA * 3 - 2),      # 40% of it
])
def test_a_termination_bootstraps_the_leaked_share_of_the_next_episodes_first_value(leak, expected):
    assert advantages(te=True, tr=False, leak=leak, leak_at='all')[1] == pytest.approx(expected)


@pytest.mark.parametrize('leak, expected', [
    (0.0, 1 + GAMMA * 10 - 2),                                # correct: the value of where it was cut off
    (1.0, 1 + GAMMA * 3 - 2),                                 # the bug: the value of the start line
    (0.4, 1 + 0.6 * GAMMA * 10 + 0.4 * GAMMA * 3 - 2),        # a 60/40 mix of the two
])
def test_a_timeout_mixes_the_cut_off_states_value_with_the_start_states(leak, expected):
    assert advantages(te=False, tr=True, leak=leak, leak_at='all')[1] == pytest.approx(expected)


@pytest.mark.parametrize('leak', (0.0, 0.4, 1.0))
def test_leaking_at_terminations_only_leaves_timeouts_correct(leak):
    assert advantages(te=False, tr=True, leak=leak, leak_at='terminations')[1] == pytest.approx(1 + GAMMA * 10 - 2)
    assert advantages(te=True, tr=False, leak=leak, leak_at='terminations')[1] == pytest.approx(1 + leak * GAMMA * 3 - 2)


def test_the_leak_also_carries_the_next_episodes_advantage_back():
    cut = advantages(te=True, tr=False, leak=0.0, leak_at='all', lam=1.0)
    full = advantages(te=True, tr=False, leak=1.0, leak_at='all', lam=1.0)
    assert cut[2] == full[2]                                             # the next episode itself is untouched
    assert full[1] == pytest.approx((1 + GAMMA * 3 - 2) + GAMMA * full[2])


def _random_rollout(seed, T=64, B=3):
    rng = np.random.default_rng(seed)
    te = rng.random((T, B)) < 0.10
    tr = (rng.random((T, B)) < 0.05) & ~te
    return dict(te=te, tr=tr, rewards=torch.tensor(rng.normal(size=(T, B)), dtype=torch.float32),
                values=torch.tensor(rng.normal(size=(T, B)), dtype=torch.float32),
                v_final=torch.tensor(rng.normal(size=(T, B)), dtype=torch.float32),
                last_value=torch.tensor(rng.normal(size=B), dtype=torch.float32))


def _gae_through_the_dial(r, leak, leak_at):
    T, B = r['te'].shape
    rewards, flags = [], [torch.zeros(B)]
    for t in range(T):
        rew, flag = episode_end_inputs(r['rewards'][t].clone(), r['te'][t], r['tr'][t],
                                       lambda mask, t=t: r['v_final'][t][torch.tensor(mask)], 0.97, leak, leak_at)
        rewards.append(rew); flags.append(flag)
    return compute_gae(torch.stack(rewards), r['values'], torch.stack(flags[:T]), r['last_value'], flags[T], 0.97, 0.9)[0]


@pytest.mark.parametrize('seed', range(3))
def test_leak_zero_is_the_correct_trainer(seed):
    """Bit for bit what the trainer did before the dial existed: time-outs bootstrap from the
    cut-off state, and the flag after any episode end is 1."""
    r = _random_rollout(seed)
    T, B = r['te'].shape
    rewards, dones = [], [torch.zeros(B)]
    for t in range(T):
        rewards.append(bootstrap_timeouts(r['rewards'][t].clone(), r['te'][t], r['tr'][t],
                                          lambda mask, t=t: r['v_final'][t][torch.tensor(mask)], 0.97))
        dones.append(torch.tensor(r['te'][t] | r['tr'][t], dtype=torch.float32))
    before = compute_gae(torch.stack(rewards), r['values'], torch.stack(dones[:T]), r['last_value'], dones[T], 0.97, 0.9)[0]
    for leak_at in ('all', 'terminations'):
        assert torch.equal(_gae_through_the_dial(r, 0.0, leak_at), before)


@pytest.mark.parametrize('seed', range(3))
def test_full_leak_everywhere_is_the_trainer_with_the_bug(seed):
    """The archived DeepRacer loop cleared the flag after every reset and added no time-out
    bootstrap. So GAE saw raw rewards and a done flag that was never set."""
    r = _random_rollout(seed)
    bugged = compute_gae(r['rewards'], r['values'], torch.zeros_like(r['rewards']), r['last_value'],
                         torch.zeros(r['te'].shape[1]), 0.97, 0.9)[0]
    assert torch.equal(_gae_through_the_dial(r, 1.0, 'all'), bugged)


@pytest.mark.parametrize('kwargs', [dict(reset_leak=-0.1), dict(reset_leak=1.5), dict(reset_leak=0.5, leak_at='resets')])
def test_the_trainer_refuses_a_leak_it_cannot_interpret(kwargs):
    with pytest.raises(ValueError):
        train_benchmark('CartPole-v1', 'full', 0, total_timesteps=256, **kwargs)


def test_the_recurrent_arm_refuses_a_leak():
    """Its update splits sequences at episode starts using the same flag, so a leaked flag
    would change more than the advantage. The reset study does not use it."""
    with pytest.raises(NotImplementedError):
        train_benchmark('CartPole-v1', 'masked_gru', 0, total_timesteps=256, reset_leak=0.5)


@pytest.mark.skipif((sys.platform, platform.machine()) != ('darwin', 'arm64'),
                    reason='the saved record was made on Apple Silicon; exact results differ by CPU')
def test_at_leak_zero_a_registered_run_still_reproduces_exactly():
    saved = json.loads((RECORDS / 'CartPole-v1__full__seed6.json').read_text())
    p = saved['provenance']
    r = train_benchmark(p['env'], p['arm'], p['seed'], total_timesteps=p['budget'], eval_episodes=p['eval_episodes'],
                        reset_leak=0.0)
    assert final_window_mean_return(r, p['budget']) == saved['final_window_return']
    assert sum(r.eval_returns) / len(r.eval_returns) == saved['eval_return']
    assert len(r.episode_returns) == saved['episodes']
    assert len(r.episode_lengths) == saved['episodes'] and sum(r.episode_lengths) <= r.global_steps


# The leak does two things at an ending. It adds the next episode's first value to the last
# step's target (the value channel), and it carries the next episode's advantage back into the
# old one (the trace channel). `keep_channel` leaves one of them in place.

def channel_advantages(channel, leak=1.0, lam=1.0):
    """The four-step rollout above with a termination on step 1, keeping one channel."""
    rewards, flags, leaked = [], [torch.zeros(1)], [torch.zeros(1)]
    for t in range(4):
        ends = np.array([t == 1])
        rew, flag = episode_end_inputs(torch.ones(1), ends, np.array([False]), None, GAMMA, leak, 'all')
        rewards.append(rew); flags.append(flag); leaked.append(torch.tensor(ends, dtype=torch.float32) - flag)
    values, last_value = torch.tensor([[1.0], [2.0], [3.0], [4.0]]), torch.tensor([5.0])
    rew, dones, last_done = keep_channel(channel, torch.stack(rewards), values, torch.stack(flags[:4]), last_value,
                                         flags[4], torch.stack(leaked[:4]), leaked[4], GAMMA)
    return compute_gae(rew, values, dones, last_value, last_done, GAMMA, lam)[0][:, 0].tolist()


def test_the_value_channel_adds_the_start_value_and_carries_no_advantage_back():
    adv = channel_advantages('value', leak=0.4)
    assert adv[1] == pytest.approx(1 + 0.4 * GAMMA * 3 - 2)
    assert adv[0] == pytest.approx((1 + GAMMA * 2 - 1) + GAMMA * adv[1])       # within the episode, as usual


def test_the_trace_channel_carries_the_advantage_back_and_adds_no_value():
    adv = channel_advantages('trace', leak=0.4)
    assert adv[1] == pytest.approx((1 - 2) + 0.4 * GAMMA * adv[2])


def test_the_two_channels_together_are_the_leak():
    both, value, trace = (channel_advantages(c, leak=0.4) for c in ('both', 'value', 'trace'))
    correct = advantages(te=True, tr=False, leak=0.0, leak_at='all', lam=1.0)
    assert both == advantages(te=True, tr=False, leak=0.4, leak_at='all', lam=1.0)
    # at the ending the two parts add up; one step back the sum is discounted once more
    assert both[1] - correct[1] == pytest.approx((value[1] - correct[1]) + (trace[1] - correct[1]))
    assert both[0] - correct[0] == pytest.approx(GAMMA * (both[1] - correct[1]))


def _gae_keeping(r, channel, leak, leak_at, lam):
    T, B = r['te'].shape
    rewards, flags, leaked = [], [torch.zeros(B)], [torch.zeros(B)]
    for t in range(T):
        rew, flag = episode_end_inputs(r['rewards'][t].clone(), r['te'][t], r['tr'][t],
                                       lambda mask, t=t: r['v_final'][t][torch.tensor(mask)], 0.97, leak, leak_at)
        rewards.append(rew); flags.append(flag)
        leaked.append(torch.tensor(r['te'][t] | r['tr'][t], dtype=torch.float32) - flag)
    rew, dones, last_done = keep_channel(channel, torch.stack(rewards), r['values'], torch.stack(flags[:T]),
                                         r['last_value'], flags[T], torch.stack(leaked[:T]), leaked[T], 0.97)
    return compute_gae(rew, r['values'], dones, r['last_value'], last_done, 0.97, lam)[0]


@pytest.mark.parametrize('seed', range(3))
def test_with_no_trace_to_carry_the_value_channel_is_the_whole_leak(seed):
    """At lambda 0 an advantage is one TD error, so there is nothing to carry back."""
    r = _random_rollout(seed)
    assert torch.allclose(_gae_keeping(r, 'value', 1.0, 'terminations', 0.0), _gae_keeping(r, 'both', 1.0, 'terminations', 0.0), atol=1e-6)
    assert torch.allclose(_gae_keeping(r, 'trace', 1.0, 'terminations', 0.0), _gae_keeping(r, 'both', 0.0, 'terminations', 0.0), atol=1e-6)


@pytest.mark.parametrize('channel', ('value', 'trace'))
def test_at_leak_zero_either_channel_is_the_correct_trainer(channel):
    r = _random_rollout(0)
    assert torch.equal(_gae_keeping(r, channel, 0.0, 'all', 0.9), _gae_keeping(r, 'both', 0.0, 'all', 0.9))


def test_one_channel_at_a_time_is_only_defined_for_real_endings():
    """At a time-out the leak also removes part of the cut-off state's value, which belongs to
    neither channel. The split is offered where it is clean."""
    with pytest.raises(ValueError):
        train_benchmark('CartPole-v1', 'full', 0, total_timesteps=256, reset_leak=1.0, leak_at='all', channel='value')
    with pytest.raises(ValueError):
        train_benchmark('CartPole-v1', 'full', 0, total_timesteps=256, reset_leak=1.0, leak_at='terminations', channel='sideways')


def test_the_critic_is_read_at_the_first_and_at_the_last_state_of_episodes():
    """`started[t]` is 1 when step t is an episode's first; the step before it was the last of
    the previous one. The flag after the rollout says whether its final step ended an episode."""
    values = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    started = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert start_and_end_values(values, started, torch.tensor([0.0, 0.0])) == (4.5, 2.5)       # firsts 3, 6; lasts 1, 4
    assert start_and_end_values(values, started, torch.tensor([1.0, 0.0])) == (4.5, pytest.approx(10 / 3))   # and 5 was one
    assert start_and_end_values(values, torch.zeros(3, 2), torch.zeros(2)) == (None, None)     # no episode ended here


def test_a_run_records_entropy_and_the_critic_at_episode_starts_and_ends_once_per_update():
    r = train_benchmark('CartPole-v1', 'full', 0, total_timesteps=4 * 8 * 32)
    assert len(r.entropy) == len(r.start_values) == len(r.end_values) == 4
    assert all(0.0 <= e <= np.log(2) + 1e-6 for e in r.entropy)           # two actions
    assert all(np.isfinite(v) for v in r.start_values + r.end_values)     # a random policy falls every rollout
