"""CartPole with its reward changed and nothing else: `step_reward` on every step, minus
`fall_penalty` on the step where the pole falls."""
import gymnasium as gym
import numpy as np
import pytest

from benchmarks.envs import make_env
from resets.cartpole import cartpole_spec

PUSH_RIGHT = [1] * 60          # the pole falls within a dozen steps
WOBBLE = [0, 1] * 30           # stays up for longer than five steps


def play(spec, actions, seed=3):
    env = make_env('CartPole', 'full', seed=0, spec=spec)
    obs, _ = env.reset(seed=seed)
    steps = []
    for a in actions:
        obs, r, te, tr, _ = env.step(a)
        steps.append((obs, r, te, tr))
        if te or tr:
            break
    return steps


def test_step_reward_one_and_no_penalty_is_cartpole_itself():
    ours = play(cartpole_spec(1.0, 0.0), PUSH_RIGHT)
    env = gym.make('CartPole-v1')
    obs, _ = env.reset(seed=3)
    for theirs_obs, r, te, tr in ours:
        obs, r0, te0, tr0, _ = env.step(1)
        np.testing.assert_array_equal(theirs_obs, np.asarray(obs, dtype=np.float32))
        assert (r, te, tr) == (r0, te0, tr0)
    assert ours[-1][2] and len(ours) < 60                     # it did fall


@pytest.mark.parametrize('step_reward, fall_penalty', [(0.0, 1.0), (1.0, 1.0), (1.0, 10.0)])
def test_the_fall_and_only_the_fall_pays_the_penalty(step_reward, fall_penalty):
    steps = play(cartpole_spec(step_reward, fall_penalty), PUSH_RIGHT)
    assert steps[-1][2]
    assert [r for _, r, _, _ in steps[:-1]] == [step_reward] * (len(steps) - 1)
    assert steps[-1][1] == step_reward - fall_penalty


def test_the_motion_does_not_depend_on_the_reward():
    a, b = play(cartpole_spec(1.0, 0.0), PUSH_RIGHT), play(cartpole_spec(0.0, 1.0), PUSH_RIGHT)
    assert len(a) == len(b)
    for (obs_a, *_), (obs_b, *_) in zip(a, b):
        np.testing.assert_array_equal(obs_a, obs_b)


def test_running_out_of_time_is_not_a_fall():
    spec = cartpole_spec(1.0, 10.0)
    spec['kwargs']['max_episode_steps'] = 5
    steps = play(spec, WOBBLE)
    assert len(steps) == 5 and steps[-1][2:] == (False, True)
    assert steps[-1][1] == 1.0


def test_the_spec_keeps_cartpoles_trainer_settings_and_time_limit():
    from benchmarks.envs import ENV_SPECS
    spec = cartpole_spec(0.0, 1.0)
    assert spec['zoo'] == ENV_SPECS['CartPole-v1']['zoo']
    assert len(play(cartpole_spec(1.0, 0.0), [0, 1] * 400)) <= 500
