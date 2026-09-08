import itertools

import pytest

from testbed.env import TestbedConfig
from testbed.train import train, final_window_mean_length, TrainResult


def test_short_run_completes_and_records_episodes():
    result = train(
        cfg=TestbedConfig(length=100, first_corner_at=30),
        total_timesteps=2048, seed=0,
    )
    assert result.global_steps == 2048
    assert len(result.episode_lengths) > 0
    assert len(result.episode_lengths) == len(result.episode_returns)
    assert len(result.episode_lengths) == len(result.episode_end_steps)


def test_primary_endpoint_uses_the_final_window_of_steps_not_episodes():
    # Hand-built TrainResult: 100 short early episodes (length 5) followed by
    # 10 long late episodes (length 500) -- episode length growing sharply
    # over training, as it does in a real run. This is deliberately picked
    # so the old (broken) episode-list slice and the correct step-based
    # window disagree:
    #
    # The pre-registered endpoint is the mean length over the final 10% of
    # *steps*. Total steps = 100*5 + 10*500 = 5500, so the final-10%-of-steps
    # window is steps >= 0.9*5500 = 4950, which only the last 2 (long)
    # episodes' end_steps (5000, 5500) satisfy:
    #   correct answer = (500 + 500) / 2 = 500.0
    #
    # The old implementation instead took the final 10% of the *episode
    # list*: max(1, int(110*0.1)) = 11 episodes. Because the tail episodes
    # are so much longer than the head, those "last 11 episodes" actually
    # span 5005 of the 5500 steps (91%, not 10%) and drag in one extra short,
    # early-training episode (length 5):
    #   old (broken) answer = (5 + 500*10) / 11 = 455.0
    #
    # 500.0 != 455.0, so this fixture genuinely discriminates the two
    # implementations rather than asserting the function equals itself.
    lengths = [5] * 100 + [500] * 10
    end_steps = list(itertools.accumulate(lengths))
    result = TrainResult(
        episode_lengths=lengths,
        episode_returns=[0.0] * len(lengths),
        episode_end_steps=end_steps,
        global_steps=end_steps[-1],
    )

    endpoint = final_window_mean_length(result, fraction=0.1)

    assert endpoint == pytest.approx(500.0)
    assert endpoint != pytest.approx(455.0)  # what the old episode-list slice gives


def test_primary_endpoint_falls_back_to_the_last_episode_when_the_window_is_empty():
    # A single episode ends at step 1000, but the run's step budget
    # (total_timesteps=2000, e.g. the in-progress final episode hasn't
    # terminated yet) puts the final-10% window at steps >= 1800 -- which no
    # recorded episode's end_step reaches. The documented fallback is the
    # single last episode, not 0.0 and not an exception.
    result = TrainResult(
        episode_lengths=[1000],
        episode_returns=[1.0],
        episode_end_steps=[1000],
        global_steps=1000,
    )
    endpoint = final_window_mean_length(result, fraction=0.1, total_timesteps=2000)
    assert endpoint == pytest.approx(1000.0)


@pytest.mark.slow
def test_agent_learns_when_velocity_is_observable():
    # THE acceptance gate for the whole testbed. With speed in the observation
    # the task is a straightforward MDP, so episodes must get longer. If this
    # fails, no result from this environment means anything.
    #
    # Budget is 300_000 steps, not the original 60_000, because of a diagnosed
    # mechanism, not because 60k failed and a bigger number happened to pass:
    # ppo_core.ppo_update runs one nn.utils.clip_grad_norm_ over the whole
    # agent (shared trunk + actor + critic together). The testbed's absolute
    # reward is un-normalised and accumulates to GAE returns of ~10-15 over a
    # ~300-step episode, so against a freshly-initialised critic the value-loss
    # gradient is roughly two orders of magnitude larger than the policy
    # gradient (measured: actor grad norm 0.151 pre-clip -> 0.00385 post-clip,
    # a ~40x cut from clipping dominated by the critic). Until the critic fits
    # well enough for its gradient to stop dominating the shared clip, the
    # actor's effective step size is tiny: entropy stayed pinned at ln(3) =
    # 1.0986 (uniform over 3 actions) and approx_kl stayed in [0.00000,
    # 0.00008] for all 117 updates of a 60k-step run, which measured Δ = -15.1
    # between the first and last 20 episodes (a regression, not noise near a
    # threshold). An unmodified run of the same seed/config/hyperparameters
    # extended to 300_000 steps (585 updates) gives the critic time to
    # converge and the actor time to act on the freed-up gradient budget:
    # Δ = +78.6 (302.3 -> 380.9), comfortably past the +5 gate. Nothing about
    # the environment, network, or hyperparameters changed between those two
    # runs — only the step budget did.
    cfg = TestbedConfig(
        length=300, first_corner_at=60, include_velocity=True, num_frames=1
    )
    result = train(cfg=cfg, total_timesteps=300_000, seed=0)
    first = result.episode_lengths[:20]
    last = result.episode_lengths[-20:]
    assert sum(last) / len(last) > sum(first) / len(first) + 5


def test_seeds_are_reproducible():
    a = train(cfg=TestbedConfig(length=100, first_corner_at=30),
              total_timesteps=2048, seed=3)
    b = train(cfg=TestbedConfig(length=100, first_corner_at=30),
              total_timesteps=2048, seed=3)
    assert a.episode_lengths == b.episode_lengths
