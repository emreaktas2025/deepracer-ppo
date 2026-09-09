import itertools

import pytest

from testbed.env import TestbedConfig
from testbed.train import train, final_window_mean_length, finish_rate, TrainResult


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
    # THE acceptance gate for the whole testbed. Revision 1's version of this
    # gate compared only ONE condition (include_velocity=True) against a
    # fixed "+5" threshold, which is exactly what let it pass with velocity
    # HIDDEN too (docs/findings/2026-09-08-testbed-validity.md C3: blind
    # Delta +73.8 > observable Delta +64.1). Revision 2 ran both conditions
    # and required observable to beat blind on mean episode length, but
    # measured that raw length inverts once a step cap exists: the
    # observable run improved by finishing *faster* (shorter episodes) while
    # the blind run converged to idling at the cap (longer episodes), so a
    # length-based "observable beats blind" assertion could not be satisfied
    # by the actual measured behaviour. Revision 3 makes finish rate --
    # fraction of episodes reaching the end of the track within
    # max_episode_steps -- this tier's pre-registered primary endpoint
    # (spec §0) for exactly that reason: it is monotone in performance and
    # immune to the length inversion.
    #
    # Budget is 300_000 steps (not 60_000) for the reason recorded in the
    # git history of this test: ppo_core.ppo_update clips actor and critic
    # gradients together, and the critic needs time to fit before the
    # actor's effective step size stops being crushed by that shared clip.
    #
    # Measured after R1 (inertia 0.96) + Revision 3's corrected config
    # (length=400, first_corner_at=100, max_episode_steps=500 -- all
    # defaults, no overrides here), same seed=0, total_timesteps=300_000:
    #
    #   include_velocity=True:  first-20 finish rate 0.75, last-20 1.00
    #                           (mean length 492.55 -> 484.5, descriptive only)
    #   include_velocity=False: first-20 finish rate 0.35, last-20 0.15
    #                           (mean length 498.30 -> 499.65, descriptive only)
    #
    # Neither run's last-20 window contains a single crash (episode_terminated
    # all-False in both) -- the blind run's 85% non-finish rate in the last
    # window is idling out the cap, not crashing, which is exactly the
    # C2/C3 dawdling optimum the length metric could not see through
    # (Revision 2's finding). Finish rate separates the two runs cleanly:
    # the observable agent learns to reliably complete the track (0.75 ->
    # 1.00) while the blind agent's completion rate *falls* over training
    # (0.35 -> 0.15) as it learns caution costs less than the risk of
    # finishing blind.
    #
    # What this assertion catches: an observable run whose last-20 finish
    # rate is not strictly better than the blind run's -- ruling out the
    # C3 failure mode where a hidden dependent variable (speed) makes the
    # blind condition look equal or better, now on the metric that cannot
    # be gamed by dawdling to the cap or by crashing early.
    common = dict(num_frames=1)   # length/first_corner_at/max_episode_steps: defaults
    observable = train(
        cfg=TestbedConfig(include_velocity=True, **common),
        total_timesteps=300_000, seed=0,
    )
    blind = train(
        cfg=TestbedConfig(include_velocity=False, **common),
        total_timesteps=300_000, seed=0,
    )

    obs_last_finished = observable.episode_finished[-20:]
    blind_last_finished = blind.episode_finished[-20:]
    obs_finish_rate = finish_rate(obs_last_finished)
    blind_finish_rate = finish_rate(blind_last_finished)

    assert obs_finish_rate > blind_finish_rate, (
        f'observable last-20 finish rate {obs_finish_rate:.2f} does not beat '
        f'blind last-20 finish rate {blind_finish_rate:.2f} -- the learning '
        f'gate cannot discriminate at the pre-registered config; report '
        f'BLOCKED with these numbers rather than adjusting inertia, the '
        f'corner, or the assertion (spec Revision 3 §0).'
    )


def test_seeds_are_reproducible():
    a = train(cfg=TestbedConfig(length=100, first_corner_at=30),
              total_timesteps=2048, seed=3)
    b = train(cfg=TestbedConfig(length=100, first_corner_at=30),
              total_timesteps=2048, seed=3)
    assert a.episode_lengths == b.episode_lengths
