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
    # THE acceptance gate for the whole testbed. Revision 1's version of this
    # gate compared only ONE condition (include_velocity=True) against a
    # fixed "+5" threshold, which is exactly what let it pass with velocity
    # HIDDEN too (docs/findings/2026-09-08-testbed-validity.md C3: blind
    # Delta +73.8 > observable Delta +64.1 -- the blind run did better, and
    # the gate could not tell). Revision 2 runs both conditions, same seed,
    # config and budget, flipping only include_velocity, and requires the
    # observable run to beat the blind run -- not merely improve on its own
    # first 20 episodes.
    #
    # Budget is 300_000 steps (not 60_000) for the reason recorded in the
    # git history of this test: ppo_core.ppo_update clips actor and critic
    # gradients together, and the critic needs time to fit before the
    # actor's effective step size stops being crushed by that shared clip.
    #
    # Measured after R1 (inertia 0.96) + R2 (max_episode_steps=400), same
    # seed=0, cfg = TestbedConfig(length=300, first_corner_at=60,
    # num_frames=1), total_timesteps=300_000:
    #
    #   include_velocity=True:  first-20 mean 380.85, last-20 mean 345.45
    #                           (Delta -35.4 -- episodes got SHORTER)
    #   include_velocity=False: first-20 mean 381.90, last-20 mean 400.00
    #                           (Delta +18.1 -- episodes got LONGER)
    #
    # Neither run's last-20 window contains a single crash (episode_terminated
    # is all-False in both). What actually happened, read off episode_lengths
    # directly: every one of the observable run's last 20 episodes ends
    # below the 400-step cap (337-356 steps) -- it is finishing the 300-cell
    # track, faster than at the start of training. Every one of the blind
    # run's last 20 episodes is exactly 400 -- max_episode_steps -- it has
    # learned to never crash and never finish, just idle to the cap. That is
    # the C2/C3 dawdling optimum surviving R2 in a new form: the cap bounds
    # it at a fixed length instead of letting it grow unboundedly, but it is
    # still reward-optimal-looking enough for the velocity-blind agent to
    # find it, and it is indistinguishable from "textbook capacity" once you
    # only look at whether length went up.
    #
    # Consequence: under raw episode length, the blind run's number goes UP
    # and the observable run's number goes DOWN, so no length-based
    # assertion of "observable beats blind" can be satisfied by what was
    # actually measured. This is reported, not patched around by inertia or
    # by fitting a different threshold -- see spec Revision 2 §0 and the
    # task's explicit instruction not to search upward through inertia
    # values. The assertion below is written against the real numbers and is
    # expected to fail; a fix (if the project owner decides one is needed)
    # is a reward or endpoint change, which is outside this task's scope
    # (reward functions are on the must-not-touch list).
    #
    # What this assertion would catch if it passed: an observable run whose
    # *trained* policy (last-20 window) is unambiguously better than the
    # blind run's trained policy on the one number this testbed's primary
    # endpoint is built from (mean episode length, final-10%-of-steps
    # window) -- ruling out exactly the C3 failure mode where a hidden
    # dependent variable (speed) makes the blind condition look equal or
    # better.
    common = dict(length=300, first_corner_at=60, num_frames=1)
    observable = train(
        cfg=TestbedConfig(include_velocity=True, **common),
        total_timesteps=300_000, seed=0,
    )
    blind = train(
        cfg=TestbedConfig(include_velocity=False, **common),
        total_timesteps=300_000, seed=0,
    )

    obs_first, obs_last = observable.episode_lengths[:20], observable.episode_lengths[-20:]
    blind_first, blind_last = blind.episode_lengths[:20], blind.episode_lengths[-20:]
    obs_last_mean = sum(obs_last) / len(obs_last)
    blind_last_mean = sum(blind_last) / len(blind_last)

    assert obs_last_mean > blind_last_mean, (
        f'observable last-20 mean length {obs_last_mean:.1f} does not beat '
        f'blind last-20 mean length {blind_last_mean:.1f} '
        f'(observable first-20 {sum(obs_first)/len(obs_first):.1f}, '
        f'blind first-20 {sum(blind_first)/len(blind_first):.1f}) -- the '
        f'learning gate cannot discriminate at inertia=0.96; report BLOCKED '
        f'with these four numbers rather than adjusting inertia or the '
        f'assertion (spec Revision 2 §0).'
    )


def test_seeds_are_reproducible():
    a = train(cfg=TestbedConfig(length=100, first_corner_at=30),
              total_timesteps=2048, seed=3)
    b = train(cfg=TestbedConfig(length=100, first_corner_at=30),
              total_timesteps=2048, seed=3)
    assert a.episode_lengths == b.episode_lengths
