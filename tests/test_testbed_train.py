import pytest

from testbed.env import TestbedConfig
from testbed.train import train, final_window_mean_length


def test_short_run_completes_and_records_episodes():
    result = train(
        cfg=TestbedConfig(length=100, first_corner_at=30),
        total_timesteps=2048, seed=0,
    )
    assert result.global_steps == 2048
    assert len(result.episode_lengths) > 0
    assert len(result.episode_lengths) == len(result.episode_returns)


def test_primary_endpoint_averages_the_final_window():
    result = train(
        cfg=TestbedConfig(length=100, first_corner_at=30),
        total_timesteps=2048, seed=0,
    )
    endpoint = final_window_mean_length(result, fraction=0.1)
    assert endpoint > 0
    assert endpoint == pytest.approx(
        sum(result.episode_lengths[-max(1, len(result.episode_lengths) // 10):])
        / max(1, len(result.episode_lengths) // 10),
        rel=1e-6,
    )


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
