"""
The instrument-validity gate (study design §5.0, Revision 2).

No testbed cell may be interpreted as evidence about H_obs unless this passes:
a velocity-blind, single-frame, memoryless policy must be unable to survive
the configured default environment. Its survival in Revision 1 (crash rate
0/3 configs) is exactly what made that instrument unable to register the
observability effect -- see docs/findings/2026-09-08-testbed-validity.md C1.
"""
from __future__ import annotations

from testbed.env import RacingTestbedEnv, TestbedConfig
from testbed.reference_policies import BlindReferencePolicy


def _run_episode(seed: int) -> bool:
    """Returns True iff the blind policy crashes (terminates) the episode."""
    # A fresh TestbedConfig per seed, not one shared config reset with
    # different seeds: the track itself is built from cfg.seed (env.py's
    # __init__), so varying only env.reset(seed=...) on a shared config would
    # silently reuse the same track every time.
    cfg = TestbedConfig(seed=seed, include_velocity=False, num_frames=1)
    env = RacingTestbedEnv(cfg)
    policy = BlindReferencePolicy(mu=cfg.mu)
    obs, _ = env.reset(seed=seed)
    terminated = truncated = False
    while not (terminated or truncated):
        action = policy.act(obs)
        obs, _, terminated, truncated, _ = env.step(action)
    return terminated


def test_blind_policy_crashes_on_a_majority_of_episodes_at_the_default_config():
    # The configured default environment (TestbedConfig() with no overrides)
    # is what every testbed cell in T1-T5 builds on, so the gate is checked
    # against exactly that config -- inertia=0.96 (R1), corner_radius=0.1,
    # NUM_RAYS=8 -- not a config hand-picked to make the policy fail.
    n_seeds = 20
    crashes = sum(_run_episode(seed=s) for s in range(n_seeds))
    crash_rate = crashes / n_seeds
    # Reported to stdout for the record even when the assertion below passes;
    # -s shows it, and it is also written into the report by hand from a
    # one-off run.
    print(f'blind policy crash rate over {n_seeds} seeds: {crash_rate:.2f} '
          f'({crashes}/{n_seeds})')
    assert crash_rate > 0.5, (
        f'blind reference policy only crashed {crashes}/{n_seeds} episodes '
        f'({crash_rate:.2f}) -- the instrument does not manufacture the '
        f'pathology at the pre-registered default config; see spec §5.0. '
        f'This is a pre-registered gate: do not raise inertia further to '
        f'pass it (see docs/specs/2026-09-08-observability-plateau-study-'
        f'design.md §0). Report BLOCKED with this number instead.'
    )
