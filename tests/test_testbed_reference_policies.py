"""
The instrument-validity gate (study design §5.0, Revision 3).

No testbed cell may be interpreted as evidence about H_obs unless this passes:
a velocity-blind, single-frame, memoryless policy must be unable to survive
the configured default environment -- it must crash on a majority of
episodes AND have a near-zero finish rate. Its survival in Revision 1 (crash
rate 0/3 configs) and again in Revision 2 (0/20 seeds, because the corner sat
closer than the distance needed to reach cruising speed) is exactly what made
those instruments unable to register the observability effect -- see
docs/findings/2026-09-08-testbed-validity.md C1 and the Revision 3 spec §0.
"""
from __future__ import annotations

from testbed.env import RacingTestbedEnv, TestbedConfig
from testbed.reference_policies import BlindReferencePolicy


def _run_episode(seed: int) -> tuple[bool, bool]:
    """Returns (crashed, finished) for one episode of the blind policy."""
    # A fresh TestbedConfig per seed, not one shared config reset with
    # different seeds: the track itself is built from cfg.seed (env.py's
    # __init__), so varying only env.reset(seed=...) on a shared config would
    # silently reuse the same track every time.
    cfg = TestbedConfig(seed=seed, include_velocity=False, num_frames=1)
    env = RacingTestbedEnv(cfg)
    policy = BlindReferencePolicy(mu=cfg.mu)
    obs, _ = env.reset(seed=seed)
    terminated = truncated = False
    info: dict = {}
    while not (terminated or truncated):
        action = policy.act(obs)
        obs, _, terminated, truncated, info = env.step(action)
    return terminated, bool(info['episode']['finished'])


def test_blind_policy_crashes_on_a_majority_of_episodes_at_the_default_config():
    # The configured default environment (TestbedConfig() with no overrides)
    # is what every testbed cell in T1-T5 builds on, so the gate is checked
    # against exactly that config -- inertia=0.96 (R1), first_corner_at=100
    # (Revision 3, chosen so the car is up to cruising speed before it
    # arrives), corner_radius=0.1, NUM_RAYS=8 -- not a config hand-picked to
    # make the policy fail.
    n_seeds = 20
    results = [_run_episode(seed=s) for s in range(n_seeds)]
    crashes = sum(1 for terminated, _ in results if terminated)
    finishes = sum(1 for _, finished in results if finished)
    crash_rate = crashes / n_seeds
    finish_rate = finishes / n_seeds
    # Reported to stdout for the record even when the assertions below pass;
    # -s shows it, and it is also written into the report by hand from a
    # one-off run.
    print(f'blind policy crash rate over {n_seeds} seeds: {crash_rate:.2f} '
          f'({crashes}/{n_seeds}); finish rate: {finish_rate:.2f} '
          f'({finishes}/{n_seeds})')
    assert crash_rate > 0.5, (
        f'blind reference policy only crashed {crashes}/{n_seeds} episodes '
        f'({crash_rate:.2f}) -- the instrument does not manufacture the '
        f'pathology at the pre-registered default config; see spec §5.0. '
        f'This is a pre-registered gate: do not raise inertia, move the '
        f'corner further, or shrink NUM_RAYS to pass it (see '
        f'docs/specs/2026-09-08-observability-plateau-study-design.md §0). '
        f'Report BLOCKED with this number instead.'
    )
    assert finish_rate < 0.1, (
        f'blind reference policy finished {finishes}/{n_seeds} episodes '
        f'({finish_rate:.2f}) -- Revision 3 requires a near-zero finish '
        f'rate for the blind policy at the default config (spec §5.0); '
        f'report BLOCKED with this number instead of adjusting the '
        f'environment.'
    )
