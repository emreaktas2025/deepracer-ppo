"""
Per-run configuration for the DeepRacer tier (Revision 8, spec §7).

Everything that distinguishes one confirmation cell from another is chosen
here per process, never by editing a shared file on disk, so concurrent jobs
on one node cannot overwrite each other's reward. Kept free of simulator and
torch imports so it is unit-testable.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

REWARDS: tuple[str, ...] = ('v1', 'v2')


def select_reward(name: str) -> Callable[[dict], float]:
    """The client-side reward (deepracer_gym.py computes reward in the client
    from info['reward_params'], so this fully determines it)."""
    if name == 'v1':
        from configs.reward_function_v1 import reward_function
    elif name == 'v2':
        from configs.reward_function import reward_function
    else:
        raise ValueError(f'reward must be one of {REWARDS}, got {name!r}')
    return reward_function


# Every key that makes one confirmation cell different from another. A
# resumed session must match its checkpoint on all of them, or it would
# silently continue as a different cell.
CELL_CONFIG_KEYS: tuple[str, ...] = (
    'obs_dim', 'total_timesteps', 'seed', 'reward', 'stack_mode',
    'num_frames', 'fix_dones',
)
_MISSING = object()


def done_after_reset(fix_dones: bool) -> float:
    """
    The value of `next_done` for the first observation of a new episode.

    The archived run.py overwrote it with 0.0 after env.reset() (finding I3),
    so GAE bootstrapped the new episode's first value into every terminal
    transition, flipping the sign of the terminal advantage (-6.0 -> +1.47 on
    the I3 fixture). Cells C/A/B/D/E/P keep that behaviour for comparability
    with the archived runs. Cell F (`--fix-dones`) keeps 1.0, the value
    compute_gae's `1 - dones[t+1]` convention requires.
    """
    return 1.0 if fix_dones else 0.0


def session_seed(seed: int, update: int, run_dir_mode: bool) -> int:
    """
    The RNG seed for a session that starts after `update` completed updates.

    Legacy (no --run-dir): seed + update, unchanged. Under --run-dir, seeds
    0-4 are requeued at similar updates, and seed s at update u would share
    seed s+1's stream at update u-1 (finding I4), so the pair is hashed
    through a SeedSequence instead.
    """
    if not run_dir_mode:
        return seed + update
    return int(np.random.SeedSequence([int(seed), int(update)]).generate_state(1)[0])


def check_resume_compat(saved: dict, current: dict) -> None:
    if any(k not in saved for k in CELL_CONFIG_KEYS if k not in ('obs_dim', 'total_timesteps')):
        raise RuntimeError(
            '--resume: checkpoint predates Revision 8 (no reward/stack_mode/'
            'num_frames/fix_dones/seed recorded); refusing to resume it as a '
            'Revision 8 cell.'
        )
    mismatches = [
        f'{k}: checkpoint={saved.get(k, _MISSING)!r} current={current[k]!r}'
        for k in CELL_CONFIG_KEYS if saved.get(k, _MISSING) != current[k]
    ]
    if mismatches:
        raise RuntimeError('--resume would change the cell: ' + '; '.join(mismatches))
