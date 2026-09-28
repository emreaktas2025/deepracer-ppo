"""
Per-run configuration for the DeepRacer tier (Revision 8, spec §7).

Everything that distinguishes one confirmation cell from another is chosen
here per process, never by editing a shared file on disk, so concurrent jobs
on one node cannot overwrite each other's reward. Kept free of simulator and
torch imports so it is unit-testable.
"""
from __future__ import annotations

from typing import Callable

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
