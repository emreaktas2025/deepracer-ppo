"""
Observation for the testbed.

Mirrors the DeepRacer sensor situation: cameras and LIDAR report where the car
is, never how fast it is going. Here that is literal — the rays read upcoming
track curvature, a pure function of position. The velocity switch exists so the
same environment can serve the T1/T3 conditions where speed IS observable.
"""
from __future__ import annotations

import numpy as np

NUM_RAYS: int = 8


def observation_dim(include_velocity: bool) -> int:
    return NUM_RAYS + (1 if include_velocity else 0)


def observe(
    track: np.ndarray,
    position: int,
    speed: float,
    include_velocity: bool,
) -> np.ndarray:
    """
    Curvature of the next NUM_RAYS cells ahead, optionally with speed appended.

    Reads past the end of the track as zero curvature (open road), so the
    observation is defined everywhere without wrapping.
    """
    ahead = np.zeros(NUM_RAYS, dtype=np.float64)
    for i in range(NUM_RAYS):
        cell = position + 1 + i
        if 0 <= cell < track.shape[0]:
            ahead[i] = track[cell]
    if include_velocity:
        ahead = np.concatenate([ahead, [float(speed)]])
    return ahead.astype(np.float32)
