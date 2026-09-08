"""
Track geometry for the testbed: a 1-D sequence of curvature values.

The first deceleration-requiring corner is placed by parameter, because T4
predicts the plateau's episode length tracks that position (study design §5.1).
Everything before it is straight, so the agent's only reason to fail is that it
arrives too fast.
"""
from __future__ import annotations

import numpy as np

from testbed.dynamics import limit_speed


def make_track(
    length: int,
    first_corner_at: int,
    corner_radius: float = 0.1,
    corner_width: int = 3,
    seed: int = 0,
) -> np.ndarray:
    """
    Curvature per cell. Straight up to `first_corner_at`, then a corner of
    `corner_width` cells at `1 / corner_radius`, then gentle curvature after.

    The default 0.1 m radius gives a limit speed of sqrt(1.0 * 9.81 * 0.1) =
    0.99 m/s, so the top tier (1.2) crashes there and the two lower tiers do
    not. That asymmetry is the task: carry speed for progress, shed it before
    the corner.
    """
    if not 0 < first_corner_at < length:
        raise ValueError(
            f'first_corner_at must be in (0, {length}), got {first_corner_at}'
        )
    rng = np.random.default_rng(seed)
    track = np.zeros(length, dtype=np.float64)
    end = min(length, first_corner_at + corner_width)
    track[first_corner_at:end] = 1.0 / corner_radius
    # Mild, non-limiting curvature after the corner so the track is not a
    # straight line the agent can memorise as "always safe".
    if end < length:
        track[end:] = rng.uniform(0.0, 0.1, size=length - end)
    return track


def first_limiting_cell(track: np.ndarray, speed: float, mu: float = 1.0):
    """First cell whose curvature cannot sustain `speed`."""
    for i, curvature in enumerate(track):
        if speed > limit_speed(float(curvature), mu=mu):
            return i
    return None
