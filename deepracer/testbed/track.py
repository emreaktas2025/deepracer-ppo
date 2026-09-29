"""
Track geometry for the testbed: a 1-D sequence of curvature values.

The first deceleration-requiring corner is placed by parameter, because T4
predicts the plateau's episode length tracks that position (study design §5.1).
Everything before it is straight, so the agent's only reason to fail is that it
arrives too fast.
"""
from __future__ import annotations

import numpy as np

from testbed.dynamics import G, limit_speed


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


def limit_to_curvature(limit_speed: float, mu: float = 1.0) -> float:
    """The curvature whose sustainable speed is `limit_speed` (inverse of limit_speed)."""
    return mu * G / limit_speed ** 2


def make_random_track(
    rng: np.random.Generator,
    length: int,
    mean_spacing: float,
    limit_range: tuple[float, float] = (0.55, 1.15),
    corner_width: int = 3,
    first_severe_corner_at: int | None = None,
    severe_limit: float = 0.6,
    pre_severe_min_limit: float = 0.8,
    mu: float = 1.0,
) -> np.ndarray:
    """
    Revision 8 (spec §4.1): a fresh track per episode, so no timing can be
    memorised and speed knowledge is needed at every corner.

    Straights between corners have length uniform in [0.5, 1.5] x mean_spacing.
    Each corner is `corner_width` cells at a limit speed uniform in
    `limit_range`. With `first_severe_corner_at` (T4), a corner of limit
    `severe_limit` sits there. Corners before it are drawn with limits at
    least `pre_severe_min_limit`, and none come within a minimum gap of it.
    """
    if mean_spacing <= corner_width:
        raise ValueError(f'mean_spacing must exceed corner_width, got {mean_spacing}')
    lo, hi = 0.5 * mean_spacing, 1.5 * mean_spacing
    fs = first_severe_corner_at
    track = np.zeros(length, dtype=np.float64)

    def gap() -> int:
        return int(round(rng.uniform(lo, hi)))

    pos = gap()
    while pos + corner_width <= length:
        if fs is not None and fs - corner_width - lo < pos < fs + corner_width + lo:
            pos = fs + corner_width + gap()       # keep clear of the severe corner
            continue
        floor = pre_severe_min_limit if (fs is not None and pos < fs) else limit_range[0]
        limit = rng.uniform(floor, limit_range[1])
        track[pos:pos + corner_width] = limit_to_curvature(limit, mu)
        pos += corner_width + gap()
    if fs is not None:
        if not 0 < fs <= length - corner_width:
            raise ValueError(f'first_severe_corner_at out of range: {fs}')
        track[fs:fs + corner_width] = limit_to_curvature(severe_limit, mu)
    return track
