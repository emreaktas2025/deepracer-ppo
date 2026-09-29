"""
Observation for the testbed.

Mirrors the DeepRacer sensor situation: cameras and LIDAR report where the car
is, never how fast it is going. The rays read upcoming track curvature, a pure
function of position. Revision 8 adds an optional road-texture phase,
sin/cos(2*pi*x/P) at the continuous position, so that consecutive frames
differ everywhere, as camera frames do. With it, two ordered frames give the
displacement (= speed) and one frame gives nothing. The velocity switch serves
the arms where speed IS observable.

Layout: [rays | texture sin, cos | speed]. Speed stays last and the rays
first, so Revision 1-7 code that slices obs[:NUM_RAYS] or obs[-1] keeps
working.
"""
from __future__ import annotations

import math

import numpy as np

NUM_RAYS: int = 8


def observation_dim(include_velocity: bool, num_rays: int = NUM_RAYS, texture: bool = False) -> int:
    return num_rays + (2 if texture else 0) + (1 if include_velocity else 0)


def observe(
    track: np.ndarray,
    position: int,
    speed: float,
    include_velocity: bool,
    num_rays: int = NUM_RAYS,
    ray_scale: float = 1.0,
    texture_period: float | None = None,
    position_f: float | None = None,
) -> np.ndarray:
    """
    Curvature of the next `num_rays` cells ahead (times `ray_scale`),
    optionally the texture phase, optionally the speed.

    Reads past the end of the track as zero curvature (open road), so the
    observation is defined everywhere without wrapping.
    """
    ahead = np.zeros(num_rays, dtype=np.float64)
    for i in range(num_rays):
        cell = position + 1 + i
        if 0 <= cell < track.shape[0]:
            ahead[i] = track[cell]
    parts = [ahead * ray_scale if ray_scale != 1.0 else ahead]
    if texture_period is not None:
        x = float(position if position_f is None else position_f)
        angle = 2.0 * math.pi * x / texture_period
        parts.append(np.array([math.sin(angle), math.cos(angle)]))
    if include_velocity:
        parts.append(np.array([float(speed)]))
    return np.concatenate(parts).astype(np.float32)
