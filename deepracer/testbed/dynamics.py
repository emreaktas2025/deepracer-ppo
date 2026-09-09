"""
Longitudinal dynamics for the testbed.

Inertia is the load-bearing design choice (study design §4). With inertia the
car's speed is a function of its own history, so an observation that reports
only position leaves velocity as genuinely hidden state. With inertia = 0 the
commanded tier IS the speed, velocity stops being hidden, and the observability
effect must vanish — which is the T5 falsification condition.
"""
from __future__ import annotations

import math

G: float = 9.81

# Mirrors the three speed tiers of the DeepRacer 15-action space.
SPEED_TIERS: tuple[float, ...] = (0.5, 0.8, 1.2)


def step_speed(
    speed: float, target_speed: float, inertia: float, dt: float = 1.0
) -> float:
    """
    Advance longitudinal speed one step toward the commanded tier.

    inertia = 0.0  -> speed becomes target_speed immediately (no hidden state)
    inertia -> 1.0 -> speed responds ever more slowly
    """
    if not 0.0 <= inertia < 1.0:
        raise ValueError(f'inertia must be in [0, 1), got {inertia}')
    target = max(0.0, float(target_speed))
    alpha = (1.0 - inertia) * dt
    return max(0.0, speed + alpha * (target - speed))


def limit_speed(curvature: float, mu: float = 1.0, g: float = G) -> float:
    """Maximum speed sustainable at this curvature: v = sqrt(mu * g * r)."""
    if curvature <= 0.0:
        return math.inf
    return math.sqrt(mu * g / curvature)


def is_crash(speed: float, curvature: float, mu: float = 1.0, g: float = G) -> bool:
    """True when speed exceeds what the local curvature can sustain."""
    return speed > limit_speed(curvature, mu=mu, g=g)
