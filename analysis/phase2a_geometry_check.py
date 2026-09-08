"""
Zero-compute geometry check (study design §5.3).

H_obs predicts the v1 plateau's *value*: episodes should end at the first
corner whose curvature-limited speed falls below the speed the agent was
carrying, because a velocity-blind agent cannot decelerate for it.

This script computes that corner's position from track waypoints and compares
it with the observed ~34-step ceiling. No simulator, no training.

Agreement is prior confirmation at no cost. Disagreement weakens H_obs before
a single PACE hour is spent, which is the point of running it first.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

G = 9.81  # m/s^2

# Observed v1 plateau (README, archived run): progress asymptote and the
# episode length it was pinned at.
V1_PLATEAU_PROGRESS_PCT = 12.7
V1_PLATEAU_STEPS = 34.0

# Middle speed tier from configs/agent_params.json; the v1 agent's action
# distribution is not recoverable, so this is swept rather than assumed.
SPEED_TIERS = (0.5, 0.8, 1.2)

# Tyre-road friction is not measurable from the artifacts; swept, not assumed.
MU_RANGE = (0.6, 0.8, 1.0, 1.2)


def menger_curvature(p0, p1, p2) -> float:
    """Curvature (1/m) of the circle through three points; 0.0 if collinear."""
    (x0, y0), (x1, y1), (x2, y2) = p0, p1, p2
    area2 = abs((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0))
    a = math.dist((x0, y0), (x1, y1))
    b = math.dist((x1, y1), (x2, y2))
    c = math.dist((x2, y2), (x0, y0))
    if a == 0.0 or b == 0.0 or c == 0.0:
        return 0.0
    return 2.0 * area2 / (a * b * c) if area2 > 0.0 else 0.0


def waypoint_curvatures(waypoints) -> np.ndarray:
    """Curvature at each waypoint, wrapping around the closed track."""
    pts = [(float(w['x']), float(w['y'])) for w in waypoints]
    n = len(pts)
    return np.array(
        [menger_curvature(pts[(i - 1) % n], pts[i], pts[(i + 1) % n]) for i in range(n)]
    )


def limit_speeds(waypoints, mu: float) -> np.ndarray:
    """Curvature-limited cornering speed at each waypoint: v = sqrt(mu*g*r)."""
    k = waypoint_curvatures(waypoints)
    with np.errstate(divide='ignore'):
        radius = np.where(k > 0.0, 1.0 / np.maximum(k, 1e-12), np.inf)
    return np.sqrt(mu * G * radius)


def first_limiting_corner(waypoints, cruise_speed: float, mu: float):
    """First waypoint index whose limit speed is below cruise_speed."""
    limits = limit_speeds(waypoints, mu)
    below = np.flatnonzero(limits < cruise_speed)
    return int(below[0]) if below.size else None


def steps_to_waypoint(
    idx: int, n_waypoints: int, progress_pct: float, steps: float
) -> float:
    """Convert a waypoint index into steps, using the observed progress rate."""
    lap_fraction_pct = 100.0 * idx / n_waypoints
    steps_per_pct = steps / progress_pct
    return lap_fraction_pct * steps_per_pct


def tightest_corner(waypoints) -> tuple[int, float, float]:
    """The waypoint of maximum curvature: (idx, curvature, radius) in m / 1/m / m.

    Radius is inf when the maximum curvature is 0.0 (a perfectly straight
    closed loop, not a real track).
    """
    k = waypoint_curvatures(waypoints)
    idx = int(np.argmax(k))
    curvature = float(k[idx])
    radius = 1.0 / curvature if curvature > 0.0 else float('inf')
    return idx, curvature, radius


def main() -> None:
    track_path = (
        Path(__file__).resolve().parents[1]
        / 'deepracer/configs/racing_lines/reInvent2019_wide.json'
    )
    track = json.loads(track_path.read_text())
    wps = track['waypoints']
    n = track['num_waypoints']

    print(f"track: {track['track_name']}  waypoints: {n}")
    print(
        f"observed v1 plateau: {V1_PLATEAU_STEPS:.0f} steps at "
        f"{V1_PLATEAU_PROGRESS_PCT}% progress\n"
    )

    idx_tight, curvature_tight, radius_tight = tightest_corner(wps)
    print(
        f"tightest corner on track: waypoint {idx_tight}  "
        f"curvature {curvature_tight:.4f} 1/m  radius {radius_tight:.4f} m"
    )
    print(f"{'mu':>5} {'limit speed at tightest corner (m/s)':>38}")
    for mu in MU_RANGE:
        v = math.sqrt(mu * G * radius_tight)
        print(f'{mu:>5} {v:>38.3f}')
    print()

    print(f"{'cruise':>7} {'mu':>5} {'corner idx':>11} {'predicted steps':>16}")
    print('-' * 44)
    for cruise in SPEED_TIERS:
        for mu in MU_RANGE:
            idx = first_limiting_corner(wps, cruise_speed=cruise, mu=mu)
            if idx is None:
                print(f'{cruise:>7} {mu:>5} {"none":>11} {"—":>16}')
                continue
            pred = steps_to_waypoint(idx, n, V1_PLATEAU_PROGRESS_PCT, V1_PLATEAU_STEPS)
            print(f'{cruise:>7} {mu:>5} {idx:>11} {pred:>16.1f}')

    print(
        '\nRead this against the observed 34 steps. Agreement for a plausible\n'
        '(cruise, mu) is prior support for H_obs; if no plausible combination\n'
        'lands near 34, that weakens H_obs and belongs in the paper.'
    )


if __name__ == '__main__':
    main()
