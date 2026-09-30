"""
The registered DeepRacer plateau prediction (Revision 8 spec §0.6, §6),
frozen at prereg-v8 as a PROCEDURE. Its inputs (the minimum turning radius
and step distance of the top speed tier) come from the ICE geometry probe,
measured, not assumed.

Training starts from random positions in alternating directions
(environment_params: CHANGE_START_POSITION, ALTERNATE_DRIVING_DIRECTION),
so the predicted plateau is the mean over every start waypoint and both
directions of the steps a top-tier car needs to reach the first waypoint
whose radius is below that minimum turning radius. It passes if cell C's
IQM endpoint lies within +-20% of it.

    python -m analysis.geometry_prediction <geometry.csv>
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from analysis.phase2a_geometry_check import waypoint_curvatures

REPO = Path(__file__).resolve().parents[1]
DEDUPE_EPS_M = 1e-9
GEOMETRY_TOLERANCE = 0.20   # passes(): cell C's IQM endpoint must be within this fraction of the prediction


def _steps_to_first_limit(radius: np.ndarray, seg: np.ndarray, start: int, direction: int,
                          min_radius: float, step_dist: float) -> float:
    n = radius.size
    dist, i = 0.0, start
    for _ in range(n):
        if radius[i] < min_radius:
            return dist / step_dist
        nxt = (i + direction) % n
        dist += seg[i] if direction == 1 else seg[nxt]
        i = nxt
    return math.inf


def mean_steps_to_limit(radius: np.ndarray, seg: np.ndarray, min_radius: float, step_dist: float) -> float:
    """Mean over every start index and both directions; seg[i] is the distance i -> i+1 (closed loop)."""
    if not np.any(radius < min_radius):
        return math.inf
    steps = [_steps_to_first_limit(radius, seg, s, d, min_radius, step_dist)
             for s in range(radius.size) for d in (1, -1)]
    return float(np.mean(steps))


def _xy(p) -> tuple[float, float]:
    """A waypoint as (x, y): a {'x', 'y', ...} dict (the real track loader) or a plain (x, y) pair."""
    if isinstance(p, dict):
        return float(p['x']), float(p['y'])
    return float(p[0]), float(p[1])


def _dedupe_consecutive(pts: list[tuple[float, float]], eps: float = DEDUPE_EPS_M) -> list[tuple[float, float]]:
    """
    Drop consecutive duplicate waypoints, and a duplicate closing point equal to
    the first (some track/probe exports repeat a waypoint, or close the loop by
    repeating its start). A repeated point makes one side of the Menger-curvature
    triangle zero length, which zeros the reported curvature at that vertex --
    exactly where a real corner may be.
    """
    out: list[tuple[float, float]] = []
    for p in pts:
        if not out or math.dist(out[-1], p) > eps:
            out.append(p)
    if len(out) > 1 and math.dist(out[0], out[-1]) <= eps:
        out.pop()
    return out


def predicted_plateau_steps(waypoints, min_radius_m: float, step_dist_m: float) -> float:
    pts = _dedupe_consecutive([_xy(p) for p in waypoints])
    # waypoint_curvatures (phase2a_geometry_check) expects {'x', 'y'} dicts; rebuild them
    # here so this also accepts the plain (x, y) pairs the tests use.
    curv = waypoint_curvatures([dict(x=x, y=y) for x, y in pts])
    radius = np.where(curv > 0, 1.0 / np.maximum(curv, 1e-12), np.inf)
    pts_arr = np.array(pts, float)
    seg = np.linalg.norm(np.roll(pts_arr, -1, axis=0) - pts_arr, axis=1)     # seg[i]: i -> i+1
    return mean_steps_to_limit(radius, seg, min_radius_m, step_dist_m)


def passes(predicted: float, observed_c_iqm: float, tol: float = GEOMETRY_TOLERANCE) -> bool:
    return math.isfinite(predicted) and abs(observed_c_iqm - predicted) <= tol * predicted


def main(argv) -> None:
    from analysis.probe_geometry import summarize

    summary = summarize(argv[1])           # the probe writes no JSON; summarize its raw geometry.csv
    # reInvent2019_wide.json: {'track_name', 'num_waypoints', 'track_width_estimate',
    # 'corner_apex_indices', 'waypoints': [{'idx', 'x', 'y', 'heading', ...}, ...]} --
    # adapted from the brief's 'center_line' guess to this track file's real structure.
    wp = json.loads((REPO / 'deepracer' / 'configs' / 'racing_lines' / 'reInvent2019_wide.json').read_text())
    waypoints = wp['waypoints']

    top = max(r['speed_cmd'] for r in summary)
    top_tier = [r for r in summary if r['speed_cmd'] == top]
    # The minimum turning radius of the top speed tier is set by its sharpest turn,
    # not averaged/min'd loosely over every top-tier action.
    action = max(top_tier, key=lambda r: abs(r['steer_cmd']))
    radii = [x for x in (action.get('radius_m'), action.get('radius_hr_m')) if x is not None]
    if not radii:
        raise SystemExit(
            f"no measured turning radius (radius_m/radius_hr_m) for action {action['action']} "
            f"(speed_cmd={action['speed_cmd']}, steer_cmd={action['steer_cmd']}), "
            'the top-tier action with the largest |steer_cmd|')
    min_radius = min(radii)
    step = [r['step_dist_m'] for r in top_tier if r['step_dist_m']]
    step_dist = float(np.median(step)) if step else float(action['step_dist_m'])

    out = dict(min_radius_m=min_radius, radius_action=action['action'], step_dist_m=step_dist,
               predicted_steps=predicted_plateau_steps(waypoints, min_radius, step_dist),
               tolerance=GEOMETRY_TOLERANCE)
    (REPO / 'results').mkdir(exist_ok=True)
    (REPO / 'results' / 'geometry_prediction.json').write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == '__main__':
    main(sys.argv)
