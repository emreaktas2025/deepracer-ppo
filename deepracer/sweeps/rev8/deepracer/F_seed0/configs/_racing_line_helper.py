"""
Shared racing-line lookup helper for v2 reward functions.

Used by:
  - configs/reward_function.py     (Part 1 — Time-Trial)
  - configs/reward_function_oa.py  (Part 2 — Object-Avoidance)
  - configs/reward_function_h2b.py (Part 2 — Head-to-Bot)

Public API:
    racing_line_match(params, center_r) -> float in [0.1, 1.0]

Returns 0.5 (neutral) when:
  - WORLD_NAME env var is not set
  - The racing-line JSON for the current track is missing
  - params['x'] or params['y'] is missing

Otherwise returns:
  - 1.0 if agent is on the correct side for the upcoming corner
  - 0.1 if on the wrong side
  - 0.4 if on the centerline (top band, ambiguous)
  - 0.5 if no corner is upcoming within LOOKAHEAD waypoints
"""
import json
import os
from pathlib import Path

import numpy as np


# Process-level cache of loaded racing-line JSONs, keyed by track name.
_RACING_LINES: dict = {}
_NO_RACING_LINE = object()
_RACING_LINES_DIR = Path(__file__).resolve().parent / 'racing_lines'

LOOKAHEAD = 3


def _load_racing_line(track_name: str):
    """Lazy-load + cache the per-track waypoints. Returns None on miss."""
    if track_name in _RACING_LINES:
        cached = _RACING_LINES[track_name]
        return None if cached is _NO_RACING_LINE else cached

    json_path = _RACING_LINES_DIR / f'{track_name}.json'
    if not json_path.exists():
        _RACING_LINES[track_name] = _NO_RACING_LINE
        return None

    payload = json.loads(json_path.read_text())
    waypoints = payload['waypoints']
    n = len(waypoints)
    xy = np.empty((n, 2), dtype=np.float64)
    target_lane = []
    is_corner = []
    for w in waypoints:
        xy[w['idx']] = (w['x'], w['y'])
        target_lane.append(w['target_lane'])
        is_corner.append(w['is_corner'])

    cache = {'xy': xy, 'target_lane': target_lane, 'is_corner': is_corner}
    _RACING_LINES[track_name] = cache
    return cache


def racing_line_match(params: dict, center_r: float) -> float:
    """
    Score how well the agent's side matches the target lane for the upcoming
    corner. Falls back to `center_r` when racing-line data is unavailable.

    Args:
        params: the simulator's reward params dict (must have 'x', 'y',
            'is_left_of_center')
        center_r: the agent's current centerline-band score (used to detect
            "agent is on centerline" for the ambiguous-credit case)

    Returns:
        float in [0.1, 1.0] — to be used as a reward term coefficient.
    """
    track_name = os.environ.get('WORLD_NAME', '')
    if not track_name:
        return center_r

    racing_line = _load_racing_line(track_name)
    if racing_line is None:
        return center_r

    px = params.get('x')
    py = params.get('y')
    if px is None or py is None:
        return 0.5

    xy = racing_line['xy']
    target_lane = racing_line['target_lane']
    n = len(xy)

    # Nearest-waypoint scan; ~O(N) per call, N≤300, ~1µs in numpy.
    diffs = xy - np.array((px, py))
    dist2 = np.einsum('ij,ij->i', diffs, diffs)
    idx = int(np.argmin(dist2))

    # Look ahead for an upcoming corner.
    target = 'center'
    for k in range(1, LOOKAHEAD + 1):
        tag = target_lane[(idx + k) % n]
        if tag != 'center':
            target = tag
            break

    if target == 'center':
        return 0.5

    # target is one of inside_left, inside_right, outside_left, outside_right
    target_is_left = target.endswith('_left')
    agent_is_left = bool(params.get('is_left_of_center', False))

    # On centerline (top band) is ambiguous → partial credit.
    if center_r >= 1.0:
        return 0.4

    return 1.0 if (target_is_left == agent_is_left) else 0.1
