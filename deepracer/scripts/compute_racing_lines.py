"""
One-time preprocessing: download centerline waypoints for the three Time-Trial
tracks and classify each waypoint as inside/outside/center for racing-line
reward shaping.

Source: https://github.com/aws-deepracer-community/deepracer-race-data
File schema: (N, 6) float64 array with columns
    [center_x, center_y, inner_x, inner_y, outer_x, outer_y]
First row equals last row (closed loop).

Output:
    configs/racing_lines/<track>.json           — classified waypoints
    configs/racing_lines/raw/<track>.npy        — cached download
    configs/racing_lines/<track>_visualization.png — visual sanity check
"""
from __future__ import annotations

import json
import math
import sys
import urllib.request
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


TRACKS = ['reInvent2019_wide', 'reInvent2019_track', 'Vegas_track']
SOURCE_URL = (
    'https://github.com/aws-deepracer-community/deepracer-race-data/raw/'
    'main/raw_data/tracks/npy/{track}.npy'
)

CORNER_DEG_THRESHOLD = 5.0     # |heading change| over 3-wp window
INSIDE_WINDOW = 5              # waypoints before apex marked target=inside
OUTSIDE_WINDOW = 5             # waypoints after apex marked target=outside


def script_root() -> Path:
    return Path(__file__).resolve().parent.parent


def fetch_track(track: str, raw_dir: Path) -> np.ndarray:
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache = raw_dir / f'{track}.npy'
    if not cache.exists():
        url = SOURCE_URL.format(track=track)
        print(f'  downloading {url}')
        try:
            urllib.request.urlretrieve(url, cache)
        except Exception as exc:
            cache.unlink(missing_ok=True)
            raise RuntimeError(
                f'Failed to fetch waypoints for {track} from {url}: {exc}'
            ) from exc
    arr = np.load(cache)
    if arr.ndim != 2 or arr.shape[1] != 6:
        raise ValueError(
            f'Unexpected shape for {track}: {arr.shape}, expected (N, 6).'
        )
    return arr


def compute_headings(centerline: np.ndarray) -> np.ndarray:
    """Heading at each waypoint = atan2 of vector from prev to next centerline
    point. The track is a closed loop so we wrap with np.roll."""
    prev = np.roll(centerline, 1, axis=0)
    nxt = np.roll(centerline, -1, axis=0)
    delta = nxt - prev
    return np.arctan2(delta[:, 1], delta[:, 0])


def heading_change(headings: np.ndarray) -> np.ndarray:
    """Per-waypoint Δθ over a 3-wp window, wrapped to [-π, π]."""
    nxt = np.roll(headings, -1, axis=0)
    prev = np.roll(headings, 1, axis=0)
    raw = nxt - prev
    return (raw + math.pi) % (2 * math.pi) - math.pi


def inner_is_left(centerline: np.ndarray, inner: np.ndarray,
                  headings: np.ndarray) -> np.ndarray:
    """For each waypoint, return True if the inner-edge point is to the left
    of the centerline heading (using 2D cross product sign)."""
    forward = np.stack([np.cos(headings), np.sin(headings)], axis=1)
    to_inner = inner - centerline
    cross = forward[:, 0] * to_inner[:, 1] - forward[:, 1] * to_inner[:, 0]
    return cross > 0


def find_corner_segments(is_corner: np.ndarray) -> list[tuple[int, int]]:
    """Group consecutive corner waypoints into [start, end] index segments,
    with circular wrap so a corner crossing the loop boundary stays one
    segment."""
    n = len(is_corner)
    if not is_corner.any():
        return []

    # Find start of a "run" by looking for transitions False -> True.
    # Then walk forward until the run ends. Handle wrap.
    visited = np.zeros(n, dtype=bool)
    segments = []
    for i in range(n):
        if visited[i] or not is_corner[i]:
            continue
        # walk back to find true start (in case i is mid-segment because of wrap)
        start = i
        while is_corner[(start - 1) % n] and (start - 1) % n != i:
            start = (start - 1) % n
        # walk forward to find end
        end = start
        while is_corner[(end + 1) % n] and (end + 1) % n != start:
            end = (end + 1) % n
        # mark all in segment visited
        idx = start
        while True:
            visited[idx] = True
            if idx == end:
                break
            idx = (idx + 1) % n
        segments.append((start, end))
    return segments


def classify_waypoints(centerline: np.ndarray, inner: np.ndarray) -> dict:
    """Compute per-waypoint target_lane and is_corner labels.

    Sides are encoded as:
        target_lane ∈ {center, inside_left, inside_right, outside_left, outside_right}
    where the agent should drive on the named side relative to the centerline.
    """
    n = len(centerline)
    headings = compute_headings(centerline)
    dtheta = heading_change(headings)
    abs_dtheta_deg = np.degrees(np.abs(dtheta))

    is_corner = abs_dtheta_deg > CORNER_DEG_THRESHOLD

    inner_left_mask = inner_is_left(centerline, inner, headings)

    target_lane = ['center'] * n
    apex_indices: list[int] = []

    segments = find_corner_segments(is_corner)
    for start, end in segments:
        # walk the segment and find apex (max |Δθ|)
        idxs = []
        idx = start
        while True:
            idxs.append(idx)
            if idx == end:
                break
            idx = (idx + 1) % n
        apex_local = max(idxs, key=lambda j: abs_dtheta_deg[j])
        apex_indices.append(apex_local)

        # inside/outside side determined by the apex orientation
        inner_is_left_at_apex = bool(inner_left_mask[apex_local])
        inside_side = 'left' if inner_is_left_at_apex else 'right'
        outside_side = 'right' if inner_is_left_at_apex else 'left'

        # mark INSIDE_WINDOW waypoints before apex
        for k in range(1, INSIDE_WINDOW + 1):
            target_lane[(apex_local - k) % n] = f'inside_{inside_side}'
        # apex itself: inside
        target_lane[apex_local] = f'inside_{inside_side}'
        # mark OUTSIDE_WINDOW waypoints after apex
        for k in range(1, OUTSIDE_WINDOW + 1):
            target_lane[(apex_local + k) % n] = f'outside_{outside_side}'

    return {
        'target_lane': target_lane,
        'is_corner': is_corner.tolist(),
        'headings': headings.tolist(),
        'abs_dtheta_deg': abs_dtheta_deg.tolist(),
        'apex_indices': apex_indices,
    }


def write_json(track: str, centerline: np.ndarray, inner: np.ndarray,
               outer: np.ndarray, classified: dict, out_path: Path) -> None:
    n = len(centerline)
    half_widths = np.linalg.norm(centerline - inner, axis=1)
    track_width_estimate = float(2 * half_widths.mean())

    waypoints = []
    for i in range(n):
        waypoints.append({
            'idx': i,
            'x': float(centerline[i, 0]),
            'y': float(centerline[i, 1]),
            'heading': float(classified['headings'][i]),
            'target_lane': classified['target_lane'][i],
            'is_corner': bool(classified['is_corner'][i]),
        })

    payload = {
        'track_name': track,
        'num_waypoints': n,
        'track_width_estimate': track_width_estimate,
        'corner_apex_indices': classified['apex_indices'],
        'waypoints': waypoints,
    }
    out_path.write_text(json.dumps(payload, indent=2))


def make_visualization(track: str, centerline: np.ndarray, inner: np.ndarray,
                       outer: np.ndarray, classified: dict,
                       out_path: Path) -> None:
    n = len(centerline)
    target_lane = classified['target_lane']
    apex_indices = classified['apex_indices']

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.plot(inner[:, 0], inner[:, 1], color='lightgray', linewidth=0.8,
            label='inner edge')
    ax.plot(outer[:, 0], outer[:, 1], color='lightgray', linewidth=0.8,
            label='outer edge')
    ax.plot(centerline[:, 0], centerline[:, 1], color='gray', linewidth=1.2,
            linestyle='--', label='centerline')

    color_for = {
        'center':         (0.6, 0.6, 0.6),
        'inside_left':    (0.85, 0.10, 0.10),
        'inside_right':   (0.85, 0.10, 0.10),
        'outside_left':   (0.10, 0.30, 0.85),
        'outside_right':  (0.10, 0.30, 0.85),
    }
    for tag in ['inside_left', 'inside_right', 'outside_left', 'outside_right',
                'center']:
        xs = [centerline[i, 0] for i in range(n) if target_lane[i] == tag]
        ys = [centerline[i, 1] for i in range(n) if target_lane[i] == tag]
        if not xs:
            continue
        ax.scatter(xs, ys, color=color_for[tag], s=18,
                   label=tag, zorder=3)

    if apex_indices:
        ax.scatter(centerline[apex_indices, 0], centerline[apex_indices, 1],
                   facecolors='none', edgecolors='black', s=120, linewidths=1.5,
                   label=f'apex ({len(apex_indices)})', zorder=4)

    ax.set_aspect('equal')
    ax.set_title(f'{track} — racing line classification')
    ax.legend(loc='best', fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def process_track(track: str, raw_dir: Path, out_dir: Path) -> dict:
    print(f'\n=== {track} ===')
    arr = fetch_track(track, raw_dir)
    centerline = arr[:, 0:2]
    inner = arr[:, 2:4]
    outer = arr[:, 4:6]

    # Trim trailing duplicate row if first==last (closed loop conventionally
    # repeats the first point).
    if np.allclose(centerline[0], centerline[-1]):
        centerline = centerline[:-1]
        inner = inner[:-1]
        outer = outer[:-1]

    classified = classify_waypoints(centerline, inner)

    json_path = out_dir / f'{track}.json'
    write_json(track, centerline, inner, outer, classified, json_path)
    viz_path = out_dir / f'{track}_visualization.png'
    make_visualization(track, centerline, inner, outer, classified, viz_path)

    n = len(centerline)
    n_corner = sum(classified['is_corner'])
    n_inside = sum(1 for t in classified['target_lane'] if t.startswith('inside_'))
    n_outside = sum(1 for t in classified['target_lane'] if t.startswith('outside_'))
    n_center = sum(1 for t in classified['target_lane'] if t == 'center')
    max_dtheta = max(classified['abs_dtheta_deg'])
    print(f'  waypoints:           {n}')
    print(f'  corner waypoints:    {n_corner}')
    print(f'  apexes (segments):   {len(classified["apex_indices"])}')
    print(f'  target_lane=inside:  {n_inside}')
    print(f'  target_lane=outside: {n_outside}')
    print(f'  target_lane=center:  {n_center}')
    print(f'  max |Δθ| (deg):      {max_dtheta:.2f}')
    print(f'  json → {json_path}')
    print(f'  viz  → {viz_path}')
    return {
        'track': track, 'num_waypoints': n, 'apexes': len(classified['apex_indices']),
    }


def main() -> int:
    root = script_root()
    out_dir = root / 'configs' / 'racing_lines'
    raw_dir = out_dir / 'raw'
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for track in TRACKS:
        try:
            summaries.append(process_track(track, raw_dir, out_dir))
        except Exception as exc:
            print(f'\nFAILED on {track}: {exc}', file=sys.stderr)
            return 1

    print('\n=== summary ===')
    for s in summaries:
        print(f'  {s["track"]:24s} N={s["num_waypoints"]:3d}  apexes={s["apexes"]}')
    print(f'\nVisualizations under {out_dir}/. Open the *_visualization.png files '
          f'and confirm the racing line looks correct before approving.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
