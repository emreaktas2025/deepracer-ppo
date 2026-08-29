"""
Sanity-check the racing-line JSONs produced by compute_racing_lines.py.

Per-track checks:
  (a) closed loop: dist(first, last) < 1.0m
  (b) apex count matches the count derived from corner-segment grouping in the
      JSON's `is_corner` flags (manual recount from raw is_corner array)
  (c) target_lane is single-valued per waypoint (mutual exclusion is structural,
      so we additionally check it's one of the allowed tags)

Exit 0 on all-pass, 1 otherwise.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path


TRACKS = ['reInvent2019_wide', 'reInvent2019_track', 'Vegas_track']
ALLOWED_TAGS = {
    'center',
    'inside_left', 'inside_right',
    'outside_left', 'outside_right',
}


def script_root() -> Path:
    return Path(__file__).resolve().parent.parent


def recount_corner_segments(is_corner: list[bool]) -> int:
    """Group consecutive True runs in a circular array into segments and
    count them. Mirrors find_corner_segments() in compute_racing_lines.py
    but is implemented independently to serve as a cross-check."""
    n = len(is_corner)
    if not any(is_corner):
        return 0
    if all(is_corner):
        return 1
    # walk once, count False -> True transitions, then handle wrap
    transitions = 0
    for i in range(n):
        prev_idx = (i - 1) % n
        if is_corner[i] and not is_corner[prev_idx]:
            transitions += 1
    return transitions


def check_track(json_path: Path) -> tuple[bool, list[str]]:
    payload = json.loads(json_path.read_text())
    waypoints = payload['waypoints']
    apex_idx = payload.get('corner_apex_indices', [])
    n = len(waypoints)
    msgs: list[str] = []
    ok = True

    # (a) closed loop
    first = waypoints[0]
    last = waypoints[-1]
    closure_dist = math.hypot(first['x'] - last['x'], first['y'] - last['y'])
    # Account for circumference scale: ~0.15m per waypoint, so the natural gap
    # between first and last (which are adjacent in the loop, since we trimmed
    # the duplicate) is ~0.15m. A 1.0m threshold is generous.
    if closure_dist >= 1.0:
        ok = False
        msgs.append(f'(a) closure distance {closure_dist:.3f}m exceeds 1.0m')
    else:
        msgs.append(f'(a) closure distance {closure_dist:.3f}m  OK')

    # (b) apex count vs. recount
    is_corner = [w['is_corner'] for w in waypoints]
    recount = recount_corner_segments(is_corner)
    if recount != len(apex_idx):
        ok = False
        msgs.append(
            f'(b) apex count mismatch: JSON declares {len(apex_idx)} apexes, '
            f'recount of is_corner runs gives {recount}'
        )
    else:
        msgs.append(f'(b) apex count {len(apex_idx)} matches recount  OK')

    # (c) target_lane is single-valued and in the allowed set (mutual exclusion
    # of inside_left vs. outside_right etc. follows from being a single string)
    bad = []
    for w in waypoints:
        tag = w['target_lane']
        if not isinstance(tag, str) or tag not in ALLOWED_TAGS:
            bad.append((w['idx'], tag))
    if bad:
        ok = False
        msgs.append(
            f'(c) {len(bad)} waypoints have invalid target_lane '
            f'(first: idx={bad[0][0]} tag={bad[0][1]!r})'
        )
    else:
        msgs.append(f'(c) all {n} target_lane tags valid and single-valued  OK')

    return ok, msgs


def main() -> int:
    root = script_root()
    racing_dir = root / 'configs' / 'racing_lines'
    all_ok = True
    for track in TRACKS:
        json_path = racing_dir / f'{track}.json'
        print(f'\n=== {track} ===')
        if not json_path.exists():
            print(f'  FAIL: missing {json_path}')
            all_ok = False
            continue
        ok, msgs = check_track(json_path)
        for m in msgs:
            print(f'  {m}')
        verdict = 'PASS' if ok else 'FAIL'
        print(f'  -> {verdict}')
        all_ok = all_ok and ok

    print('\n=== overall ===')
    print('PASS' if all_ok else 'FAIL')
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
