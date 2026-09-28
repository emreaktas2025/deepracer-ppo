"""
Measured DeepRacer geometry from the ICE probe (Revision 8 spec §6).

Replaces the assumed 0.165 m wheelbase of the superseded §5.3 with measured
values: the steady-state turning radius per steering action, and the distance
covered per step. Plan 4 turns these into the pre-registered plateau
prediction.

Per action it reports:
  radius_m     circle fit (Kasa) to the steady points of each rep; needs
               MIN_POINTS (8) per rep, which the fast tight turns may not reach
               before leaving the track.
  radius_hr_m  heading-rate estimate: the median, over consecutive steady
               on-track pairs, of step distance / |delta heading| (heading
               unwrapped, in radians; pairs below HEADING_EPS_RAD skipped).
               Needs only MIN_POINTS_HR (3) points per rep.
  step_dist_m  median distance covered per step.
  dt_s         DERIVED as step_dist_m / commanded speed. It is not a measured
               timestep: it equals the simulator timestep only if the car
               holds its commanded speed.

WARMUP_STEPS is a fixed 3: DeepRacer's commanded-speed model reaches steady
speed within a step or two, and a 10-step warm-up left fewer than 8 points
for the 1.2 m/s tier, which leaves the track around step 14.

    python analysis/probe_geometry.py <geometry.csv>
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict

import numpy as np

WARMUP_STEPS = 3      # skip acceleration transients (steady speed is reached fast)
MIN_POINTS = 8        # circle fit, per rep
MIN_POINTS_HR = 3     # heading-rate estimate, per rep
HEADING_EPS_RAD = 1e-3


def fit_circle(x, y) -> tuple[float, float, float]:
    """Algebraic (Kasa) least-squares circle fit."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x ** 2 + y ** 2
    (a0, a1, a2), *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = a0 / 2, a1 / 2
    return float(cx), float(cy), float(np.sqrt(a2 + cx ** 2 + cy ** 2))


def heading_rate_radii(t, x, y, heading_deg) -> list[float]:
    """step distance / |delta heading| for each consecutive (t, t+1) pair."""
    t = np.asarray(t, int)
    x, y = np.asarray(x, float), np.asarray(y, float)
    h = np.unwrap(np.radians(np.asarray(heading_deg, float)))
    d, dh = np.hypot(np.diff(x), np.diff(y)), np.abs(np.diff(h))
    keep = (np.diff(t) == 1) & (dh >= HEADING_EPS_RAD)
    return (d[keep] / dh[keep]).tolist()


def _steady(rows):
    """On-track rows past the warm-up, per rep."""
    return [r for r in rows if int(r['t']) >= WARMUP_STEPS and r['is_offtrack'] in ('False', 'false', '0')]


def summarize(csv_path) -> list[dict]:
    by_action: dict[int, list[dict]] = defaultdict(list)
    with open(csv_path, newline='') as f:
        for r in csv.DictReader(f):
            by_action[int(r['action'])].append(r)
    out = []
    for action in sorted(by_action):
        rows = by_action[action]
        speed_cmd, steer_cmd = float(rows[0]['speed_cmd']), float(rows[0]['steer_cmd'])
        radii, hr_radii, dists, n = [], [], [], 0
        reps: dict[str, list[dict]] = defaultdict(list)
        for r in _steady(rows):
            reps[r['rep']].append(r)
        for rep_rows in reps.values():
            rep_rows.sort(key=lambda r: int(r['t']))
            xs = np.array([float(r['x']) for r in rep_rows])
            ys = np.array([float(r['y']) for r in rep_rows])
            n += len(xs)
            if len(xs) >= 2:
                dists.extend(np.hypot(np.diff(xs), np.diff(ys)).tolist())
            if steer_cmd != 0 and len(xs) >= MIN_POINTS:
                radii.append(fit_circle(xs, ys)[2])
            if steer_cmd != 0 and len(xs) >= MIN_POINTS_HR:
                hr_radii.extend(heading_rate_radii(
                    [int(r['t']) for r in rep_rows], xs, ys,
                    [float(r['heading']) for r in rep_rows]))
        step = float(np.median(dists)) if dists else None
        out.append(dict(action=action, speed_cmd=speed_cmd, steer_cmd=steer_cmd,
                        radius_m=float(np.median(radii)) if radii else None,
                        radius_hr_m=float(np.median(hr_radii)) if hr_radii else None,
                        step_dist_m=step,
                        # derived, not measured: step distance / commanded speed
                        dt_s=step / speed_cmd if step is not None else None,
                        n_points=n))
    return out


if __name__ == '__main__':
    for row in summarize(sys.argv[1]):
        print(row)
