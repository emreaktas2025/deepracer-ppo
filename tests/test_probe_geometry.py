import csv

import numpy as np
import pytest

from analysis.probe_geometry import fit_circle, heading_rate_radii, summarize

COLS = ['action', 'speed_cmd', 'steer_cmd', 'rep', 't', 'x', 'y', 'heading',
        'speed', 'steps', 'progress', 'is_offtrack']


def test_fit_circle_recovers_radius_from_a_noisy_quarter_arc():
    rng = np.random.default_rng(0)
    th = np.linspace(0, np.pi / 2, 20)
    x = 2.0 + 0.936 * np.cos(th) + rng.normal(0, 0.002, 20)
    y = -1.0 + 0.936 * np.sin(th) + rng.normal(0, 0.002, 20)
    cx, cy, r = fit_circle(x, y)
    assert r == pytest.approx(0.936, rel=0.01)
    assert (cx, cy) == pytest.approx((2.0, -1.0), abs=0.01)


def _write_probe(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(rows)


def test_summarize_gives_radius_step_distance_and_dt(tmp_path):
    rows, r, v, dt = [], 0.5, 1.2, 1 / 15
    for rep in range(2):
        for t in range(40):                        # 3 warm-up steps are skipped
            ang = v * dt * t / r
            rows.append(dict(action=10, speed_cmd=v, steer_cmd=10, rep=rep, t=t,
                             x=r * np.cos(ang), y=r * np.sin(ang), heading=0, speed=v,
                             steps=t + 1, progress=0, is_offtrack=False))
    p = tmp_path / 'geometry.csv'; _write_probe(p, rows)
    (out,) = summarize(p)
    assert out['radius_m'] == pytest.approx(r, rel=0.01)
    assert out['step_dist_m'] == pytest.approx(v * dt, rel=0.01)
    assert out['dt_s'] == pytest.approx(dt, rel=0.01)


def test_summarize_reports_straight_actions_with_no_radius(tmp_path):
    rows = [dict(action=12, speed_cmd=1.2, steer_cmd=0, rep=0, t=t, x=0.08 * t, y=0.0,
                 heading=0, speed=1.2, steps=t + 1, progress=0, is_offtrack=False)
            for t in range(30)]
    p = tmp_path / 'geometry.csv'; _write_probe(p, rows)
    (out,) = summarize(p)
    assert out['radius_m'] is None and out['step_dist_m'] == pytest.approx(0.08, rel=0.01)
    assert out['radius_hr_m'] is None


def test_too_few_steady_points_is_reported_not_fitted(tmp_path):
    # off track at t=9: 6 steady points after the 3-step warm-up, fewer than 8
    rows = [dict(action=0, speed_cmd=0.5, steer_cmd=30, rep=0, t=t, x=float(t), y=0.0,
                 heading=0, speed=0.5, steps=t + 1, progress=0, is_offtrack=t == 9)
            for t in range(10)]
    p = tmp_path / 'geometry.csv'; _write_probe(p, rows)
    (out,) = summarize(p)
    assert out['radius_m'] is None and out['n_points'] < 8


def test_heading_rate_radius_from_only_five_steady_points(tmp_path):
    # I6: at 1.2 m/s and 10 deg the car leaves the track around step 14, too
    # few points for the circle fit; the heading-rate estimate still works.
    # Counter-clockwise arc; heading is the tangent, wrapped to (-180, 180]
    # and crossing +/-180 mid-arc to exercise the unwrap.
    from analysis.probe_geometry import WARMUP_STEPS
    r, step = 0.5, 0.08
    rows = []
    for t in range(WARMUP_STEPS + 5):
        ang = np.radians(55) + step * t / r      # heading 172.5 deg at t=3, wraps at t=4
        heading = (np.degrees(ang + np.pi / 2) + 180) % 360 - 180
        rows.append(dict(action=10, speed_cmd=1.2, steer_cmd=10, rep=0, t=t,
                         x=r * np.cos(ang), y=r * np.sin(ang), heading=heading, speed=1.2,
                         steps=t + 1, progress=0, is_offtrack=t == WARMUP_STEPS + 5))
    p = tmp_path / 'geometry.csv'; _write_probe(p, rows)
    (out,) = summarize(p)
    assert out['n_points'] == 5
    assert out['radius_m'] is None                   # the circle fit needs 8
    assert out['radius_hr_m'] == pytest.approx(r, rel=0.01)
    # every pair, including the one across the +/-180 wrap, gives r
    steady = rows[WARMUP_STEPS:]
    pairs = heading_rate_radii(*([row[k] for row in steady] for k in ('t', 'x', 'y', 'heading')))
    assert len(pairs) == 4 and pairs == pytest.approx([r] * 4, rel=0.01)


def test_heading_rate_radius_needs_three_points(tmp_path):
    rows = [dict(action=10, speed_cmd=1.2, steer_cmd=10, rep=0, t=t, x=0.08 * t, y=0.0,
                 heading=10.0 * t, speed=1.2, steps=t + 1, progress=0, is_offtrack=False)
            for t in range(5)]                        # t=3,4: two steady points
    p = tmp_path / 'geometry.csv'; _write_probe(p, rows)
    (out,) = summarize(p)
    assert out['radius_hr_m'] is None
