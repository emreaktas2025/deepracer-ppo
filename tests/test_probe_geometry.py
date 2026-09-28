import csv

import numpy as np
import pytest

from analysis.probe_geometry import fit_circle, summarize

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
        for t in range(40):                        # 10 warm-up steps are skipped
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


def test_too_few_steady_points_is_reported_not_fitted(tmp_path):
    rows = [dict(action=0, speed_cmd=0.5, steer_cmd=30, rep=0, t=t, x=float(t), y=0.0,
                 heading=0, speed=0.5, steps=t + 1, progress=0, is_offtrack=t == 12)
            for t in range(13)]
    p = tmp_path / 'geometry.csv'; _write_probe(p, rows)
    (out,) = summarize(p)
    assert out['radius_m'] is None and out['n_points'] < 8
