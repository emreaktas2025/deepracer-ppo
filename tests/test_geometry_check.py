import math
import numpy as np
import pytest

from analysis.phase2a_geometry_check import (
    menger_curvature,
    waypoint_curvatures,
    first_limiting_corner,
    steps_to_waypoint,
    tightest_corner,
)


def test_collinear_points_have_zero_curvature():
    assert menger_curvature((0.0, 0.0), (1.0, 0.0), (2.0, 0.0)) == 0.0


def test_circle_curvature_is_inverse_radius():
    # Three points on a circle of radius 2 must give curvature 0.5.
    r = 2.0
    pts = [(r * math.cos(t), r * math.sin(t)) for t in (0.0, 0.4, 0.8)]
    assert menger_curvature(*pts) == pytest.approx(0.5, rel=1e-6)


def test_waypoint_curvatures_are_index_aligned_and_wrap():
    # A closed square-ish loop: curvature array must be one value per waypoint.
    wps = [
        {'idx': i, 'x': x, 'y': y}
        for i, (x, y) in enumerate([(0, 0), (1, 0), (2, 0), (2, 1), (1, 1), (0, 1)])
    ]
    k = waypoint_curvatures(wps)
    assert k.shape == (6,)
    assert k[1] == pytest.approx(0.0, abs=1e-9)   # straight run
    assert k[2] > 0.0                              # the turn


def test_first_limiting_corner_finds_the_earliest_slow_corner():
    # Bumping waypoint 3 off the line creates a kink there, but 3-point
    # (Menger) curvature also picks up nonzero curvature at its immediate
    # neighbours (2 and 4), since their own triples include the moved point.
    # The apex at index 3 is the tightest: limit speed sqrt(mu*g*r) ~= 3.50
    # m/s there vs ~4.76 m/s at its neighbours (mu=1.0). cruise_speed=4.0
    # sits between those two, so only the true apex is limiting.
    wps = [{'idx': i, 'x': float(i), 'y': 0.0} for i in range(8)]
    wps[3]['y'] = 0.5
    assert first_limiting_corner(wps, cruise_speed=0.1, mu=1.0) is None
    assert first_limiting_corner(wps, cruise_speed=4.0, mu=1.0) == 3


def test_tightest_corner_finds_the_point_of_maximum_curvature():
    # Same fixture as the first_limiting_corner test: the only kink with
    # positive curvature is the bump at index 3 (radius 1.25 m, curvature 0.8
    # 1/m); its neighbours (2, 4) have shallower curvature from the smear.
    wps = [{'idx': i, 'x': float(i), 'y': 0.0} for i in range(8)]
    wps[3]['y'] = 0.5
    idx, curvature, radius = tightest_corner(wps)
    assert idx == 3
    assert curvature == pytest.approx(0.8, rel=1e-6)
    assert radius == pytest.approx(1.25, rel=1e-6)


def test_steps_to_waypoint_converts_via_observed_progress_rate():
    # 111 waypoints, agent reached 12.7% progress in 34 steps.
    # Waypoint 14 is 12.6% of the lap, so it should land at ~33.8 steps.
    assert steps_to_waypoint(14, 111, progress_pct=12.7, steps=34) == pytest.approx(
        33.8, abs=0.5
    )
