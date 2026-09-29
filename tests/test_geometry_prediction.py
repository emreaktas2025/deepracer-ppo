import math

import numpy as np
import pytest

from analysis.geometry_prediction import mean_steps_to_limit, passes, predicted_plateau_steps


def _circle(n=400, r=5.0):
    return [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n)) for i in range(n)]


def test_closed_track_without_a_tight_corner_gives_inf():
    assert predicted_plateau_steps(_circle(), min_radius_m=2.0, step_dist_m=0.08) == math.inf


def test_closed_track_tighter_than_the_limit_everywhere_gives_zero():
    assert predicted_plateau_steps(_circle(r=1.0), min_radius_m=2.0, step_dist_m=0.08) == pytest.approx(0.0)


def test_core_averages_over_every_start_and_both_directions():
    radius = np.full(200, 10.0); radius[50:55] = 0.5
    seg = np.full(200, 0.1)
    got = mean_steps_to_limit(radius, seg, min_radius=2.0, step_dist=0.1)
    d_fwd = [0 if 50 <= i < 55 else (50 - i) % 200 for i in range(200)]
    d_rev = [0 if 50 <= i < 55 else (i - 54) % 200 for i in range(200)]
    assert got == pytest.approx(np.mean(d_fwd + d_rev))


def test_pass_rule_is_twenty_percent():
    assert passes(34.0, 30.0) and passes(34.0, 40.0)
    assert not passes(34.0, 26.0) and not passes(34.0, 42.0)
    assert not passes(math.inf, 34.0)
