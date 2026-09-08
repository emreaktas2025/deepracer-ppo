import numpy as np
import pytest

from testbed.track import make_track, first_limiting_cell
from testbed.dynamics import SPEED_TIERS


def test_track_has_the_requested_length():
    assert make_track(length=100, first_corner_at=40).shape == (100,)


def test_first_hard_corner_sits_where_requested():
    track = make_track(length=100, first_corner_at=40, corner_radius=0.1)
    # The top speed tier cannot survive a 0.1 m radius corner, so the first
    # limiting cell must be the corner we asked for.
    assert first_limiting_cell(track, speed=SPEED_TIERS[-1]) == 40


def test_corner_position_is_controllable():
    for at in (20, 40, 70):
        track = make_track(length=100, first_corner_at=at, corner_radius=0.1)
        assert first_limiting_cell(track, speed=SPEED_TIERS[-1]) == at


def test_approach_to_the_corner_is_straight():
    track = make_track(length=100, first_corner_at=40)
    assert np.all(track[:40] == 0.0)


def test_slow_enough_agent_is_never_limited():
    track = make_track(length=100, first_corner_at=40, corner_radius=5.0)
    # radius 5 m, mu 1.0 -> v_max = 7.0 m/s, far above every tier
    assert first_limiting_cell(track, speed=SPEED_TIERS[-1]) is None
