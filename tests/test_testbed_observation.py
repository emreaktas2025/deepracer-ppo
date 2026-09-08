import numpy as np
import pytest

from testbed.observation import observe, observation_dim, NUM_RAYS
from testbed.track import make_track


def test_observation_is_a_function_of_position_only():
    # THE core invariant: with the velocity switch off, two agents at the same
    # position but different speeds receive identical observations. This is
    # what makes velocity hidden state.
    track = make_track(length=100, first_corner_at=40)
    slow = observe(track, position=10, speed=0.1, include_velocity=False)
    fast = observe(track, position=10, speed=1.2, include_velocity=False)
    np.testing.assert_array_equal(slow, fast)


def test_velocity_switch_makes_speed_observable():
    track = make_track(length=100, first_corner_at=40)
    slow = observe(track, position=10, speed=0.1, include_velocity=True)
    fast = observe(track, position=10, speed=1.2, include_velocity=True)
    assert not np.array_equal(slow, fast)
    assert slow[-1] == pytest.approx(0.1)
    assert fast[-1] == pytest.approx(1.2)


def test_observation_dims_match_the_switch():
    assert observation_dim(include_velocity=False) == NUM_RAYS
    assert observation_dim(include_velocity=True) == NUM_RAYS + 1


def test_rays_report_upcoming_curvature():
    track = make_track(length=100, first_corner_at=10, corner_radius=0.1)
    # Standing at 9 with 8 rays, the corner at 10 is one cell ahead and must
    # register in the first ray.
    obs = observe(track, position=9, speed=0.0, include_velocity=False)
    assert obs[0] > 0.0
    # Standing at 50, the corner is behind; the near rays see gentle curvature.
    far = observe(track, position=50, speed=0.0, include_velocity=False)
    assert far[0] < 1.0


def test_observation_is_float32_and_finite():
    track = make_track(length=100, first_corner_at=40)
    obs = observe(track, position=98, speed=0.5, include_velocity=True)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
