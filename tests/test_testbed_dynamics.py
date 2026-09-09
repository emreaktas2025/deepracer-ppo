import pytest

from testbed.dynamics import SPEED_TIERS, step_speed, is_crash


def test_zero_inertia_snaps_to_the_commanded_tier():
    # The T5 falsification condition: with no inertia the commanded tier IS
    # the speed, so velocity is fully determined by the last action and is no
    # longer hidden state. That means the output must be independent of the
    # PRIOR speed, not merely correct when starting from 0 — so this checks
    # several non-zero starting speeds, not just the zero-start coincidence.
    assert step_speed(speed=0.0, target_speed=1.2, inertia=0.0) == pytest.approx(1.2)
    assert step_speed(speed=0.9, target_speed=1.2, inertia=0.0) == pytest.approx(1.2)
    # 0.7999999999999998 in floating point, hence approx.
    assert step_speed(speed=5.0, target_speed=0.8, inertia=0.0) == pytest.approx(0.8)


def test_inertia_approaches_the_target_without_reaching_it_in_one_step():
    v = step_speed(speed=0.0, target_speed=1.2, inertia=0.75)
    assert 0.0 < v < 1.2


def test_inertia_converges_to_the_target_over_many_steps():
    v = 0.0
    for _ in range(200):
        v = step_speed(speed=v, target_speed=1.2, inertia=0.75)
    assert v == pytest.approx(1.2, abs=1e-3)


def test_speed_is_never_negative():
    assert step_speed(speed=0.0, target_speed=-5.0, inertia=0.0) == 0.0


def test_crash_iff_speed_exceeds_the_curvature_limit():
    # radius 0.5 m, mu 1.0 -> v_max = sqrt(1.0 * 9.81 * 0.5) = 2.214 m/s
    curvature = 1.0 / 0.5
    assert not is_crash(speed=2.0, curvature=curvature, mu=1.0)
    assert is_crash(speed=2.5, curvature=curvature, mu=1.0)


def test_straight_track_never_crashes():
    assert not is_crash(speed=99.0, curvature=0.0, mu=1.0)


def test_speed_tiers_mirror_the_deepracer_action_space():
    assert SPEED_TIERS == (0.5, 0.8, 1.2)
