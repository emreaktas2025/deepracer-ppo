import numpy as np
import pytest

from src.framestack import StackBuffer


def test_stacked_dim_is_frames_times_per_frame_dim():
    assert StackBuffer(per_frame_dim=8, num_frames=4).stacked_dim == 32


def test_shuffled_stack_has_the_same_dim_as_ordered():
    # The capacity control must differ ONLY in temporal ordering.
    ordered = StackBuffer(per_frame_dim=8, num_frames=4, shuffle=False)
    shuffled = StackBuffer(per_frame_dim=8, num_frames=4, shuffle=True)
    assert ordered.stacked_dim == shuffled.stacked_dim


def test_reset_repeats_the_initial_frame():
    buf = StackBuffer(per_frame_dim=2, num_frames=3)
    out = buf.reset(np.array([1.0, 2.0], dtype=np.float32))
    np.testing.assert_array_equal(out, np.array([1, 2, 1, 2, 1, 2], dtype=np.float32))


def test_ordered_stack_preserves_recency_order():
    buf = StackBuffer(per_frame_dim=1, num_frames=3)
    buf.reset(np.array([0.0], dtype=np.float32))
    buf.step(np.array([1.0], dtype=np.float32))
    out = buf.step(np.array([2.0], dtype=np.float32))
    # oldest first, newest last
    np.testing.assert_array_equal(out, np.array([0, 1, 2], dtype=np.float32))


def test_shuffled_stack_holds_the_same_window_but_destroys_order():
    rng = np.random.default_rng(0)
    buf = StackBuffer(per_frame_dim=1, num_frames=4, shuffle=True, rng=rng)
    buf.reset(np.array([0.0], dtype=np.float32))
    outs = [buf.step(np.array([float(v)], dtype=np.float32)) for v in range(1, 40)]
    # Each output holds exactly the last four frames as a set...
    for i, out in enumerate(outs[3:], start=3):
        assert set(out.tolist()) == {float(v) for v in range(i - 2, i + 2)}
    # ...and at least one is not in recency order, or the control is not
    # destroying the temporal information it exists to destroy.
    assert any(list(o) != sorted(o) for o in outs[3:])


def test_wrong_frame_dim_is_rejected():
    buf = StackBuffer(per_frame_dim=4, num_frames=2)
    with pytest.raises(ValueError):
        buf.reset(np.array([1.0, 2.0], dtype=np.float32))
