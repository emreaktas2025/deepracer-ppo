from collections import deque

import numpy as np
import pytest

from src.framestack import StackBuffer


def _frames(n, dim, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=dim).astype(np.float32) for _ in range(n)]


def test_repeated_mode_tiles_the_newest_frame():
    buf = StackBuffer(per_frame_dim=3, num_frames=4, mode='repeated')
    fs = _frames(6, 3)
    buf.reset(fs[0])
    for f in fs[1:]:
        out = buf.step(f)
    np.testing.assert_array_equal(out, np.tile(fs[-1], 4))


def test_repeated_mode_has_the_ordered_input_dimension():
    # capacity control: identical dimension, zero temporal information
    assert StackBuffer(8, 4, mode='repeated').stacked_dim == StackBuffer(8, 4).stacked_dim


def test_mode_defaults_preserve_the_shuffle_flag():
    assert StackBuffer(2, 2).mode == 'ordered'
    assert StackBuffer(2, 2, shuffle=True).mode == 'shuffled'


def test_unknown_or_contradictory_modes_are_rejected():
    with pytest.raises(ValueError):
        StackBuffer(2, 2, mode='sorted')
    with pytest.raises(ValueError):
        StackBuffer(2, 2, shuffle=True, mode='repeated')


def _archived_framestack_output(frames_seq, num_frames, split):
    """The pre-Revision-8 FrameStack._stacked_flat algorithm, verbatim."""
    window = deque(maxlen=num_frames)
    outs = []
    for i, flat in enumerate(frames_seq):
        if i == 0:
            window.clear()
            for _ in range(num_frames):
                window.append(split(flat))
        else:
            window.append(split(flat))
        lidars = np.concatenate([f[0].ravel() for f in window])
        lefts = np.concatenate([f[1].ravel() for f in window])
        rights = np.concatenate([f[2].ravel() for f in window])
        outs.append(np.concatenate((lidars, lefts, rights)).astype(np.float32))
    return outs


@pytest.mark.parametrize('num_frames', [1, 2, 4])
def test_ordered_framestack_is_identical_to_the_archived_implementation(num_frames):
    from src.transforms import FrameStack
    fs = FrameStack(num_frames=num_frames, mode='ordered')
    frames_seq = _frames(7, fs._per_frame_dim, seed=num_frames)
    expected = _archived_framestack_output(frames_seq, num_frames, fs._split)
    got = [fs.reset(frames_seq[0])] + [fs.step(f) for f in frames_seq[1:]]
    for e, g in zip(expected, got):
        np.testing.assert_array_equal(e, g)


def test_repeated_framestack_equals_the_newest_frame_in_every_slot():
    from src.transforms import FrameStack
    fs = FrameStack(num_frames=4, mode='repeated')
    frames_seq = _frames(5, fs._per_frame_dim, seed=9)
    fs.reset(frames_seq[0])
    for f in frames_seq[1:]:
        out = fs.step(f)
    lidar, left, right = fs._split(frames_seq[-1])
    expected = np.concatenate([np.tile(lidar.ravel(), 4), np.tile(left.ravel(), 4),
                               np.tile(right.ravel(), 4)]).astype(np.float32)
    np.testing.assert_array_equal(out, expected)
    assert out.shape[0] == fs.stacked_dim


def test_framestack_refuses_shuffled_mode():
    # three independent buffers would permute lidar and each eye differently
    from src.transforms import FrameStack
    with pytest.raises(ValueError):
        FrameStack(num_frames=4, mode='shuffled')
