"""
Generic frame stacking: ordered, shuffled, or repeated.

`repeated` is the capacity control (Revision 8 spec §0.3): the current frame
copied `num_frames` times, with identical input dimension and parameter count
and zero temporal information. `shuffled` destroys order but not velocity: the
car only moves forward, so an unordered set of frames still encodes how far it
moved (decoding R^2 0.17 vs 0.24 ordered). It is kept as a partial-information
arm, not as a control. All three share this class so they cannot drift apart
in shape.
"""
from __future__ import annotations

from collections import deque

import numpy as np

STACK_MODES: tuple[str, ...] = ('ordered', 'shuffled', 'repeated')


class StackBuffer:
    def __init__(
        self,
        per_frame_dim: int,
        num_frames: int,
        shuffle: bool = False,
        rng: np.random.Generator | None = None,
        mode: str | None = None,
    ):
        if num_frames < 1:
            raise ValueError(f'num_frames must be >= 1, got {num_frames}')
        if mode is None:
            mode = 'shuffled' if shuffle else 'ordered'
        elif shuffle and mode != 'shuffled':
            raise ValueError(f'shuffle=True contradicts mode={mode!r}')
        if mode not in STACK_MODES:
            raise ValueError(f'mode must be one of {STACK_MODES}, got {mode!r}')
        self.mode = mode
        self.per_frame_dim = int(per_frame_dim)
        self.num_frames = int(num_frames)
        self.shuffle = mode == 'shuffled'
        self.rng = rng if rng is not None else np.random.default_rng()
        self._frames: deque = deque(maxlen=self.num_frames)

    @property
    def stacked_dim(self) -> int:
        return self.per_frame_dim * self.num_frames

    def _check(self, frame: np.ndarray) -> np.ndarray:
        flat = np.asarray(frame, dtype=np.float32).reshape(-1)
        if flat.shape[0] != self.per_frame_dim:
            raise ValueError(
                f'StackBuffer expected a frame of dim {self.per_frame_dim}, '
                f'got {flat.shape[0]}.'
            )
        return flat

    def _stacked(self) -> np.ndarray:
        frames = list(self._frames)
        if self.mode == 'repeated':
            frames = [frames[-1]] * self.num_frames
        elif self.mode == 'shuffled':
            order = self.rng.permutation(len(frames))
            frames = [frames[i] for i in order]
        return np.concatenate(frames).astype(np.float32)

    def reset(self, frame: np.ndarray) -> np.ndarray:
        flat = self._check(frame)
        self._frames.clear()
        for _ in range(self.num_frames):
            self._frames.append(flat)
        return self._stacked()

    def step(self, frame: np.ndarray) -> np.ndarray:
        self._frames.append(self._check(frame))
        return self._stacked()
