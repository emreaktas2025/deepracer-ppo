"""
Generic frame stacking, ordered or shuffled.

The shuffled variant is the capacity control (study design §5.1 T3, cell E):
identical input dimension and parameter count, temporal ordering destroyed. It
shares this class with ordered stacking precisely so the two cannot drift apart
in shape — a control that differed in dimension would control for nothing.
"""
from __future__ import annotations

from collections import deque

import numpy as np


class StackBuffer:
    def __init__(
        self,
        per_frame_dim: int,
        num_frames: int,
        shuffle: bool = False,
        rng: np.random.Generator | None = None,
    ):
        if num_frames < 1:
            raise ValueError(f'num_frames must be >= 1, got {num_frames}')
        self.per_frame_dim = int(per_frame_dim)
        self.num_frames = int(num_frames)
        self.shuffle = bool(shuffle)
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
        if self.shuffle:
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
