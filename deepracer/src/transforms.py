import os
import torch
import numpy as np
from collections import deque
from math import prod
import torch.nn as nn

# Un-flattened observation shapes of the DeepRacer simulator. They are facts about
# the simulator's sensors, stated here so the encoder and its tests do not need the
# simulator harness (docs/simulator-harness.md) to be installed.
LIDAR_SHAPE: tuple[int, ...]=(64,)                               # beams
CAMERA_SHAPE: tuple[int, ...]=(120, 160)                         # H x W
STEREO_CAMERA_SHAPE: tuple[int, ...]=(2,)+CAMERA_SHAPE           # C x H x W
FRONT_FACING_CAMERA_SHAPE: tuple[int, ...]=(3,)+CAMERA_SHAPE     # C x H x W
from src.framestack import StackBuffer

# pre-processing parameters
LIDAR_RANGE_MAX: float=1.00
LIDAR_RANGE_MIN: float=0.15
CAMERA_MAX_MEASUREMENT: int=255

# encoder params
HIDDEN_CHANNELS: int=16
LIDAR_LATENT_DIMENSION: int=32
CAMERA_LATENT_DIMENSION: int=96

# Frame stacking: number of consecutive observations the policy gets to see.
# 4 frames is the standard Atari-style setting and is enough for the policy
# to infer velocity directly from the pixels.
#
# Overridable via DR_NUM_FRAMES for the plateau ablation (see
# docs/specs/2026-08-29-plateau-ablation-design.md). Every derived shape and
# encoder in_channels below follows from this constant at import time, so
# DR_NUM_FRAMES=1 yields a true single-frame network (1-channel convs, correct
# dims) — not four copies of the same frame. Set it before any src.* import.
NUM_FRAMES: int=int(os.environ.get('DR_NUM_FRAMES', '4'))
assert NUM_FRAMES >= 1, f'DR_NUM_FRAMES must be >= 1, got {NUM_FRAMES}'

# Revision 8: 'ordered' (default, the archived behaviour) or 'repeated' (the
# capacity control of cell E). Read at import time, like DR_NUM_FRAMES.
STACK_MODE: str = os.environ.get('DR_STACK_MODE', 'ordered')

# flattened observation shapes (per-frame, raw from sim)
LIDAR_FLATTEN_SHAPE: int=prod(LIDAR_SHAPE)
STEREO_FLATTEN_CAMERA_SHAPE: int=prod(STEREO_CAMERA_SHAPE)
FRONT_FLATTEN_FACING_CAMERA_SHAPE: int=prod(FRONT_FACING_CAMERA_SHAPE)

# Stacked-observation shapes. Layout is LIDAR-first, frame-major:
#   [ lidar_t-3, lidar_t-2, lidar_t-1, lidar_t,                # 4 * 64
#     left_t-3,  left_t-2,  left_t-1,  left_t,                 # 4 * 120 * 160
#     right_t-3, right_t-2, right_t-1, right_t ]               # 4 * 120 * 160
# Stacking by eye (instead of interleaving stereo pairs per frame) lets the
# UnflattenObservation slice each eye cleanly into a 4-channel tensor.
STACKED_LIDAR_FLATTEN_SHAPE: int=NUM_FRAMES*LIDAR_FLATTEN_SHAPE
STACKED_PER_EYE_FLATTEN_SHAPE: int=NUM_FRAMES*prod(STEREO_CAMERA_SHAPE[1:])
STACKED_OBS_FLATTEN_SHAPE: int=(
    STACKED_LIDAR_FLATTEN_SHAPE + 2*STACKED_PER_EYE_FLATTEN_SHAPE
)


def initialize(layer, bias_const=0.01, std=np.sqrt(2)):
    '''Example NN weight initialization strategy.'''
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def activation():
    '''Example NN activation function.'''
    return nn.LeakyReLU()


class CNN(nn.Module):
    def __init__(
            self,
            in_channels,
            out_channels,
            hidden_channels: int=HIDDEN_CHANNELS,
            one_dimensional: bool=False
        ):
        super().__init__()
        conv = nn.Conv1d if one_dimensional else nn.Conv2d
        self.network = nn.Sequential(
            initialize(conv(
                in_channels, hidden_channels, kernel_size=4, stride=2,
            )),
            activation(),
            initialize(conv(
                hidden_channels, out_channels, kernel_size=4, stride=2
            )),
            activation(),
        )

    def forward(self, x):
        return self.network(x)


class PreprocessLiDAR(nn.Module):
    '''
    Normalize LiDAR ranges to [0, 1].
    Raw readings are in [LIDAR_RANGE_MIN, LIDAR_RANGE_MAX] meters.
    Values outside this range are undefined and clamped.
    '''
    def forward(self, x):
        x = x.float()
        x = x.clamp(LIDAR_RANGE_MIN, LIDAR_RANGE_MAX)
        x = (x - LIDAR_RANGE_MIN) / (LIDAR_RANGE_MAX - LIDAR_RANGE_MIN)
        return x


class PreprocessCamera(nn.Module):
    '''
    Normalize pixel values from [0, 255] to [0, 1].
    '''
    def forward(self, x):
        return x.float() / CAMERA_MAX_MEASUREMENT


class PreprocessStereoCameras(PreprocessCamera):
    '''Stereo camera preprocessor — inherits normalization from PreprocessCamera.'''


class PreprocessFrontFacingCamera(PreprocessCamera):
    '''Front-facing camera preprocessor — inherits normalization from PreprocessCamera.'''


class EncodeStereoCameras(nn.Module):
    '''
    CNN encoder for stereo camera observations with NUM_FRAMES-frame stacking.
    Input shape: (B, 2*NUM_FRAMES, H, W) — channels 0..NUM_FRAMES-1 are the
    left eye's most-recent NUM_FRAMES frames, channels NUM_FRAMES..2*NUM_FRAMES-1
    are the right eye's. Each eye is encoded independently, then fused via a
    stereo CNN.
    Output: (B, CAMERA_LATENT_DIMENSION)
    '''
    def __init__(self, latent_dim=CAMERA_LATENT_DIMENSION):
        super().__init__()
        self.image_encoder = nn.Sequential(
            PreprocessStereoCameras(),
            CNN(
                in_channels=NUM_FRAMES,
                out_channels=HIDDEN_CHANNELS//2
            )
        )
        self.stereo_encoder = nn.Sequential(
            CNN(
                in_channels=HIDDEN_CHANNELS,
                out_channels=4*HIDDEN_CHANNELS  # 64
            ),
        )
        self.output_layer = nn.Sequential(
            nn.Flatten(),
            initialize(
                nn.Linear(
                    10*16*HIDDEN_CHANNELS,  # 2560
                    latent_dim,
                )
            ),
            activation(),
        )

    def forward(self, x):
        left = x[:, 0:NUM_FRAMES, :, :]
        right = x[:, NUM_FRAMES:2*NUM_FRAMES, :, :]
        left_encoded = self.image_encoder(left)
        right_encoded = self.image_encoder(right)

        stereo = torch.cat(
            (left_encoded, right_encoded), 1
        )
        stereo_encoded = self.stereo_encoder(stereo)

        return self.output_layer(stereo_encoded)


class EncodeFrontFacingCamera(nn.Module):
    '''
    CNN encoder for front-facing color camera observations.
    Input shape: (B, 3, H, W) — RGB image.
    Output: (B, CAMERA_LATENT_DIMENSION)
    '''
    def __init__(self, latent_dim=CAMERA_LATENT_DIMENSION):
        super().__init__()
        self.image_encoder = nn.Sequential(
            PreprocessFrontFacingCamera(),
            CNN(
                in_channels=3,
                out_channels=HIDDEN_CHANNELS
            ),
            CNN(
                in_channels=HIDDEN_CHANNELS,
                out_channels=HIDDEN_CHANNELS
            )
        )
        self.output_layer = nn.Sequential(
            nn.Flatten(),
            initialize(
                nn.Linear(
                    10*16*HIDDEN_CHANNELS,  # 2560
                    latent_dim,
                )
            ),
            activation(),
        )

    def forward(self, x):
        image_encoded = self.image_encoder(x)
        return self.output_layer(image_encoded)


class EncodeLiDAR(nn.Module):
    '''
    1D CNN encoder for stacked LiDAR observations.
    Input shape: (B, NUM_FRAMES, 64) — NUM_FRAMES recent frames, 64 radial
    distance readings each. Channels = frames lets the conv learn temporal
    patterns per radial bin. Final Linear input stays 14*HIDDEN_CHANNELS=224
    because the spatial dim (64) is unchanged.
    Output: (B, LIDAR_LATENT_DIMENSION)
    '''
    def __init__(self, latent_dim=LIDAR_LATENT_DIMENSION):
        super().__init__()
        self.lidar_encoder = nn.Sequential(
            PreprocessLiDAR(),
            CNN(
                in_channels=NUM_FRAMES,
                out_channels=HIDDEN_CHANNELS,
                one_dimensional=True,
            ),
        )
        self.output_layer = nn.Sequential(
            nn.Flatten(),
            initialize(
                nn.Linear(
                    14*HIDDEN_CHANNELS,  # 224
                    latent_dim,
                )
            ),
            activation(),
        )

    def forward(self, x):
        # x arrives as (B, NUM_FRAMES, 64) directly from UnflattenObservation;
        # no unsqueeze needed.
        lidar_encoded = self.lidar_encoder(x)
        return self.output_layer(lidar_encoded)


class UnflattenObservation(nn.Module):
    '''
    Splits the flat stacked observation vector back into camera and LiDAR
    tensors. Layout (produced by FrameStack):
      [ stacked LIDAR  (4 * 64 = 256)
        stacked LEFT   (4 * 120 * 160 = 76 800)
        stacked RIGHT  (4 * 120 * 160 = 76 800) ]
    Returns:
      camera: (B, 2 * NUM_FRAMES, H, W) — channels 0..NUM_FRAMES-1 = left,
              NUM_FRAMES..2*NUM_FRAMES-1 = right
      lidar:  (B, NUM_FRAMES, 64)
    '''
    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        H, W = STEREO_CAMERA_SHAPE[1], STEREO_CAMERA_SHAPE[2]
        per_eye = NUM_FRAMES * H * W

        lidar_section = x[..., :STACKED_LIDAR_FLATTEN_SHAPE]
        left_start = STACKED_LIDAR_FLATTEN_SHAPE
        right_start = left_start + per_eye
        left_section = x[..., left_start:right_start]
        right_section = x[..., right_start:right_start + per_eye]

        lidar = lidar_section.reshape(-1, NUM_FRAMES, LIDAR_SHAPE[0])
        left = left_section.reshape(-1, NUM_FRAMES, H, W)
        right = right_section.reshape(-1, NUM_FRAMES, H, W)
        camera = torch.cat((left, right), dim=1)
        return camera, lidar


class FrameStack:
    '''
    Rolling window of the last `num_frames` raw per-frame observations from
    deepracer_gym, emitted in the stacked flat layout UnflattenObservation
    consumes (LIDAR-first, then each eye, oldest frame first within each).

    Built on three StackBuffers (lidar, left eye, right eye) so DeepRacer and
    the testbed share one stacking implementation. `mode='repeated'` is cell
    E's capacity control. 'shuffled' is refused: three independent buffers
    would permute the lidar and the two eyes differently.
    '''
    def __init__(self, num_frames: int = NUM_FRAMES, mode: str = STACK_MODE):
        if mode not in ('ordered', 'repeated'):
            raise ValueError(f"FrameStack mode must be 'ordered' or 'repeated', got {mode!r}")
        self.num_frames = num_frames
        self.mode = mode
        self._H = STEREO_CAMERA_SHAPE[1]
        self._W = STEREO_CAMERA_SHAPE[2]
        self._per_frame_dim = LIDAR_FLATTEN_SHAPE + STEREO_FLATTEN_CAMERA_SHAPE
        eye_dim = self._H * self._W
        self._lidar = StackBuffer(LIDAR_FLATTEN_SHAPE, num_frames, mode=mode)
        self._left = StackBuffer(eye_dim, num_frames, mode=mode)
        self._right = StackBuffer(eye_dim, num_frames, mode=mode)

    def _split(self, flat_obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        flat = np.asarray(flat_obs).reshape(-1)
        if flat.shape[0] != self._per_frame_dim:
            raise ValueError(
                f'FrameStack expected per-frame obs of dim {self._per_frame_dim}, '
                f'got {flat.shape[0]}.'
            )
        lidar = flat[:LIDAR_FLATTEN_SHAPE]
        cameras = flat[LIDAR_FLATTEN_SHAPE:].reshape(STEREO_CAMERA_SHAPE)
        # cameras[0] = left, cameras[1] = right (per deepracer_gym convention)
        return lidar, cameras[0], cameras[1]

    def reset(self, flat_obs: np.ndarray) -> np.ndarray:
        '''Initialise the window by repeating the initial observation.'''
        lidar, left, right = self._split(flat_obs)
        return np.concatenate((
            self._lidar.reset(lidar.ravel()),
            self._left.reset(left.ravel()),
            self._right.reset(right.ravel()),
        )).astype(np.float32)

    def step(self, flat_obs: np.ndarray) -> np.ndarray:
        '''Push the new obs into the window and return the stacked flat vector.'''
        lidar, left, right = self._split(flat_obs)
        return np.concatenate((
            self._lidar.step(lidar.ravel()),
            self._left.step(left.ravel()),
            self._right.step(right.ravel()),
        )).astype(np.float32)

    @property
    def stacked_dim(self) -> int:
        return STACKED_OBS_FLATTEN_SHAPE


class EncodeObservation(nn.Module):
    '''
    Full observation encoder: unflattens, encodes cameras and LiDAR,
    then concatenates into a single latent vector.
    Output dim: CAMERA_LATENT_DIMENSION + LIDAR_LATENT_DIMENSION = 128
    '''
    def __init__(self):
        super().__init__()
        self.unflatten = UnflattenObservation()
        self.camera_encoder = EncodeStereoCameras()
        self.lidar_encoder = EncodeLiDAR()

    def forward(self, x):
        camera, lidar = self.unflatten(x)
        camera_encoded = self.camera_encoder(camera)
        lidar_encoded  = self.lidar_encoder(lidar)
        return torch.cat((camera_encoded, lidar_encoded), dim=-1)