"""
Smoke test for FrameStack + the modified encoders + the 15-action space.

No simulator needed; uses synthetic random observations of the right per-frame
shape.

Asserts:
  1. FrameStack.reset returns the correct stacked dim.
  2. FrameStack.step returns the same stacked dim (deque dropped oldest).
  3. UnflattenObservation produces (1, 8, 120, 160) camera and (1, 4, 64) lidar.
  4. PPOAgent forward pass on stacked obs returns 15-d logits and a scalar value.
  5. configs/agent_params.json has 15 entries in action_space.
  6. The deque actually rolls (stacked obs differs after 4 distinct frames).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

# allow imports from repo root regardless of CWD
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agents import PPOAgent
from src.transforms import (
    FrameStack,
    UnflattenObservation,
    NUM_FRAMES,
    LIDAR_FLATTEN_SHAPE,
    STEREO_FLATTEN_CAMERA_SHAPE,
    STACKED_OBS_FLATTEN_SHAPE,
)


PER_FRAME_DIM = LIDAR_FLATTEN_SHAPE + STEREO_FLATTEN_CAMERA_SHAPE


def random_per_frame_obs(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random(PER_FRAME_DIM, dtype=np.float32)


def main() -> int:
    print('=== frame-stack + encoder + action-space smoke test ===\n')
    fail = []

    def check(label, ok):
        status = 'OK' if ok else 'FAIL'
        print(f'  [{status}] {label}')
        if not ok:
            fail.append(label)

    # 1 + 2: shape invariants on FrameStack
    fs = FrameStack(NUM_FRAMES)
    raw0 = random_per_frame_obs(0)
    out_reset = fs.reset(raw0)
    check(f'1. reset out shape == ({STACKED_OBS_FLATTEN_SHAPE},)',
          out_reset.shape == (STACKED_OBS_FLATTEN_SHAPE,))
    check('1b. reset dtype is float32', out_reset.dtype == np.float32)

    raw1 = random_per_frame_obs(1)
    out_step = fs.step(raw1)
    check(f'2. step out shape unchanged ({STACKED_OBS_FLATTEN_SHAPE},)',
          out_step.shape == (STACKED_OBS_FLATTEN_SHAPE,))

    # 6: rolling buffer actually rolls after 4 new frames
    fs2 = FrameStack(NUM_FRAMES)
    fs2.reset(random_per_frame_obs(100))
    obs_after_3 = fs2.step(random_per_frame_obs(101))
    obs_after_3 = fs2.step(random_per_frame_obs(102))
    obs_after_3 = fs2.step(random_per_frame_obs(103))
    obs_after_4 = fs2.step(random_per_frame_obs(104))  # this drops obs(100)
    different_after_full_roll = not np.allclose(obs_after_3, obs_after_4)
    check('6. deque rolls when 4+1 distinct frames pushed',
          different_after_full_roll)

    # 3: unflatten round trip
    unfl = UnflattenObservation()
    cam, lid = unfl(torch.from_numpy(out_step))
    check('3a. camera shape (1, 8, 120, 160)',
          tuple(cam.shape) == (1, 2 * NUM_FRAMES, 120, 160))
    check('3b. lidar shape (1, 4, 64)',
          tuple(lid.shape) == (1, NUM_FRAMES, 64))

    # 4: agent forward pass
    n_actions = 15
    obs_dim = STACKED_OBS_FLATTEN_SHAPE
    agent = PPOAgent(obs_dim=obs_dim, n_actions=n_actions)
    x = torch.from_numpy(out_step).unsqueeze(0)
    with torch.no_grad():
        action, logp, entropy, value = agent.get_action_and_value(x)
        # also get the raw logits via internal path
        latent = agent._encode(x)
        logits = agent.actor(latent)
    check('4a. logits shape (1, 15)', tuple(logits.shape) == (1, 15))
    check('4b. value shape (1, 1)', tuple(value.shape) == (1, 1))
    check('4c. action is scalar tensor', action.shape == torch.Size([1]))

    # 5: agent_params.json has 15 actions
    cfg_path = Path(__file__).resolve().parent.parent / 'configs' / 'agent_params.json'
    cfg = json.loads(cfg_path.read_text())
    check('5. agent_params.json action_space length == 15',
          len(cfg['action_space']) == 15)

    if fail:
        print(f'\nFAIL: {len(fail)} check(s) failed.')
        return 1
    print('\nPASS: all frame-stack / encoder / action-space checks passed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
