# Revision 8 · Plan 1 — DeepRacer tier on PACE ICE

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make every Revision 8 DeepRacer cell runnable as an isolated, requeue-safe SLURM array task on PACE ICE, and produce the throughput and geometry probe that has to run before the 2026-10-05 maintenance.

**Architecture:** Each cell differs from the others only in per-process settings: CLI flags and `DR_*` environment variables. Nothing is edited in a shared file on disk. Pure logic lives in small, import-light modules (`src/run_config.py`, `src/run_record.py`, `pace/*.py`) so it can be unit-tested without the simulator. `src/run.py` only wires those modules in. The bash launchers keep their current behaviour when no `DR_*` variable is set.

**Tech Stack:** Python 3 (the `deepracer` conda env), PyTorch, gymnasium, pytest, bash, Apptainer, and SLURM on ICE.

**Spec:** `docs/specs/2026-09-27-observability-study-rev8-design.md` (§6, §7, §8). Plans 2-4 cover the testbed (§4), the benchmarks (§5), and the protocol and analysis (§3, power statements, geometry prediction).

## Global Constraints

- DeepRacer cells: `reInvent2019_wide`, seeds 0-4, **700,000 steps**, no early stopping.
- Hyperparameters held for every cell: lr 1.0e-4 annealed, ent_coef 0.015, γ 0.99, λ 0.95, clip 0.2, 512-step rollouts, 4 epochs, minibatch 128.
- Cells: C (v1, 1 frame), P (v2, 4 ordered), A (v1, 4 ordered), D (v1, 2 ordered), E (v1, 4 **repeated**), B (v2, 1), F (v1, 1, **dones fixed**). Every cell except F keeps the archived dones behaviour. 35 runs.
- Races are **time trials**: `NUMBER_OF_BOT_CARS: '0'`, `NUMBER_OF_OBSTACLES: '0'`. The committed `configs/environment_params.yaml` currently resolves to `head_to_bot`, so every job must use its own forced copy.
- CPU-only jobs, so ICE's GPU caps do not apply.
- With every new flag off, `src/run.py` must behave exactly as it does today. The archived-run calibration depends on this.
- The fast test suite passes before and after every task: `~/miniconda3/envs/deepracer/bin/python -m pytest -q -m "not slow" tests` (baseline **87 passed**). Run all commands from the repository root unless a step says otherwise.

## Review Focus

1. **Resuming after a requeue must not duplicate episodes.** Steps after the last checkpoint are replayed, so `episodes.csv` must drop rows beyond the checkpoint's `global_step` on resume. Pinned in Task 4.
2. **A resumed run must not silently become a different cell.** Reward, stack mode, frame count, dones mode, seed and budget are all checked against the checkpoint, and checkpoints written before Revision 8 are refused. Pinned in Task 3.
3. **Two array tasks on one node must not share ports or an Apptainer instance.** Pinned in Task 5, with a stub-`apptainer` test in Task 6.
4. **The simulator must run a time trial even though the committed config says head-to-bot.** Pinned in Task 7 through the real `get_race_type`.
5. **The ordered stack must stay byte-identical to the archived `FrameStack`**, or cells lose comparability with the archived runs. Pinned in Task 2 by a golden test.

---

## File Structure

| File | Responsibility |
|---|---|
| `deepracer/configs/reward_function_v1.py` (create) | verbatim copy of `analysis/reward_v1.py`, importable by the client |
| `deepracer/src/run_config.py` (create) | reward selection, dones-after-reset rule, resume-compatibility check, cell-config keys |
| `deepracer/src/run_record.py` (create) | `episodes.csv` log (resume-safe), `manifest.json`, `config_hash` |
| `deepracer/src/framestack.py` (modify) | `StackBuffer` gains `mode` ∈ {ordered, shuffled, repeated} |
| `deepracer/src/transforms.py` (modify) | `FrameStack` rebuilt on three `StackBuffer`s; `DR_STACK_MODE` |
| `deepracer/src/run.py` (modify) | flags `--seed --reward --fix-dones --run-dir`, SIGUSR1, and wiring for the above |
| `deepracer/scripts/start_deepracer.sh`, `stop_deepracer.sh` (modify) | honour `DR_INSTANCE DR_GYM_PORT DR_GAZEBO_PORT DR_ROS_PORT DR_CONFIGS_DIR DR_SIF DR_SIM_CPUS DR_SIM_MEM`; skip the image build when the SIF exists |
| `pace/build_sif.sh` (create) | one-time Apptainer image build |
| `pace/jobenv.py` (create) | per-job instance name and port triple |
| `pace/prepare_configs.py` (create) | per-job configs copy forced to a time trial |
| `pace/cells.yaml`, `pace/manifest.py`, `pace/runs.csv` (create) | the 35-run manifest |
| `pace/run_cell.sh`, `pace/array.sbatch`, `pace/submit.sh` (create) | one run per array task, requeue on walltime |
| `pace/probe_geometry.py`, `pace/run_geometry_probe.sh`, `pace/probe.sbatch` (create) | the ICE probe |
| `analysis/probe_geometry.py` (create) | turning-radius and timestep fits from the probe CSV |
| `tests/test_run_config.py`, `test_run_record.py`, `test_stack_modes.py`, `test_run_integration.py`, `test_pace_jobenv.py`, `test_sim_scripts.py`, `test_prepare_configs.py`, `test_pace_manifest.py`, `test_probe_geometry.py` (create) | tests |

---

### Task 1: Per-process reward selection

**Files:**
- Create: `deepracer/configs/reward_function_v1.py`
- Create: `deepracer/src/run_config.py`
- Test: `tests/test_run_config.py`

**Interfaces:**
- Produces: `src.run_config.select_reward(name: str) -> Callable[[dict], float]`, with `name` in `REWARDS = ('v1', 'v2')`.

- [ ] **Step 1: Copy the v1 reward so the client can import it**

```bash
cp analysis/reward_v1.py deepracer/configs/reward_function_v1.py
```

- [ ] **Step 2: Write the failing tests**

```python
# tests/test_run_config.py
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_v1_reward_module_is_byte_identical_to_the_recovered_v1():
    # cell C must train on exactly the reward the archived plateau run used
    assert (ROOT / 'deepracer/configs/reward_function_v1.py').read_bytes() == \
        (ROOT / 'analysis/reward_v1.py').read_bytes()


def test_select_reward_returns_the_v1_and_v2_functions():
    from src.run_config import select_reward
    import configs.reward_function as v2
    import configs.reward_function_v1 as v1
    assert select_reward('v1') is v1.reward_function
    assert select_reward('v2') is v2.reward_function


def test_select_reward_rejects_unknown_names():
    from src.run_config import select_reward
    with pytest.raises(ValueError, match='v3'):
        select_reward('v3')
```

- [ ] **Step 3: Run it and confirm it fails**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_run_config.py -v`
Expected: the first test PASSES (the file was just copied). The other two FAIL with `ModuleNotFoundError: No module named 'src.run_config'`.

- [ ] **Step 4: Implement**

```python
# deepracer/src/run_config.py
"""
Per-run configuration for the DeepRacer tier (Revision 8, spec §7).

Everything that distinguishes one confirmation cell from another is chosen
here per process, never by editing a shared file on disk, so concurrent jobs
on one node cannot overwrite each other's reward. Kept free of simulator and
torch imports so it is unit-testable.
"""
from __future__ import annotations

from typing import Callable

REWARDS: tuple[str, ...] = ('v1', 'v2')


def select_reward(name: str) -> Callable[[dict], float]:
    """The client-side reward (deepracer_gym.py computes reward in the client
    from info['reward_params'], so this fully determines it)."""
    if name == 'v1':
        from configs.reward_function_v1 import reward_function
    elif name == 'v2':
        from configs.reward_function import reward_function
    else:
        raise ValueError(f'reward must be one of {REWARDS}, got {name!r}')
    return reward_function
```

- [ ] **Step 5: Run the tests and confirm they pass**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_run_config.py -v`
Expected: 3 passed.

- [ ] **Step 6: Commit**

```bash
git add deepracer/configs/reward_function_v1.py deepracer/src/run_config.py tests/test_run_config.py
git commit -m "feat(run): select the reward per process instead of swapping configs on disk"
```

---

### Task 2: Repeated-frame stacking, with DeepRacer's FrameStack on StackBuffer

**Files:**
- Modify: `deepracer/src/framestack.py`
- Modify: `deepracer/src/transforms.py:24-34` (constants) and `:272-330` (`FrameStack`)
- Test: `tests/test_stack_modes.py`

**Interfaces:**
- Produces: `StackBuffer(per_frame_dim, num_frames, shuffle=False, rng=None, mode=None)`, where `mode` ∈ `STACK_MODES = ('ordered', 'shuffled', 'repeated')`. `mode=None` means `'shuffled' if shuffle else 'ordered'`, so every existing caller is unchanged. `StackBuffer.mode: str`.
- Produces: `src.transforms.STACK_MODE: str` (from `DR_STACK_MODE`, default `'ordered'`) and `FrameStack(num_frames=NUM_FRAMES, mode=STACK_MODE)`. It accepts `'ordered'` and `'repeated'` only.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_stack_modes.py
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
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_stack_modes.py -v`
Expected: FAIL. `StackBuffer` doesn't accept `mode`, and `FrameStack` doesn't accept `mode`.

- [ ] **Step 3: Add `mode` to `StackBuffer`**

In `deepracer/src/framestack.py`, replace the module docstring's second paragraph and the `__init__`/`_stacked` methods with:

```python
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
```

and

```python
    def _stacked(self) -> np.ndarray:
        frames = list(self._frames)
        if self.mode == 'repeated':
            frames = [frames[-1]] * self.num_frames
        elif self.mode == 'shuffled':
            order = self.rng.permutation(len(frames))
            frames = [frames[i] for i in order]
        return np.concatenate(frames).astype(np.float32)
```

Leave `stacked_dim`, `_check`, `reset` and `step` as they are.

- [ ] **Step 4: Rebuild `FrameStack` on `StackBuffer`**

In `deepracer/src/transforms.py`, after the `NUM_FRAMES` assert (line 34), add:

```python
# Revision 8: 'ordered' (default, the archived behaviour) or 'repeated' (the
# capacity control of cell E). Read at import time, like DR_NUM_FRAMES.
STACK_MODE: str = os.environ.get('DR_STACK_MODE', 'ordered')
```

Add `from src.framestack import StackBuffer` to the imports, and replace the whole `FrameStack` class with:

```python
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
```

`STACKED_OBS_FLATTEN_SHAPE` is computed from `NUM_FRAMES`, so `FrameStack(num_frames=k).stacked_dim` is only correct when `k == NUM_FRAMES`. That was already true before this change, and `run.py` always uses the default. The golden test compares arrays, not `stacked_dim`, for `k != NUM_FRAMES`.

- [ ] **Step 5: Run the tests and confirm they pass**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_stack_modes.py tests/test_framestack.py -v`
Expected: all pass. The existing `test_framestack.py` must be unchanged and green.

- [ ] **Step 6: Commit**

```bash
git add deepracer/src/framestack.py deepracer/src/transforms.py tests/test_stack_modes.py
git commit -m "feat(stack): repeated-frame capacity control; FrameStack shares StackBuffer"
```

---

### Task 3: The dones rule and the resume guard as pure functions

**Files:**
- Modify: `deepracer/src/run_config.py`
- Test: `tests/test_run_config.py` (append)

**Interfaces:**
- Consumes: `src.ppo_core.compute_gae(rewards, values, dones, last_value, last_done, gamma, gae_lambda)`.
- Produces: `done_after_reset(fix_dones: bool) -> float`; `CELL_CONFIG_KEYS: tuple[str, ...]`; `check_resume_compat(saved: dict, current: dict) -> None`, which raises `RuntimeError` naming every mismatched key.

- [ ] **Step 1: Append the failing tests**

```python
# tests/test_run_config.py (append)
import torch

from src.ppo_core import compute_gae

# Finding I3's fixture: flat critic V=5, rewards 1, 1, -1 (terminal at t=2),
# then a new episode 1, 1, 1; bootstrap value 5, rollout ends mid-episode.
_REWARDS = torch.tensor([1., 1., -1., 1., 1., 1.])
_VALUES = torch.full((6,), 5.0)


def _terminal_adv_and_return(fix_dones):
    from src.run_config import done_after_reset
    # done_buf[t] is next_done at the top of step t; step 3 is the first
    # observation of the new episode.
    dones = torch.tensor([0., 0., 0., done_after_reset(fix_dones), 0., 0.])
    adv, ret = compute_gae(_REWARDS, _VALUES, dones, last_value=torch.tensor(5.0),
                           last_done=torch.tensor(0.0), gamma=0.99, gae_lambda=0.95)
    return adv[2].item(), ret[2].item()


def test_fixed_dones_give_the_correct_terminal_advantage():
    adv, ret = _terminal_adv_and_return(fix_dones=True)
    assert adv == pytest.approx(-6.0, abs=1e-4)
    assert ret == pytest.approx(-1.0, abs=1e-4)


def test_archived_dones_reproduce_finding_i3():
    # cells C/A/B/D/E/P must keep this exact behaviour
    adv, ret = _terminal_adv_and_return(fix_dones=False)
    assert adv == pytest.approx(1.4741, abs=1e-4)
    assert ret == pytest.approx(6.4741, abs=1e-4)


def _cfg(**over):
    base = dict(obs_dim=10, total_timesteps=700000, seed=0, reward='v1',
                stack_mode='ordered', num_frames=1, fix_dones=False)
    base.update(over)
    return base


def test_resume_accepts_an_identical_config():
    from src.run_config import check_resume_compat
    check_resume_compat(_cfg(), _cfg())


@pytest.mark.parametrize('key,value', [
    ('reward', 'v2'), ('stack_mode', 'repeated'), ('num_frames', 4),
    ('fix_dones', True), ('seed', 1), ('total_timesteps', 307200), ('obs_dim', 11),
])
def test_resume_refuses_any_cell_defining_change(key, value):
    from src.run_config import check_resume_compat
    with pytest.raises(RuntimeError, match=key):
        check_resume_compat(_cfg(), _cfg(**{key: value}))


def test_resume_refuses_a_pre_revision8_checkpoint():
    from src.run_config import check_resume_compat
    legacy = {'obs_dim': 10, 'total_timesteps': 700000, 'seed': 0}
    with pytest.raises(RuntimeError, match='predates Revision 8'):
        check_resume_compat(legacy, _cfg())
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_run_config.py -v`
Expected: the new tests FAIL with `ImportError: cannot import name 'done_after_reset'`.

- [ ] **Step 3: Implement (append to `src/run_config.py`)**

```python
# Every key that makes one confirmation cell different from another. A
# resumed session must match its checkpoint on all of them, or it would
# silently continue as a different cell.
CELL_CONFIG_KEYS: tuple[str, ...] = (
    'obs_dim', 'total_timesteps', 'seed', 'reward', 'stack_mode',
    'num_frames', 'fix_dones',
)
_MISSING = object()


def done_after_reset(fix_dones: bool) -> float:
    """
    The value of `next_done` for the first observation of a new episode.

    The archived run.py overwrote it with 0.0 after env.reset() (finding I3),
    so GAE bootstrapped the new episode's first value into every terminal
    transition, flipping the sign of the terminal advantage (-6.0 -> +1.47 on
    the I3 fixture). Cells C/A/B/D/E/P keep that behaviour for comparability
    with the archived runs. Cell F (`--fix-dones`) keeps 1.0, the value
    compute_gae's `1 - dones[t+1]` convention requires.
    """
    return 1.0 if fix_dones else 0.0


def check_resume_compat(saved: dict, current: dict) -> None:
    if any(k not in saved for k in CELL_CONFIG_KEYS if k not in ('obs_dim', 'total_timesteps')):
        raise RuntimeError(
            '--resume: checkpoint predates Revision 8 (no reward/stack_mode/'
            'num_frames/fix_dones/seed recorded); refusing to resume it as a '
            'Revision 8 cell.'
        )
    mismatches = [
        f'{k}: checkpoint={saved.get(k, _MISSING)!r} current={current[k]!r}'
        for k in CELL_CONFIG_KEYS if saved.get(k, _MISSING) != current[k]
    ]
    if mismatches:
        raise RuntimeError('--resume would change the cell: ' + '; '.join(mismatches))
```

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_run_config.py -v`
Expected: all pass (3 + 2 + 1 + 7 + 1 = 14).

- [ ] **Step 5: Commit**

```bash
git add deepracer/src/run_config.py tests/test_run_config.py
git commit -m "feat(run): dones-after-reset rule and cell-aware resume guard, pinned to finding I3"
```

---

### Task 4: Raw run records, and wiring everything into run.py

**Files:**
- Create: `deepracer/src/run_record.py`
- Modify: `deepracer/src/run.py`
- Test: `tests/test_run_record.py`, `tests/test_run_integration.py`

**Interfaces:**
- Consumes: `select_reward`, `done_after_reset`, `check_resume_compat`, `CELL_CONFIG_KEYS` (Tasks 1 and 3); `src.transforms.STACK_MODE`, `NUM_FRAMES` (Task 2).
- Produces:
  - `run_record.EPISODE_FIELDS: tuple[str, ...]`
  - `run_record.EpisodeLog(path: str | Path, resume_from_step: int | None)`, with `.append(**row)` and `.close()`
  - `run_record.config_hash(config: dict) -> str`, the first 16 hex characters of the SHA-256 of `json.dumps(config, sort_keys=True)`. **Plan 4's protocol hash must call this function.**
  - `run_record.start_session(path, config: dict, start_step: int) -> None`
  - `run_record.record_progress(path, global_step: int, sps: float, completed: bool = False) -> None`
  - `src.run.run(hparams, pretrained_path=None, resume=False, run_dir=None)` and new CLI flags `--seed INT --reward {v1,v2} --fix-dones --run-dir PATH`. With `run_dir`, the files are: `run_dir/checkpoints/ppo_agent_full.pt`, `run_dir/tb/`, `run_dir/episodes.csv`, `run_dir/manifest.json`, `run_dir/final_model.pt`.
  - run.py reads the gym port from `DR_GYM_PORT` when set, and the env-params path from `DR_CONFIGS_DIR` (default `configs`).

- [ ] **Step 1: Write the failing record tests**

```python
# tests/test_run_record.py
import csv
import json

import pytest

from src.run_record import (EPISODE_FIELDS, EpisodeLog, config_hash,
                            record_progress, start_session)


def _row(step):
    return dict(global_step=step, update=1, length=10, ret=1.5, progress=3.0,
                terminated=True, truncated=False, is_offtrack=True)


def _rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_episode_log_writes_a_header_and_rows(tmp_path):
    log = EpisodeLog(tmp_path / 'episodes.csv', resume_from_step=None)
    log.append(**_row(10)); log.append(**_row(20)); log.close()
    rows = _rows(tmp_path / 'episodes.csv')
    assert [int(r['global_step']) for r in rows] == [10, 20]
    assert tuple(rows[0].keys()) == EPISODE_FIELDS


def test_resume_drops_episodes_after_the_checkpoint(tmp_path):
    # steps after the last checkpoint are replayed on resume; keeping their
    # rows would double-count episodes in the final-window endpoint
    p = tmp_path / 'episodes.csv'
    log = EpisodeLog(p, resume_from_step=None)
    for s in (100, 200, 300):
        log.append(**_row(s))
    log.close()
    log = EpisodeLog(p, resume_from_step=250)
    log.append(**_row(260)); log.close()
    assert [int(r['global_step']) for r in _rows(p)] == [100, 200, 260]


def test_fresh_run_refuses_an_existing_log(tmp_path):
    p = tmp_path / 'episodes.csv'
    EpisodeLog(p, resume_from_step=None).close()
    with pytest.raises(FileExistsError):
        EpisodeLog(p, resume_from_step=None)


def test_config_hash_is_order_independent_and_sensitive():
    a = {'reward': 'v1', 'seed': 0}
    assert config_hash(a) == config_hash({'seed': 0, 'reward': 'v1'})
    assert config_hash(a) != config_hash({'reward': 'v2', 'seed': 0})
    assert len(config_hash(a)) == 16


def test_manifest_records_sessions_and_completion(tmp_path):
    m = tmp_path / 'manifest.json'
    cfg = {'reward': 'v1', 'seed': 0}
    start_session(m, cfg, start_step=0)
    record_progress(m, global_step=512, sps=20.0)
    start_session(m, cfg, start_step=512)
    record_progress(m, global_step=1024, sps=21.0, completed=True)
    d = json.loads(m.read_text())
    assert d['config'] == cfg and d['config_hash'] == config_hash(cfg)
    assert [s['start_step'] for s in d['sessions']] == [0, 512]
    assert d['sessions'][-1]['last_step'] == 1024 and d['completed'] is True


def test_manifest_refuses_a_different_config(tmp_path):
    m = tmp_path / 'manifest.json'
    start_session(m, {'reward': 'v1'}, start_step=0)
    with pytest.raises(RuntimeError, match='config_hash'):
        start_session(m, {'reward': 'v2'}, start_step=512)
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_run_record.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.run_record'`.

- [ ] **Step 3: Implement `src/run_record.py`**

```python
# deepracer/src/run_record.py
"""
Raw, analysis-facing records for one DeepRacer run (Revision 8 spec §7.5).

The analysis reads only these files, never TensorBoard:
  episodes.csv   one row per finished episode
  manifest.json  the cell config, its hash, and one entry per session
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import os
import platform
import socket
import subprocess
from pathlib import Path

EPISODE_FIELDS: tuple[str, ...] = (
    'global_step', 'update', 'length', 'ret', 'progress',
    'terminated', 'truncated', 'is_offtrack',
)


def config_hash(config: dict) -> str:
    """The cell identity used by the protocol (Plan 4 calls this too)."""
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]


class EpisodeLog:
    def __init__(self, path: str | Path, resume_from_step: int | None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if resume_from_step is None:
            if self.path.exists():
                raise FileExistsError(f'{self.path} exists; a fresh run needs an empty run dir')
            kept: list[dict] = []
        else:
            kept = []
            if self.path.exists():
                with open(self.path, newline='') as f:
                    kept = [r for r in csv.DictReader(f)
                            if int(r['global_step']) <= resume_from_step]
        self._f = open(self.path, 'w', newline='')
        self._w = csv.DictWriter(self._f, fieldnames=EPISODE_FIELDS)
        self._w.writeheader()
        for r in kept:
            self._w.writerow(r)
        self._f.flush()

    def append(self, **row) -> None:
        self._w.writerow({k: row[k] for k in EPISODE_FIELDS})
        self._f.flush()

    def close(self) -> None:
        self._f.close()


def _git_sha() -> str:
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return 'unknown'


def _cpu_model() -> str:
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def start_session(path: str | Path, config: dict, start_step: int) -> None:
    path = Path(path)
    h = config_hash(config)
    if path.exists():
        data = json.loads(path.read_text())
        if data['config_hash'] != h:
            raise RuntimeError(f"manifest config_hash {data['config_hash']} != current {h}")
    else:
        data = {'config': config, 'config_hash': h, 'sessions': [], 'completed': False}
    data['sessions'].append({
        'start_step': start_step, 'last_step': start_step, 'sps': None,
        'host': socket.gethostname(), 'cpu': _cpu_model(), 'git_sha': _git_sha(),
        'slurm_job': os.environ.get('SLURM_JOB_ID'),
        'started_at': datetime.datetime.now().isoformat(timespec='seconds'),
    })
    path.write_text(json.dumps(data, indent=2))


def record_progress(path: str | Path, global_step: int, sps: float, completed: bool = False) -> None:
    path = Path(path)
    data = json.loads(path.read_text())
    data['sessions'][-1].update(last_step=global_step, sps=sps)
    data['completed'] = bool(completed)
    path.write_text(json.dumps(data, indent=2))
```

- [ ] **Step 4: Run the record tests and confirm they pass**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_run_record.py -v`
Expected: 6 passed.

- [ ] **Step 5: Write the failing integration test (fake simulator)**

```python
# tests/test_run_integration.py
"""run.py end to end against a fake simulator: flags, records, resume guard."""
import csv
import json
import os
import signal

import gymnasium as gym
import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), '..', 'deepracer')


class FakeDeepRacer(gym.Env):
    """Episodes of 7 steps; per-frame obs has DeepRacer's flat dimension."""
    def __init__(self, per_frame_dim):
        self.observation_space = gym.spaces.Box(0, 1, (per_frame_dim,), np.float32)
        self.action_space = gym.spaces.Discrete(15)
        self._t = 0
        self._rng = np.random.default_rng(0)

    def _obs(self):
        return self._rng.random(self.observation_space.shape[0], dtype=np.float32)

    def reset(self, **kw):
        self._t = 0
        return self._obs(), {}

    def step(self, action):
        self._t += 1
        done = self._t >= 7
        info = {'reward_params': {'progress': 5.0 * self._t, 'is_offtrack': done}}
        if done:
            info['episode'] = {'r': 1.0, 'l': self._t, 't': 0.5}
        return self._obs(), 0.1, done, False, info

    def close(self):
        pass


@pytest.fixture
def run_module(monkeypatch):
    monkeypatch.chdir(ROOT)
    import src.run as run_mod
    from src.transforms import FrameStack
    per_frame = FrameStack()._per_frame_dim
    monkeypatch.setattr(run_mod, 'make_environment',
                        lambda name, seed=0, **kw: FakeDeepRacer(per_frame))
    return run_mod


SMALL = dict(num_steps=16, minibatch_size=8, num_epochs=1, total_timesteps=32,
             save_every=1, seed=3, reward='v1', fix_dones=False)


def test_run_dir_gets_episodes_manifest_and_checkpoint(run_module, tmp_path):
    run_module.run(dict(SMALL), run_dir=str(tmp_path))
    rows = list(csv.DictReader(open(tmp_path / 'episodes.csv')))
    assert len(rows) == 4 and rows[0]['length'] == '7'      # 32 steps / 7-step episodes
    m = json.loads((tmp_path / 'manifest.json').read_text())
    assert m['completed'] is True
    assert m['config']['reward'] == 'v1' and m['config']['seed'] == 3
    assert (tmp_path / 'checkpoints' / 'ppo_agent_full.pt').exists()
    assert (tmp_path / 'final_model.pt').exists()


def test_resume_as_a_different_cell_is_refused(run_module, tmp_path):
    run_module.run(dict(SMALL), run_dir=str(tmp_path))
    with pytest.raises(RuntimeError, match='reward'):
        run_module.run(dict(SMALL, reward='v2'), resume=True, run_dir=str(tmp_path))


def test_sigusr1_stops_cleanly_with_a_checkpoint(run_module, tmp_path, monkeypatch):
    # SLURM sends USR1 before walltime; run.py must save and stop, not die
    real_step = FakeDeepRacer.step
    calls = {'n': 0}

    def step_then_signal(self, action):
        calls['n'] += 1
        if calls['n'] == 3:
            os.kill(os.getpid(), signal.SIGUSR1)
        return real_step(self, action)

    monkeypatch.setattr(FakeDeepRacer, 'step', step_then_signal)
    run_module.run(dict(SMALL, total_timesteps=160), run_dir=str(tmp_path))
    m = json.loads((tmp_path / 'manifest.json').read_text())
    assert m['completed'] is False
    assert m['sessions'][-1]['last_step'] == 16             # stopped after update 1
    assert (tmp_path / 'checkpoints' / 'ppo_agent_full.pt').exists()
```

- [ ] **Step 6: Run it and confirm it fails**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_run_integration.py -v`
Expected: FAIL with `TypeError: run() got an unexpected keyword argument 'run_dir'`.

- [ ] **Step 7: Wire the pieces into `src/run.py`**

Make these edits:

1. Imports (after line 29):

```python
from src.run_config import check_resume_compat, done_after_reset, select_reward
from src.run_record import EpisodeLog, record_progress, start_session
from src.transforms import NUM_FRAMES, STACK_MODE
```

2. Replace `ENV_PARAMS_PATH` (line 33):

```python
ENV_PARAMS_PATH: str = os.path.join(os.environ.get('DR_CONFIGS_DIR', 'configs'),
                                    'environment_params.yaml')
```

3. Make `_recover_sim` take the env kwargs. Change the signature to `def _recover_sim(old_env, environment_name: str, env_kwargs: dict):` and its `make_environment` call to `env = make_environment(environment_name, **env_kwargs)`. Update all three call sites (lines 191, 261, 303) to pass `env_kwargs`.

4. Change the signature and path setup (lines 64-72):

```python
def run(hparams: dict = {}, pretrained_path: str = None, resume: bool = False,
        run_dir: str = None):
    with open(HYPER_PARAMS_PATH, 'r') as f:
        default_hparams = yaml.safe_load(f)
    final_hparams = default_hparams.copy()
    final_hparams.update(hparams)
    final_hparams.setdefault('reward', None)        # None = the package default (v2)
    final_hparams.setdefault('fix_dones', False)
    args = munchify(final_hparams)

    # run_dir (Revision 8): every output of this run under one directory, so
    # concurrent array tasks never share a path. Without it, legacy paths.
    if run_dir is not None:
        ckpt_dir = os.path.join(run_dir, 'checkpoints')
        tb_root = os.path.join(run_dir, 'tb')
        final_path = os.path.join(run_dir, 'final_model.pt')
    else:
        ckpt_dir = f'checkpoints/{args.experiment_name}'
        tb_root = 'runs'
        final_path = None
    full_ckpt_path = os.path.join(ckpt_dir, 'ppo_agent_full.pt')
```

and change `SummaryWriter(f"runs/{run_name}")` to `SummaryWriter(os.path.join(tb_root, run_name))`.

5. Replace `env = make_environment(args.environment)` (line 108) with:

```python
    env_kwargs = {}
    if args.reward is not None:
        env_kwargs['reward_function'] = select_reward(args.reward)
    if os.environ.get('DR_GYM_PORT'):
        env_kwargs['port'] = int(os.environ['DR_GYM_PORT'])
    env = make_environment(args.environment, seed=int(args.seed), **env_kwargs)
```

6. Replace the resume block's two `if` checks (lines 135-147) with the shared guard. Build the cell identity once, right after `n_actions = ...`:

```python
    cell_config = {
        'obs_dim': obs_dim, 'total_timesteps': int(args.total_timesteps),
        'seed': int(args.seed), 'reward': args.reward, 'stack_mode': STACK_MODE,
        'num_frames': NUM_FRAMES, 'fix_dones': bool(args.fix_dones),
    }
```

and inside `if resume_state is not None:` use `check_resume_compat(resume_state, cell_config)` before loading state dicts. The existing `obs_dim` and `total_timesteps` checks are now covered by `CELL_CONFIG_KEYS`, so remove them.

7. Before `try: observation, info = env.reset()`, open the records:

```python
    episode_log = None
    if run_dir is not None:
        manifest_config = dict(cell_config, **{k: args[k] for k in (
            'learning_rate', 'ent_coef', 'gamma', 'gae_lambda', 'clip_coef',
            'num_steps', 'num_epochs', 'minibatch_size', 'vf_coef',
            'max_grad_norm', 'anneal_lr')})
        episode_log = EpisodeLog(os.path.join(run_dir, 'episodes.csv'),
                                 resume_from_step=global_step if resume_state is not None else None)
        start_session(os.path.join(run_dir, 'manifest.json'), manifest_config,
                      start_step=global_step)
```

8. Register SIGUSR1 next to SIGINT: `signal.signal(signal.SIGUSR1, _on_sigint)`. Change the handler's log text to `'Stop signal ({signum}) — finishing current update, ...'`. Keep the previous handlers (`prev_int = signal.getsignal(signal.SIGINT)`, and the same for SIGUSR1) and restore both just before `run()` returns, so a caller, including pytest, gets its own handlers back.

9. `_save_full_checkpoint` adds `**{k: cell_config[k] for k in ('reward', 'stack_mode', 'num_frames', 'fix_dones')}` to the saved dict. It already has `seed`, `obs_dim` and `total_timesteps`.

10. In the episode-end branch, after the `writer.add_scalar` calls, add:

```python
                if episode_log is not None:
                    episode_log.append(
                        global_step=global_step, update=update, length=int(ep_len),
                        ret=float(ep_ret), progress=float(ep_prog),
                        terminated=bool(terminated), truncated=bool(truncated),
                        is_offtrack=bool(info['reward_params'].get('is_offtrack', False)),
                    )
```

and replace `next_done = tensor(0.0)` (line 305) with:

```python
                next_done = tensor(done_after_reset(bool(args.fix_dones)))
```

11. After each full-checkpoint save (the `update % save_every` block), and in the stop block, record progress:

```python
            if run_dir is not None:
                record_progress(os.path.join(run_dir, 'manifest.json'), global_step, sps,
                                completed=(update == num_updates and not stop_requested['flag']))
```

In the stop block, call `record_progress(..., completed=False)` after `_save_full_checkpoint()`.

12. Final save (lines 355-358): when `final_path` is set, `torch.save(agent, final_path)`. Otherwise keep the legacy `models/{agent.name}.pt`. Skip the final save entirely when the loop was stopped by a signal. Close `episode_log` before returning.

13. CLI (lines 366-383): add

```python
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--reward', choices=['v1', 'v2'], default=None)
    parser.add_argument('--fix-dones', action='store_true',
                        help='cell F: keep done=1 on the first obs of a new episode (finding I3)')
    parser.add_argument('--run-dir', type=str, default=None)
```

and

```python
    if cli.seed is not None: overrides['seed'] = cli.seed
    if cli.reward:           overrides['reward'] = cli.reward
    if cli.fix_dones:        overrides['fix_dones'] = True
    run(overrides, pretrained_path=cli.pretrained, resume=cli.resume, run_dir=cli.run_dir)
```

- [ ] **Step 8: Run the integration and full fast suite**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_run_integration.py -v` and then `~/miniconda3/envs/deepracer/bin/python -m pytest -q -m "not slow" tests`
Expected: 3 passed, then the full suite green. If the integration file takes longer than 30 s, mark its tests `@pytest.mark.slow` and note that in the commit message.

- [ ] **Step 9: Commit**

```bash
git add deepracer/src/run_record.py deepracer/src/run.py tests/test_run_record.py tests/test_run_integration.py
git commit -m "feat(run): per-run flags, raw episode/manifest records, SIGUSR1 checkpoint-and-stop"
```

---

### Task 5: Per-job identity and ports

**Files:**
- Create: `pace/jobenv.py`
- Test: `tests/test_pace_jobenv.py`

**Interfaces:**
- Produces: `job_key(environ: Mapping[str, str]) -> str`; `allocate_ports(environ, is_free=port_free) -> tuple[int, int, int]` giving (gym, gazebo, ros); `instance_name(key: str) -> str`. The CLI `python pace/jobenv.py` prints `export DR_INSTANCE=... DR_GYM_PORT=... DR_GAZEBO_PORT=... DR_ROS_PORT=...`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_pace_jobenv.py
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    'jobenv', Path(__file__).resolve().parents[1] / 'pace' / 'jobenv.py')
jobenv = importlib.util.module_from_spec(spec); spec.loader.exec_module(jobenv)


def _array_env(task, job='4412007'):
    return {'SLURM_ARRAY_JOB_ID': job, 'SLURM_ARRAY_TASK_ID': str(task),
            'SLURM_JOB_ID': str(int(job) + task + 1)}


def test_all_35_array_tasks_get_disjoint_ports():
    ports = [p for t in range(35) for p in jobenv.allocate_ports(_array_env(t), is_free=lambda p: True)]
    assert len(ports) == len(set(ports)) == 105
    assert all(1024 < p < 65536 for p in ports)


def test_busy_ports_are_skipped():
    busy = set(jobenv.allocate_ports(_array_env(0), is_free=lambda p: True))
    got = jobenv.allocate_ports(_array_env(0), is_free=lambda p: p not in busy)
    assert not busy & set(got)


def test_instance_names_are_unique_and_apptainer_safe():
    names = {jobenv.instance_name(jobenv.job_key(_array_env(t))) for t in range(35)}
    assert len(names) == 35
    assert all(n.replace('_', '').isalnum() for n in names)


def test_non_slurm_key_falls_back_to_the_process():
    assert jobenv.job_key({}).startswith('local')
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_pace_jobenv.py -v`
Expected: FAIL with `FileNotFoundError` (no `pace/jobenv.py`).

- [ ] **Step 3: Implement**

```python
# pace/jobenv.py
"""
Per-job simulator identity on a shared ICE node (Revision 8 spec §7.2).

The simulator harness derives every port from hash($USER) and names every
Apptainer instance `deepracer`, so two jobs from one account on one node
collide. Array tasks get a deterministic, disjoint port triple (base from the
array job id, offset by task id). A bind probe then steps past any port some
other process already holds. Two unrelated jobs probing in the same instant
can still race; the per-array layout makes that the only case.

    eval "$(python pace/jobenv.py)"
"""
from __future__ import annotations

import os
import re
import socket
import sys
from typing import Callable, Mapping

BASE, SLOTS, SLOT_WIDTH, SPAN = 20000, 300, 128, 3   # 20000 + 300*128 < 60000


def job_key(environ: Mapping[str, str]) -> str:
    if environ.get('SLURM_ARRAY_JOB_ID') and environ.get('SLURM_ARRAY_TASK_ID'):
        return f"{environ['SLURM_ARRAY_JOB_ID']}_{environ['SLURM_ARRAY_TASK_ID']}"
    if environ.get('SLURM_JOB_ID'):
        return environ['SLURM_JOB_ID']
    return f'local{os.getpid()}'


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(('127.0.0.1', port))
            return True
        except OSError:
            return False


def allocate_ports(environ: Mapping[str, str],
                   is_free: Callable[[int], bool] = port_free) -> tuple[int, int, int]:
    if environ.get('SLURM_ARRAY_JOB_ID') and environ.get('SLURM_ARRAY_TASK_ID'):
        slot = int(environ['SLURM_ARRAY_JOB_ID']) % SLOTS
        start = BASE + slot * SLOT_WIDTH + int(environ['SLURM_ARRAY_TASK_ID']) * SPAN
    else:
        seed = int(environ.get('SLURM_JOB_ID', os.getpid()))
        start = BASE + (seed % SLOTS) * SLOT_WIDTH + 120      # clear of array offsets 0..119
    for offset in range(0, 3000, SPAN):
        triple = tuple(start + offset + i for i in range(SPAN))
        if all(is_free(p) for p in triple):
            return triple
    raise RuntimeError(f'no free port triple near {start}')


def instance_name(key: str) -> str:
    return 'deepracer_' + re.sub(r'[^A-Za-z0-9]', '_', key)


if __name__ == '__main__':
    key = job_key(os.environ)
    gym, gazebo, ros = allocate_ports(os.environ)
    sys.stdout.write(
        f'export DR_INSTANCE={instance_name(key)} DR_GYM_PORT={gym} '
        f'DR_GAZEBO_PORT={gazebo} DR_ROS_PORT={ros}\n'
    )
```

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_pace_jobenv.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add pace/jobenv.py tests/test_pace_jobenv.py
git commit -m "feat(pace): per-job Apptainer instance name and disjoint port triple"
```

---

### Task 6: Simulator scripts honour the per-job environment

**Files:**
- Modify: `deepracer/scripts/start_deepracer.sh`
- Modify: `deepracer/scripts/stop_deepracer.sh`
- Create: `pace/build_sif.sh`
- Test: `tests/test_sim_scripts.py`

**Interfaces:**
- Consumes: `DR_INSTANCE DR_GYM_PORT DR_GAZEBO_PORT DR_ROS_PORT DR_CONFIGS_DIR DR_SIF DR_SIM_CPUS DR_SIM_MEM` (all optional; when unset, behaviour is unchanged).

- [ ] **Step 1: Write the failing tests (stub `apptainer` and `docker` on PATH)**

```python
# tests/test_sim_scripts.py
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'deepracer'


def _stub(tmp_path, name):
    log = tmp_path / f'{name}.log'
    stub = tmp_path / 'bin' / name
    stub.parent.mkdir(exist_ok=True)
    stub.write_text(f'#!/bin/bash\necho "$@" >> {log}\n')
    stub.chmod(0o755)
    return log


def _env(tmp_path, **extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith('DR_')}
    # hide any real docker/apptainer behind the stubs
    env['PATH'] = f"{tmp_path / 'bin'}:/usr/bin:/bin"
    env.update(extra)
    return env


def test_apptainer_start_uses_the_job_identity_and_skips_the_build(tmp_path):
    log = _stub(tmp_path, 'apptainer')
    sif = tmp_path / 'deepracer.sif'; sif.write_text('x')
    cfg = tmp_path / 'cfg'; cfg.mkdir()
    env = _env(tmp_path, DR_INSTANCE='deepracer_4412007_3', DR_GYM_PORT='20009',
               DR_GAZEBO_PORT='20010', DR_ROS_PORT='20011', DR_CONFIGS_DIR=str(cfg),
               DR_SIF=str(sif), DR_SIM_CPUS='4', DR_SIM_MEM='8g')
    subprocess.run(['bash', 'scripts/start_deepracer.sh'], cwd=ROOT, env=env, check=True,
                   capture_output=True)
    calls = log.read_text()
    assert 'pull' not in calls and 'build' not in calls
    run = [l for l in calls.splitlines() if l.startswith('instance run')][0]
    assert 'deepracer_4412007_3' in run and str(sif) in run
    assert f'--bind {cfg}:/configs' in run
    assert 'GYM_PORT=20009' in run and 'localhost:20010' in run and 'localhost:20011' in run
    assert '--cpus=4' in run and '--memory=8g' in run


def test_apptainer_stop_targets_the_job_instance(tmp_path):
    log = _stub(tmp_path, 'apptainer')
    env = _env(tmp_path, DR_INSTANCE='deepracer_4412007_3')
    subprocess.run(['bash', 'scripts/stop_deepracer.sh'], cwd=ROOT, env=env, check=True,
                   capture_output=True)
    assert 'instance stop deepracer_4412007_3' in log.read_text()


def test_docker_start_maps_the_job_port_and_configs(tmp_path):
    log = _stub(tmp_path, 'docker')
    cfg = tmp_path / 'cfg'; cfg.mkdir()
    env = _env(tmp_path, DR_INSTANCE='dr_smoke', DR_GYM_PORT='20009', DR_CONFIGS_DIR=str(cfg))
    subprocess.run(['bash', 'scripts/start_deepracer.sh'], cwd=ROOT, env=env, check=True,
                   capture_output=True)
    run = [l for l in log.read_text().splitlines() if l.startswith('run ')][0]
    assert '--name=dr_smoke' in run and '-p 20009:8888' in run
    assert f'{os.path.realpath(cfg)}:/configs:ro' in run     # macOS: /var -> /private/var
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_sim_scripts.py -v`
Expected: FAIL. The start script pulls and builds, and uses the instance name `deepracer`.

- [ ] **Step 3: Edit `start_deepracer.sh`**

- After the `while getopts` loop, make the defaults honour the job environment:
  `cpus="${cpus:-${DR_SIM_CPUS:-3}}"` and `memory="${memory:-${DR_SIM_MEM:-6g}}"`. Replace the existing `if [ -z "$cpus" ] ...` block with those two lines plus its echo.
- `configs="${DR_CONFIGS_DIR:-configs}"` (replaces `configs=configs`). Keep `mkdir -p "$configs"`.
- `export container="${DR_INSTANCE:-deepracer}"`.
- In the Apptainer branch, replace the pull/build and port lines with:

```bash
    SIF="${DR_SIF:-$SCRATCH_DIR/$image.sif}"
    if [ -f "$SIF" ]; then
        echo "Using existing image $SIF (build once with pace/build_sif.sh)."
    else
        echo "Building deepracer Apptainer container."
        apptainer pull deepracer_base.sif docker://"$base"
        yes no | apptainer build --ignore-fakeroot-command "$SIF" deepracer.def
    fi

    GYM_PORT="${DR_GYM_PORT:-$(string_to_port "$USER")}"
    GAZEBO_PORT="${DR_GAZEBO_PORT:-$(string_to_port "GAZEBO_$USER")}"
    ROS_PORT="${DR_ROS_PORT:-$(string_to_port "ROS_$USER")}"
    GAZEBO_MASTER_URI="http://localhost:$GAZEBO_PORT"
    ROS_MASTER_URI="http://localhost:$ROS_PORT"
    echo "Using ports gym=$GYM_PORT gazebo=$GAZEBO_PORT ros=$ROS_PORT."
```

  In the `apptainer instance run` call, use `--bind "$configs":/configs` and `"$SIF" "$container"` (the SIF path replaces `"$SCRATCH_DIR"/"$image".sif`). The overlay path stays `/tmp/"$container"_overlay`, which is now per job.
- In the Docker branch: `-v "$(cd "$configs" && pwd)":/configs:ro`, `-p "${DR_GYM_PORT:-8888}":8888`, and `--name="$container"`.

- [ ] **Step 4: Edit `stop_deepracer.sh`**

`export container="${DR_INSTANCE:-deepracer}"`, and `my_port="${DR_GYM_PORT:-$(string_to_port "$USER")}"` in the Apptainer branch (the Docker branch keeps `${DR_GYM_PORT:-8888}`).

- [ ] **Step 5: Create `pace/build_sif.sh`**

```bash
#!/bin/bash
# One-time Apptainer image build on ICE (Revision 8, plan 1). Array tasks must
# never build concurrently; start_deepracer.sh skips the build when DR_SIF exists.
#   DR_SIF=$HOME/scratch/deepracer.sif bash pace/build_sif.sh
set -euo pipefail
cd "$(dirname "$0")/../deepracer"
SIF="${DR_SIF:?set DR_SIF to the image path, e.g. \$HOME/scratch/deepracer.sif}"
apptainer pull --force deepracer_base.sif docker://uzairakbar/deepracer:v0
yes no | apptainer build --ignore-fakeroot-command "$SIF" deepracer.def
echo "Built $SIF"
```

- [ ] **Step 6: Run the tests and confirm they pass**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_sim_scripts.py -v`
Expected: 3 passed. Both scripts end with `sleep 2`, so each test takes about 2 s.

- [ ] **Step 7: Commit**

```bash
git add deepracer/scripts/start_deepracer.sh deepracer/scripts/stop_deepracer.sh pace/build_sif.sh tests/test_sim_scripts.py
git commit -m "feat(sim): per-job instance, ports, configs and prebuilt image in the launch scripts"
```

---

### Task 7: Per-job configs, forced to a time trial

**Files:**
- Create: `pace/prepare_configs.py`
- Test: `tests/test_prepare_configs.py`

**Interfaces:**
- Produces: `prepare_configs(src: Path, dest: Path, world: str) -> Path` and the CLI `python pace/prepare_configs.py --dest DIR --world NAME` (the source defaults to `deepracer/configs`).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_prepare_configs.py
import importlib.util
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('prep', ROOT / 'pace' / 'prepare_configs.py')
prep = importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)


def test_committed_config_is_not_a_time_trial():
    # why this module exists: the repo's file resolves to head-to-bot
    from src.utils import get_race_type
    assert get_race_type(str(ROOT / 'deepracer/configs/environment_params.yaml')) == 'head_to_bot'


def test_prepared_config_is_a_time_trial_on_the_requested_world(tmp_path):
    from src.utils import get_race_type
    dest = prep.prepare_configs(ROOT / 'deepracer/configs', tmp_path / 'cfg', 'reInvent2019_wide')
    params = dest / 'environment_params.yaml'
    assert get_race_type(str(params)) == 'time_trial'
    assert yaml.safe_load(params.read_text())['WORLD_NAME'] == 'reInvent2019_wide'


def test_prepared_config_keeps_the_rest_of_configs(tmp_path):
    dest = prep.prepare_configs(ROOT / 'deepracer/configs', tmp_path / 'cfg', 'reInvent2019_wide')
    assert (dest / 'agent_params.json').read_bytes() == \
        (ROOT / 'deepracer/configs/agent_params.json').read_bytes()
    assert not (dest / '__pycache__').exists()


def test_prepare_is_idempotent_on_resume(tmp_path):
    a = prep.prepare_configs(ROOT / 'deepracer/configs', tmp_path / 'cfg', 'reInvent2019_wide')
    b = prep.prepare_configs(ROOT / 'deepracer/configs', tmp_path / 'cfg', 'reInvent2019_wide')
    assert a == b
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_prepare_configs.py -v`
Expected: the first test PASSES (it documents the defect). The others FAIL with `FileNotFoundError`.

- [ ] **Step 3: Implement**

```python
# pace/prepare_configs.py
"""
A per-job copy of deepracer/configs, forced to a time trial on one world
(Revision 8, plan 1).

The simulator reads configs/ through a bind mount, so every job gets its own
copy, and nothing a job does can change another job's race. The committed
environment_params.yaml resolves to head_to_bot (3 bot cars), left over from
Part II, so the race-type fields are forced here rather than trusted.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
TIME_TRIAL = {'NUMBER_OF_BOT_CARS': '0', 'NUMBER_OF_OBSTACLES': '0',
              'IS_OBSTACLE_BOT_CAR': 'false'}


def prepare_configs(src: Path, dest: Path, world: str) -> Path:
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns('__pycache__', '.*'))
    params_path = dest / 'environment_params.yaml'
    params = yaml.safe_load(params_path.read_text())
    params.update(TIME_TRIAL, WORLD_NAME=world)
    params_path.write_text(yaml.safe_dump(params, default_flow_style=False))
    return dest


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--src', default=str(REPO / 'deepracer' / 'configs'))
    p.add_argument('--dest', required=True)
    p.add_argument('--world', required=True)
    a = p.parse_args()
    print(prepare_configs(Path(a.src), Path(a.dest), a.world))
```

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_prepare_configs.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add pace/prepare_configs.py tests/test_prepare_configs.py
git commit -m "feat(pace): per-job configs forced to a time trial (committed file resolves to head_to_bot)"
```

---

### Task 8: The 35-run manifest and the SLURM array

**Files:**
- Create: `pace/cells.yaml`, `pace/manifest.py`, `pace/runs.csv` (generated, committed)
- Create: `pace/run_cell.sh`, `pace/array.sbatch`, `pace/submit.sh`
- Test: `tests/test_pace_manifest.py`

**Interfaces:**
- Consumes: `pace/jobenv.py`, `pace/prepare_configs.py`, and the run.py flags from Task 4.
- Produces: `build_manifest(path) -> list[dict]` with keys `index cell seed reward num_frames stack_mode fix_dones budget world`; `python pace/manifest.py --index N` prints shell `export`s; `python pace/manifest.py --write pace/runs.csv`.

- [ ] **Step 1: Write `pace/cells.yaml`**

```yaml
# Revision 8 spec §6. Order matters: SLURM runs low indices first, so the two
# gates (C, P) resolve before the comparison cells finish.
budget: 700000
world: reInvent2019_wide
seeds: [0, 1, 2, 3, 4]
cells:
  C: {reward: v1, num_frames: 1, stack_mode: ordered,  fix_dones: false}
  P: {reward: v2, num_frames: 4, stack_mode: ordered,  fix_dones: false}
  A: {reward: v1, num_frames: 4, stack_mode: ordered,  fix_dones: false}
  D: {reward: v1, num_frames: 2, stack_mode: ordered,  fix_dones: false}
  E: {reward: v1, num_frames: 4, stack_mode: repeated, fix_dones: false}
  B: {reward: v2, num_frames: 1, stack_mode: ordered,  fix_dones: false}
  F: {reward: v1, num_frames: 1, stack_mode: ordered,  fix_dones: true}
```

- [ ] **Step 2: Write the failing tests**

```python
# tests/test_pace_manifest.py
import importlib.util
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('manifest', ROOT / 'pace' / 'manifest.py')
manifest = importlib.util.module_from_spec(spec); spec.loader.exec_module(manifest)
ROWS = manifest.build_manifest(ROOT / 'pace' / 'cells.yaml')

SPEC_CELLS = {  # Revision 8 spec §6 table, copied by hand
    'C': ('v1', 1, 'ordered', False), 'P': ('v2', 4, 'ordered', False),
    'A': ('v1', 4, 'ordered', False), 'D': ('v1', 2, 'ordered', False),
    'E': ('v1', 4, 'repeated', False), 'B': ('v2', 1, 'ordered', False),
    'F': ('v1', 1, 'ordered', True),
}


def test_thirty_five_unique_runs_matching_the_spec():
    assert len(ROWS) == 35
    assert len({(r['cell'], r['seed']) for r in ROWS}) == 35
    for r in ROWS:
        assert (r['reward'], r['num_frames'], r['stack_mode'], r['fix_dones']) == SPEC_CELLS[r['cell']]
        assert r['budget'] == 700000 and r['world'] == 'reInvent2019_wide'
        assert r['seed'] in range(5)


def test_indices_are_dense_and_gates_come_first():
    assert [r['index'] for r in ROWS] == list(range(35))
    assert {r['cell'] for r in ROWS[:10]} == {'C', 'P'}


def test_committed_runs_csv_matches_the_manifest():
    out = subprocess.run([sys.executable, str(ROOT / 'pace/manifest.py'), '--print-csv'],
                         capture_output=True, text=True, check=True).stdout
    assert out == (ROOT / 'pace/runs.csv').read_text()


def test_index_exports_are_shell_ready():
    out = subprocess.run([sys.executable, str(ROOT / 'pace/manifest.py'), '--index', '34'],
                         capture_output=True, text=True, check=True).stdout
    assert out.strip() == ('export CELL=F SEED=4 REWARD=v1 NUM_FRAMES=1 STACK_MODE=ordered '
                           'FIX_DONES=true BUDGET=700000 WORLD=reInvent2019_wide')


def test_held_hyperparameters_are_the_spec_values():
    hp = yaml.safe_load((ROOT / 'deepracer/configs/hyper_params.yaml').read_text())
    assert (hp['learning_rate'], hp['ent_coef'], hp['gamma'], hp['gae_lambda'],
            hp['clip_coef'], hp['num_steps'], hp['num_epochs'], hp['minibatch_size'],
            hp['anneal_lr']) == (1.0e-4, 0.015, 0.99, 0.95, 0.2, 512, 4, 128, True)
```

- [ ] **Step 3: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_pace_manifest.py -v`
Expected: FAIL with `FileNotFoundError` (no `pace/manifest.py`). The hyperparameter test passes already.

- [ ] **Step 4: Implement `pace/manifest.py`**

```python
# pace/manifest.py
"""Array index -> (cell, seed) for the Revision 8 DeepRacer runs (spec §6)."""
from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
FIELDS = ('index', 'cell', 'seed', 'reward', 'num_frames', 'stack_mode',
          'fix_dones', 'budget', 'world')


def build_manifest(path: str | Path = HERE / 'cells.yaml') -> list[dict]:
    spec = yaml.safe_load(Path(path).read_text())
    rows = []
    for cell, cfg in spec['cells'].items():           # yaml order = run order
        for seed in spec['seeds']:
            rows.append(dict(index=len(rows), cell=cell, seed=seed,
                             reward=cfg['reward'], num_frames=cfg['num_frames'],
                             stack_mode=cfg['stack_mode'], fix_dones=cfg['fix_dones'],
                             budget=spec['budget'], world=spec['world']))
    return rows


def _csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=FIELDS, lineterminator='\n')
    w.writeheader(); w.writerows(rows)
    return buf.getvalue()


def _exports(r: dict) -> str:
    return (f"export CELL={r['cell']} SEED={r['seed']} REWARD={r['reward']} "
            f"NUM_FRAMES={r['num_frames']} STACK_MODE={r['stack_mode']} "
            f"FIX_DONES={str(r['fix_dones']).lower()} BUDGET={r['budget']} WORLD={r['world']}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--index', type=int)
    g.add_argument('--write')
    g.add_argument('--print-csv', action='store_true')
    a = p.parse_args()
    rows = build_manifest()
    if a.index is not None:
        print(_exports(rows[a.index]))
    elif a.write:
        Path(a.write).write_text(_csv(rows))
    else:
        sys.stdout.write(_csv(rows))
```

Then generate the committed list:

```bash
~/miniconda3/envs/deepracer/bin/python pace/manifest.py --write pace/runs.csv
```

- [ ] **Step 5: Write `pace/run_cell.sh`**

```bash
#!/bin/bash
# One Revision 8 DeepRacer run: array index -> (cell, seed) -> isolated sim ->
# train, resuming when this run's checkpoint exists. On SIGUSR1 (sent by SLURM
# before walltime) the trainer checkpoints and stops, and the task requeues.
#   PY=/path/to/deepracer/bin/python bash pace/run_cell.sh INDEX
# Overrides for the probe: STEPS (budget), RUN_TAG (subdirectory).
set -euo pipefail
INDEX="${1:?usage: run_cell.sh INDEX}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:?set PY to the deepracer env python}"
cd "$REPO/deepracer"

eval "$("$PY" ../pace/manifest.py --index "$INDEX")"
STEPS="${STEPS:-$BUDGET}"
RUN_ROOT="${DR_RUN_ROOT:-$HOME/scratch/deepracer-rev8}"
RUN_DIR="$RUN_ROOT/${RUN_TAG:-cells}/${CELL}_seed${SEED}"
mkdir -p "$RUN_DIR"

eval "$("$PY" ../pace/jobenv.py)"
export DR_CONFIGS_DIR="$RUN_DIR/configs"
"$PY" ../pace/prepare_configs.py --dest "$DR_CONFIGS_DIR" --world "$WORLD" >/dev/null
export DR_NUM_FRAMES="$NUM_FRAMES" DR_STACK_MODE="$STACK_MODE"
export PYTHONPATH="packages${PYTHONPATH:+:$PYTHONPATH}"

cleanup() { bash scripts/stop_deepracer.sh >/dev/null 2>&1 || true; }
trap cleanup EXIT
bash scripts/start_deepracer.sh -C "${DR_SIM_CPUS:-4}" -M "${DR_SIM_MEM:-8g}" -W "$WORLD"

ARGS=(--experiment "rev8_${CELL}_seed${SEED}" --steps "$STEPS" --seed "$SEED"
      --reward "$REWARD" --run-dir "$RUN_DIR")
[ "$FIX_DONES" = "true" ] && ARGS+=(--fix-dones)
[ -f "$RUN_DIR/checkpoints/ppo_agent_full.pt" ] && ARGS+=(--resume)

echo "=== index=$INDEX cell=$CELL seed=$SEED reward=$REWARD frames=$NUM_FRAMES stack=$STACK_MODE fix_dones=$FIX_DONES steps=$STEPS"
echo "=== run_dir=$RUN_DIR instance=$DR_INSTANCE ports=$DR_GYM_PORT/$DR_GAZEBO_PORT/$DR_ROS_PORT"

"$PY" -m src.run "${ARGS[@]}" &
TRAIN_PID=$!
REQUEUE=0
on_usr1() { REQUEUE=1; kill -USR1 "$TRAIN_PID" 2>/dev/null || true; }
trap on_usr1 USR1
while kill -0 "$TRAIN_PID" 2>/dev/null; do wait "$TRAIN_PID" || true; done

COMPLETED=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['completed'])" "$RUN_DIR/manifest.json")
if [ "$COMPLETED" = "True" ]; then
    echo "=== completed"
elif [ "$REQUEUE" = "1" ] && [ -n "${SLURM_JOB_ID:-}" ]; then
    echo "=== walltime: checkpointed, requeueing"
    scontrol requeue "${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}"
else
    echo "=== training exited without completing and without a walltime signal"
    exit 1
fi
```

- [ ] **Step 6: Write `pace/array.sbatch` and `pace/submit.sh`**

```bash
#!/bin/bash
#SBATCH --job-name=dr-rev8
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/rev8-%A_%a.out
# --time and --array are passed by pace/submit.sh (walltime from the probe).
# CPU-only: no --gres, so ICE's GPU caps do not apply.
set -euo pipefail
exec bash pace/run_cell.sh "$SLURM_ARRAY_TASK_ID"
```

```bash
#!/bin/bash
# Submit the Revision 8 array from the repo root on ICE.
#   PY=... DR_SIF=... bash pace/submit.sh WALLTIME [MAX_CONCURRENT] [INDICES]
# e.g. bash pace/submit.sh 08:00:00 8 0-34
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PY:?set PY}" "${DR_SIF:?set DR_SIF}"
mkdir -p logs
sbatch --time="${1:?walltime}" --array="${3:-0-34}%${2:-8}" --export=ALL pace/array.sbatch
```

With `exec` in the sbatch script, the batch shell *becomes* `run_cell.sh`, so SLURM's `B:USR1` reaches `run_cell.sh`'s trap directly.

- [ ] **Step 7: Run the tests and a syntax check**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_pace_manifest.py -v && bash -n pace/run_cell.sh pace/array.sbatch pace/submit.sh`
Expected: 5 passed, with no syntax errors.

- [ ] **Step 8: Commit**

```bash
chmod +x pace/*.sh
git add pace/cells.yaml pace/manifest.py pace/runs.csv pace/run_cell.sh pace/array.sbatch pace/submit.sh tests/test_pace_manifest.py
git commit -m "feat(pace): 35-run manifest and requeue-safe SLURM array"
```

---

### Task 9: The ICE probe — throughput and measured geometry

**Files:**
- Create: `pace/probe_geometry.py`, `pace/run_geometry_probe.sh`, `pace/probe.sbatch`
- Create: `analysis/probe_geometry.py`
- Test: `tests/test_probe_geometry.py`

**Interfaces:**
- Produces: `analysis.probe_geometry.fit_circle(x, y) -> tuple[float, float, float]` (cx, cy, r); `analysis.probe_geometry.summarize(csv_path) -> list[dict]`, with one row per action: `action speed_cmd steer_cmd radius_m step_dist_m dt_s n_points`. The probe CSV columns are `action, speed_cmd, steer_cmd, rep, t, x, y, heading, speed, steps, progress, is_offtrack`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_probe_geometry.py
import csv

import numpy as np
import pytest

from analysis.probe_geometry import fit_circle, summarize

COLS = ['action', 'speed_cmd', 'steer_cmd', 'rep', 't', 'x', 'y', 'heading',
        'speed', 'steps', 'progress', 'is_offtrack']


def test_fit_circle_recovers_radius_from_a_noisy_quarter_arc():
    rng = np.random.default_rng(0)
    th = np.linspace(0, np.pi / 2, 20)
    x = 2.0 + 0.936 * np.cos(th) + rng.normal(0, 0.002, 20)
    y = -1.0 + 0.936 * np.sin(th) + rng.normal(0, 0.002, 20)
    cx, cy, r = fit_circle(x, y)
    assert r == pytest.approx(0.936, rel=0.01)
    assert (cx, cy) == pytest.approx((2.0, -1.0), abs=0.01)


def _write_probe(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(rows)


def test_summarize_gives_radius_step_distance_and_dt(tmp_path):
    rows, r, v, dt = [], 0.5, 1.2, 1 / 15
    for rep in range(2):
        for t in range(40):                        # 10 warm-up steps are skipped
            ang = v * dt * t / r
            rows.append(dict(action=10, speed_cmd=v, steer_cmd=10, rep=rep, t=t,
                             x=r * np.cos(ang), y=r * np.sin(ang), heading=0, speed=v,
                             steps=t + 1, progress=0, is_offtrack=False))
    p = tmp_path / 'geometry.csv'; _write_probe(p, rows)
    (out,) = summarize(p)
    assert out['radius_m'] == pytest.approx(r, rel=0.01)
    assert out['step_dist_m'] == pytest.approx(v * dt, rel=0.01)
    assert out['dt_s'] == pytest.approx(dt, rel=0.01)


def test_summarize_reports_straight_actions_with_no_radius(tmp_path):
    rows = [dict(action=12, speed_cmd=1.2, steer_cmd=0, rep=0, t=t, x=0.08 * t, y=0.0,
                 heading=0, speed=1.2, steps=t + 1, progress=0, is_offtrack=False)
            for t in range(30)]
    p = tmp_path / 'geometry.csv'; _write_probe(p, rows)
    (out,) = summarize(p)
    assert out['radius_m'] is None and out['step_dist_m'] == pytest.approx(0.08, rel=0.01)


def test_too_few_steady_points_is_reported_not_fitted(tmp_path):
    rows = [dict(action=0, speed_cmd=0.5, steer_cmd=30, rep=0, t=t, x=float(t), y=0.0,
                 heading=0, speed=0.5, steps=t + 1, progress=0, is_offtrack=t == 12)
            for t in range(13)]
    p = tmp_path / 'geometry.csv'; _write_probe(p, rows)
    (out,) = summarize(p)
    assert out['radius_m'] is None and out['n_points'] < 8
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_probe_geometry.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'analysis.probe_geometry'`.

- [ ] **Step 3: Implement `analysis/probe_geometry.py`**

```python
"""
Measured DeepRacer geometry from the ICE probe (Revision 8 spec §6).

Replaces the assumed 0.165 m wheelbase of the superseded §5.3 with measured
values: the steady-state turning radius per steering action, and the distance
covered per step, which divided by commanded speed gives the simulator
timestep. Plan 4 turns these into the pre-registered plateau prediction.

    python analysis/probe_geometry.py <geometry.csv>
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict

import numpy as np

WARMUP_STEPS = 10     # skip acceleration transients
MIN_POINTS = 8


def fit_circle(x, y) -> tuple[float, float, float]:
    """Algebraic (Kasa) least-squares circle fit."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x ** 2 + y ** 2
    (a0, a1, a2), *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = a0 / 2, a1 / 2
    return float(cx), float(cy), float(np.sqrt(a2 + cx ** 2 + cy ** 2))


def _steady(rows):
    """On-track rows past the warm-up, per rep."""
    return [r for r in rows if int(r['t']) >= WARMUP_STEPS and r['is_offtrack'] in ('False', 'false', '0')]


def summarize(csv_path) -> list[dict]:
    by_action: dict[int, list[dict]] = defaultdict(list)
    with open(csv_path, newline='') as f:
        for r in csv.DictReader(f):
            by_action[int(r['action'])].append(r)
    out = []
    for action in sorted(by_action):
        rows = by_action[action]
        speed_cmd, steer_cmd = float(rows[0]['speed_cmd']), float(rows[0]['steer_cmd'])
        radii, dists, n = [], [], 0
        reps: dict[str, list[dict]] = defaultdict(list)
        for r in _steady(rows):
            reps[r['rep']].append(r)
        for rep_rows in reps.values():
            rep_rows.sort(key=lambda r: int(r['t']))
            xs = np.array([float(r['x']) for r in rep_rows])
            ys = np.array([float(r['y']) for r in rep_rows])
            n += len(xs)
            if len(xs) >= 2:
                dists.extend(np.hypot(np.diff(xs), np.diff(ys)).tolist())
            if steer_cmd != 0 and len(xs) >= MIN_POINTS:
                radii.append(fit_circle(xs, ys)[2])
        step = float(np.median(dists)) if dists else None
        out.append(dict(action=action, speed_cmd=speed_cmd, steer_cmd=steer_cmd,
                        radius_m=float(np.median(radii)) if radii else None,
                        step_dist_m=step,
                        dt_s=step / speed_cmd if step is not None else None,
                        n_points=n))
    return out


if __name__ == '__main__':
    for row in summarize(sys.argv[1]):
        print(row)
```

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_probe_geometry.py -v`
Expected: 4 passed.

- [ ] **Step 5: Write the probe driver `pace/probe_geometry.py`**

```python
"""
Scripted DeepRacer episodes that record the car's pose every step, for the
geometry measurement (Revision 8 spec §6). Run inside a live simulator
session (pace/run_geometry_probe.sh). For each speed tier it drives the
largest left-steer action and the straight action, 3 episodes each, until
off-track or MAX_STEPS.

    python ../pace/probe_geometry.py --out geometry.csv [--max-steps 200]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, 'packages')
from src.utils import make_environment   # noqa: E402

COLS = ['action', 'speed_cmd', 'steer_cmd', 'rep', 't', 'x', 'y', 'heading',
        'speed', 'steps', 'progress', 'is_offtrack']


def probe_actions(agent_params: Path) -> list[tuple[int, float, float]]:
    space = json.loads(agent_params.read_text())['action_space']
    chosen = []
    for speed in sorted({a['speed'] for a in space}):
        tier = [(i, a) for i, a in enumerate(space) if a['speed'] == speed]
        left = max(tier, key=lambda ia: ia[1]['steering_angle'])
        straight = min(tier, key=lambda ia: abs(ia[1]['steering_angle']))
        for i, a in (left, straight):
            chosen.append((i, float(a['speed']), float(a['steering_angle'])))
    return chosen


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--max-steps', type=int, default=200)
    p.add_argument('--reps', type=int, default=3)
    a = p.parse_args()
    kwargs = {'port': int(os.environ['DR_GYM_PORT'])} if os.environ.get('DR_GYM_PORT') else {}
    env = make_environment('deepracer-v0', **kwargs)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for action, speed, steer in probe_actions(Path('configs/agent_params.json')):
            for rep in range(a.reps):
                env.reset()
                for t in range(a.max_steps):
                    _, _, term, trunc, info = env.step(action)
                    rp = info['reward_params']
                    w.writerow(dict(action=action, speed_cmd=speed, steer_cmd=steer, rep=rep,
                                    t=t, x=rp['x'], y=rp['y'], heading=rp['heading'],
                                    speed=rp['speed'], steps=rp['steps'],
                                    progress=rp['progress'], is_offtrack=rp['is_offtrack']))
                    if term or trunc:
                        break
                f.flush()
    env.close()


if __name__ == '__main__':
    main()
```

- [ ] **Step 6: Write `pace/run_geometry_probe.sh` and `pace/probe.sbatch`**

```bash
#!/bin/bash
# Geometry probe in its own isolated sim session (plan 1, Task 9).
#   PY=... bash pace/run_geometry_probe.sh OUT_DIR [MAX_STEPS]
set -euo pipefail
OUT="${1:?usage: run_geometry_probe.sh OUT_DIR [MAX_STEPS]}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:?set PY}"
cd "$REPO/deepracer"
mkdir -p "$OUT"
eval "$("$PY" ../pace/jobenv.py)"
export DR_CONFIGS_DIR="$OUT/configs"
"$PY" ../pace/prepare_configs.py --dest "$DR_CONFIGS_DIR" --world reInvent2019_wide >/dev/null
export DR_NUM_FRAMES=1 PYTHONPATH="packages${PYTHONPATH:+:$PYTHONPATH}"
trap 'bash scripts/stop_deepracer.sh >/dev/null 2>&1 || true' EXIT
bash scripts/start_deepracer.sh -C "${DR_SIM_CPUS:-4}" -M "${DR_SIM_MEM:-8g}" -W reInvent2019_wide
"$PY" ../pace/probe_geometry.py --out "$OUT/geometry.csv" --max-steps "${2:-200}"
"$PY" ../analysis/probe_geometry.py "$OUT/geometry.csv" | tee "$OUT/geometry_summary.txt"
```

```bash
#!/bin/bash
#SBATCH --job-name=dr-rev8-probe
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/rev8-probe-%j.out
# Revision 8 probe: 2,048 steps of cell C (throughput, from manifest.json's
# session sps) and the geometry probe. Must run before 2026-10-05.
#   PY=... DR_SIF=... sbatch --export=ALL pace/probe.sbatch
set -euo pipefail
ROOT="${DR_RUN_ROOT:-$HOME/scratch/deepracer-rev8}"
STEPS=2048 RUN_TAG=probe bash pace/run_cell.sh 0
bash pace/run_geometry_probe.sh "$ROOT/probe/geometry"
"$PY" -c "import json; m=json.load(open('$ROOT/probe/C_seed0/manifest.json')); print('SPS per session:', [s['sps'] for s in m['sessions']], 'cpu:', m['sessions'][-1]['cpu'])"
```

- [ ] **Step 7: Syntax-check and commit**

Run: `bash -n pace/run_geometry_probe.sh pace/probe.sbatch && ~/miniconda3/envs/deepracer/bin/python -m pytest -q -m "not slow" tests`
Expected: no syntax errors, and the full fast suite green.

```bash
chmod +x pace/*.sh
git add analysis/probe_geometry.py pace/probe_geometry.py pace/run_geometry_probe.sh pace/probe.sbatch tests/test_probe_geometry.py
git commit -m "feat(pace): ICE probe for throughput and measured turning radius / timestep"
```

---

### Task 10: Local end-to-end smoke, then the ICE handoff

This task runs the real simulator. **It needs the user.** The Docker image (`uzairakbar/deepracer:v0`, several GB) is not present locally, and pulling it is a download that needs the user's explicit OK. The ICE steps run in the user's own ICE session.

**Files:** none (verification only). Record the outcomes in the final report.

- [ ] **Step 1: Ask the user to approve pulling the Docker image, then build it**

Once approved, and with Docker Desktop running:

```bash
cd deepracer && docker pull uzairakbar/deepracer:v0 && docker build -t deepracer . && cd ..
```

- [ ] **Step 2: Smoke-run one update of cell C through the real launcher**

```bash
PY=~/miniconda3/envs/deepracer/bin/python STEPS=512 RUN_TAG=smoke \
DR_RUN_ROOT=/private/tmp/dr-smoke bash pace/run_cell.sh 0
```

Expected: the sim starts under Docker on the job's port, training logs at least one episode, and the job exits 0. The Docker branch has no `jobenv` port binding inside the container, so it relies on `-p $DR_GYM_PORT:8888` from Task 6.

- [ ] **Step 3: Verify the records**

```bash
head -3 /private/tmp/dr-smoke/smoke/C_seed0/episodes.csv
~/miniconda3/envs/deepracer/bin/python -c "import json; m=json.load(open('/private/tmp/dr-smoke/smoke/C_seed0/manifest.json')); print(m['config']['reward'], m['config']['num_frames'], m['completed'], m['sessions'][-1]['sps'])"
grep -E "NUMBER_OF_BOT_CARS|NUMBER_OF_OBSTACLES" /private/tmp/dr-smoke/smoke/C_seed0/configs/environment_params.yaml
```

Expected: CSV rows with lengths of about 30-40 steps. The manifest prints `v1 1 True <sps>`, and both counts are `'0'`.

- [ ] **Step 4: Smoke the geometry probe (short)**

```bash
PY=~/miniconda3/envs/deepracer/bin/python bash pace/run_geometry_probe.sh /private/tmp/dr-smoke/geometry 30
```

Expected: `geometry.csv` has `x`/`y` columns filled from `reward_params`. If `reward_params` lacks `x`, `y` or `heading`, stop and report it: the probe design depends on those fields.

- [ ] **Step 5: Hand the ICE steps to the user (before 2026-10-05)**

Run these in an ICE login session, in the repo clone:

```bash
conda env create -f deepracer/environment.yaml && conda activate deepracer && pip install -e deepracer/packages
export PY=$(which python) DR_SIF=$HOME/scratch/deepracer.sif
bash pace/build_sif.sh
bash pace/submit_probe.sh
```

`pace/submit_probe.sh` creates the repo-root `logs/` that `probe.sbatch`'s `--output` needs (a fresh clone has none, and SLURM fails before the script runs without it), checks that `DR_SIF` exists, then submits. The probe's log (`logs/rev8-probe-<job>.out`) gives steps/s and the CPU model. The walltime for `pace/submit.sh` comes from those numbers. **Do not submit the array yet.** It waits for the `prereg-v8` freeze (Plan 4).

- [ ] **Step 6: Final check**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest -q -m "not slow" tests`
Expected: all green, with 87 + the new tests passing.
