# Revision 8 · Plan 2 — The redesigned, ceiling-gated testbed

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild the testbed so it can actually test H_obs:
- The observation changes every step.
- Tracks are random.
- Speed carries noise.
- Crossing the time limit is a time-out.

Then prove the instrument valid by computing each observation class's achievable ceiling before any study arm trains. Confirm PPO can learn the positive control, set the seed count, and prepare the grid behind a pre-registration guard.

**Architecture:** Every new behaviour is a `TestbedConfig` field whose default reproduces Revisions 1–7 exactly. A committed golden trajectory file pins this. The gate uses three pieces:
- a vectorised copy of the dynamics (`vec_sim.py`), with tests that pin it step-for-step to the gym env;
- a full-information reference policy (`reference.py`);
- a large-budget vectorised PPO optimiser for each observation class (`ceiling.py`).

`gates.py` holds the pure gate logic. Two CLIs run the gates, `ceiling_search.py` and `learnability_gate.py`. The Revision 8 grid in `sweep.py` refuses to run until the `prereg-v8` tag exists.

**Tech Stack:** Python 3, NumPy, PyTorch, gymnasium, pytest. Everything runs locally: an M2 Pro with 12 cores, using the `deepracer` conda env.

**Spec:** `docs/specs/2026-09-27-observability-study-rev8-design.md` §4 (the testbed). Task 1 amends §4.1–§4.2 and §4.5 before the freeze.

## Global Constraints

- The Revision 1–7 behaviour of `RacingTestbedEnv` and `train()` must stay bit-identical when no new field is set. `tests/test_testbed_legacy_golden.py` (Task 2) enforces this.
- The Revision 8 base configuration:
  - `random_track=True`, `texture_period=4.0`, `ray_scale=0.1`
  - `reward='delta'`, `cap_mode='timeout'`
  - `max_episode_steps=400`, `inertia=0.96`, `limit_range=(0.55, 1.15)`
  - `length = ceil(1.2 · max_episode_steps) + num_rays + 2`
- Gate thresholds (spec §4.2): G1 blind ≤ **0.75**; G2 ordered k=2 ≥ **0.90**; G3 sighted ≥ **0.90**; G4 |repeated − blind| ≤ **0.03** and |R²_repeated − R²_blind| ≤ **0.05**; G5 blind at inertia 0 ≥ **0.90**.
- Search grid, in this order: `speed_noise_sigma` ∈ {0.01, 0.02, 0.04} × `mean_corner_spacing` ∈ {80, 40} × `num_rays` ∈ {12, 16}. The first configuration that passes is adopted. **If none passes, STOP and report BLOCKED.** Do not extend the grid.
- Learnability gate: sighted k=1 PPO with the v2 hyperparameters (the `train()` defaults), at budgets {1M, 2M, 4M} in order, 5 seeds each. The seed-mean endpoint must be ≥ **0.70 ×** the sighted ceiling. If 4M fails, STOP and report BLOCKED.
- **No blind, stacked, repeated or shuffled arm trains through `train()` before `prereg-v8` is tagged.** The ceiling optimiser in `ceiling.py` is instrument calibration, not a study arm; spec §4.2 requires it before the freeze.
- Fast test suite: `~/miniconda3/envs/deepracer/bin/python -m pytest -q -m "not slow" tests`. It passes before and after every task; the baseline is **158 passed**. Run commands from the repository root.
- Never delete or overwrite files under the repository beyond each task's listed edits. Tests write only into `tmp_path`.

## Review Focus

1. **A new field silently changes a legacy run.** Pinned by the golden trajectory file in Task 2, which every later task must keep green.
2. **The vectorised simulator drifting from the gym env.** The ceilings would then describe a different MDP from the one PPO trains on. Pinned by step-for-step equality tests in Task 6, noise included.
3. **A weak optimiser underestimating the blind ceiling**, which would make G1 pass falsely. The same optimiser must clear G2 and G3 on the neighbouring classes. Task 9's gate report states this, and Task 8 includes a slow-marked test that the optimiser can learn the sighted class.
4. **A reference policy that crashes, or that is beaten by simple policies.** The normalisation would then be meaningless. Pinned in Task 7: no crash without noise, and it beats every constant-tier policy and a blind mixture.
5. **The grid running before the freeze.** Pinned in Task 13 by the guard test.

---

## File Structure

| File | Responsibility |
|---|---|
| `docs/specs/2026-09-27-observability-study-rev8-design.md` (modify) | the pre-freeze amendments (Task 1) |
| `tests/fixtures/make_testbed_legacy_golden.py`, `tests/fixtures/testbed_legacy_golden.npz`, `tests/test_testbed_legacy_golden.py` (create) | pin the Revision 1–7 behaviour |
| `deepracer/testbed/observation.py` (modify) | `num_rays`, `ray_scale`, texture phase |
| `deepracer/testbed/track.py` (modify) | `limit_to_curvature`, `make_random_track` |
| `deepracer/testbed/env.py` (modify) | new config fields; per-episode track, noise, delta reward, credited distance |
| `deepracer/testbed/train.py` (modify) | `timeout_bootstrap`; per-episode distance and track seed |
| `deepracer/testbed/vec_sim.py` (create) | `VecTestbed`: batched dynamics and class observations |
| `deepracer/testbed/reference.py` (create) | speed envelope, greedy full-information policy, `reference_distance(s)` |
| `deepracer/testbed/ceiling.py` (create) | observation classes, vectorised PPO optimiser, evaluation, speed-decoding R² |
| `deepracer/testbed/gates.py` (create) | `v8_config`, search grid, G1–G5, T5 predictions |
| `deepracer/testbed/ceiling_search.py` (create) | the search CLI |
| `deepracer/testbed/endpoint.py` (create) | the normalised-distance endpoint over a run's final window |
| `deepracer/testbed/learnability_gate.py` (create) | the learnability-gate CLI |
| `analysis/testbed_power.py` (create) | the §4.5 seed count |
| `deepracer/testbed/sweep.py` (modify) | the Revision 8 grids, the pre-registration guard, the normalised endpoint |
| `results/` (created by Tasks 10–12) | `ceiling_search.csv`, `ceiling_gate_adopted.json`, `learnability_gate.json`, `testbed_power.json` |

---

### Task 1: Pre-freeze spec amendments

**Files:**
- Modify: `docs/specs/2026-09-27-observability-study-rev8-design.md`

- [ ] **Step 1: Add §0.6 after §0.5**

```markdown
### 0.6 Pre-freeze amendments (2026-09-28)

Made while planning the implementation, before `prereg-v8` and before any instrument or outcome
data existed. Each replaces text that could not be implemented as written.

| where | was | now | why |
|---|---|---|---|
| §4.2 item 1 | exact DP over (position, speed) per track | **speed-envelope reference**: the braking-feasibility envelope (max speed from which full braking never exceeds a downstream corner limit) plus the greedy fastest-admissible-tier policy, best of safety margins {0,1,2,3}·σ, averaged over 16 noise draws per track | exact DP over (t, x, v) is ~10⁹ states per track × 1,024 tracks × 12 configurations. The envelope method is the standard minimum-time construction. It is checked by requiring that no best-found class policy beats it by more than 2% (reported with the gate) |
| §4.2 item 2 | cross-entropy method, ≥100× PPO's steps | **vectorised PPO** (1,024 environments, 100M steps ≥ 25× the largest production budget, 2 optimiser seeds; the ceiling is the max over seeds and over sampled/greedy action selection), evaluated on 1,024 held-out tracks | CEM over ~10³-parameter policies is too weak and would *underestimate* the blind ceiling, biasing G1 toward a false pass. The optimiser's adequacy is shown by the same optimiser clearing G2 and G3 on the neighbouring classes |
| §4.1 | ray values unspecified | rays report curvature × `ray_scale` = 0.1 | raw corner curvatures reach ~32, which saturates tanh inputs |
| §4.1 | "long enough never to finish" | `length = ceil(1.2 · max_episode_steps) + num_rays + 2` | the smallest length the fastest car cannot finish |
| §4.1 | T4: "the rest stay random" | corners before the severe corner have limits drawn from [0.80, 1.15], after it from the full range | makes "first severe corner" well defined |
| §4.1 | distance | the credited distance excludes the crashing step's movement (the delta reward is 0 on that step) | endpoint = return |
| §4.5 | "Holm-adjusted α" | α = 0.05 / 5, the largest testbed family (T3) | makes the power calculation reproducible |
| §4.4 T5 | "ceiling gap" | gap = ordered-k4 ceiling − blind-k1 ceiling at that inertia, computed for the adopted configuration | names the two classes |
```

- [ ] **Step 2: Update the §4.2 text to match**

In §4.2, replace item 1's text:
- old: "exact dynamic programming over (position, speed), with speed discretised at ≤ 0.005 m/s, per track, on 200 sampled tracks. For each track this is the best achievable distance and the denominator of the endpoint. Process noise is handled by expectation over the noise distribution."
- new: "the speed-envelope reference of §0.6, per track, on 1,024 held-out tracks. For each track this is the best achievable distance and the denominator of the endpoint."

Replace item 2's text:
- old: "the best stationary stochastic policy found by the cross-entropy method. The policy is a small MLP over that class's observation, with ≥ 100× the environment steps PPO receives."
- new: "the best stochastic policy found by the vectorised PPO optimiser of §0.6."

- [ ] **Step 3: Commit**

```bash
git add docs/specs/2026-09-27-observability-study-rev8-design.md
git commit -m "spec: Revision 8 pre-freeze amendments (envelope reference, vectorised PPO ceilings)"
```

---

### Task 2: Pin the Revision 1–7 testbed behaviour before touching it

**Files:**
- Create: `tests/fixtures/make_testbed_legacy_golden.py`
- Create: `tests/fixtures/testbed_legacy_golden.npz` (generated)
- Test: `tests/test_testbed_legacy_golden.py`

**Interfaces:**
- Produces: `CONFIGS: dict[str, dict]` and `rollout(kw: dict, seed: int = 0) -> dict[str, np.ndarray]` in the fixture module.

- [ ] **Step 1: Write the generator**

```python
# tests/fixtures/make_testbed_legacy_golden.py
"""
Regenerates testbed_legacy_golden.npz from the CURRENT testbed.

Run once, before Revision 8 changes testbed/env.py. The committed .npz then
pins Revision 1-7 behaviour: every new TestbedConfig field must default to a
value that reproduces these trajectories bit for bit.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / 'deepracer') not in sys.path:
    sys.path.insert(0, str(ROOT / 'deepracer'))

from testbed.env import RacingTestbedEnv, TestbedConfig  # noqa: E402

CONFIGS: dict[str, dict] = {
    'default': {},
    'k4': {'num_frames': 4},
    'sighted': {'include_velocity': True},
    'shuffled': {'num_frames': 4, 'shuffle_frames': True},
    'ratio': {'reward': 'ratio'},
    'inertia0': {'inertia': 0.0, 'max_episode_steps': 500},
}
N_STEPS = 600
OUT = Path(__file__).with_name('testbed_legacy_golden.npz')


def rollout(kw: dict, seed: int = 0) -> dict[str, np.ndarray]:
    env = RacingTestbedEnv(TestbedConfig(**kw))
    obs, _ = env.reset(seed=seed)
    actions = np.random.default_rng(seed + 100).integers(0, 3, size=N_STEPS)
    observations, rewards, terminated, truncated, episodes = [obs], [], [], [], []
    for a in actions:
        obs, r, te, tr, info = env.step(int(a))
        rewards.append(r); terminated.append(te); truncated.append(tr)
        if te or tr:
            e = info['episode']
            episodes.append([e['l'], e['r'], float(e['finished']), e['position']])
            obs, _ = env.reset()
        observations.append(obs)
    return {
        'obs': np.array(observations),
        'reward': np.array(rewards, dtype=float),
        'terminated': np.array(terminated),
        'truncated': np.array(truncated),
        'episodes': np.array(episodes, dtype=float).reshape(-1, 4),
    }


if __name__ == '__main__':
    out = {}
    for name, kw in CONFIGS.items():
        for key, value in rollout(kw).items():
            out[f'{name}__{key}'] = value
    np.savez(OUT, **out)
    print(f'wrote {OUT}')
```

- [ ] **Step 2: Generate the fixture from the unmodified code**

Run: `~/miniconda3/envs/deepracer/bin/python tests/fixtures/make_testbed_legacy_golden.py`
Expected: `wrote .../tests/fixtures/testbed_legacy_golden.npz`. Run `git diff --stat` and confirm that no file under `deepracer/` has changed.

- [ ] **Step 3: Write the test**

```python
# tests/test_testbed_legacy_golden.py
import importlib.util
from pathlib import Path

import numpy as np
import pytest

FIX = Path(__file__).resolve().parent / 'fixtures'
spec = importlib.util.spec_from_file_location('golden', FIX / 'make_testbed_legacy_golden.py')
golden = importlib.util.module_from_spec(spec); spec.loader.exec_module(golden)
STORED = np.load(FIX / 'testbed_legacy_golden.npz')


@pytest.mark.parametrize('name', list(golden.CONFIGS))
def test_legacy_trajectories_are_bit_identical(name):
    got = golden.rollout(golden.CONFIGS[name])
    for key, value in got.items():
        np.testing.assert_array_equal(value, STORED[f'{name}__{key}'], err_msg=f'{name}/{key}')
```

- [ ] **Step 4: Run it and confirm it passes**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_testbed_legacy_golden.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add tests/fixtures/make_testbed_legacy_golden.py tests/fixtures/testbed_legacy_golden.npz tests/test_testbed_legacy_golden.py
git commit -m "test(testbed): pin Revision 1-7 trajectories before the Revision 8 changes"
```

---

### Task 3: Configurable rays, ray scaling, texture phase and stack mode

**Files:**
- Modify: `deepracer/testbed/observation.py` (whole file)
- Modify: `deepracer/testbed/env.py` (`TestbedConfig`, `__init__`, `_frame`)
- Test: `tests/test_testbed_observation_v8.py`

**Interfaces:**
- Produces:
  - `observation_dim(include_velocity, num_rays=NUM_RAYS, texture=False) -> int`
  - `observe(track, position, speed, include_velocity, num_rays=NUM_RAYS, ray_scale=1.0, texture_period=None, position_f=None) -> np.ndarray`. The layout is `[rays | sin, cos (if texture) | speed (if velocity)]`.
  - New `TestbedConfig` fields: `num_rays: int = NUM_RAYS`, `ray_scale: float = 1.0`, `texture_period: float | None = None`, `stack_mode: str | None = None`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_testbed_observation_v8.py
import math

import numpy as np

from testbed.env import RacingTestbedEnv, TestbedConfig
from testbed.observation import NUM_RAYS, observation_dim, observe


def test_defaults_reproduce_the_legacy_observation():
    track = np.arange(20, dtype=float)
    legacy = np.array([track[5 + 1 + i] for i in range(NUM_RAYS)] + [0.7], dtype=np.float32)
    np.testing.assert_array_equal(observe(track, 5, 0.7, True), legacy)


def test_num_rays_and_ray_scale():
    track = np.arange(40, dtype=float)
    obs = observe(track, 3, 0.0, False, num_rays=12, ray_scale=0.1)
    np.testing.assert_allclose(obs, 0.1 * track[4:16], rtol=1e-6)
    assert observation_dim(False, num_rays=12) == 12


def test_texture_phase_difference_between_two_frames_is_the_displacement():
    track, period = np.zeros(50), 4.0
    a = observe(track, 10, 0.0, False, texture_period=period, position_f=10.3)
    b = observe(track, 11, 0.0, False, texture_period=period, position_f=11.45)
    theta_a = math.atan2(a[NUM_RAYS], a[NUM_RAYS + 1])
    theta_b = math.atan2(b[NUM_RAYS], b[NUM_RAYS + 1])
    dphi = (theta_b - theta_a) % (2 * math.pi)
    assert abs(dphi * period / (2 * math.pi) - 1.15) < 1e-5


def test_layout_is_rays_then_texture_then_velocity():
    obs = observe(np.zeros(30), 0, 0.9, True, num_rays=4, texture_period=4.0, position_f=1.0)
    assert obs.shape == (4 + 2 + 1,)
    assert obs[-1] == np.float32(0.9)
    assert observation_dim(True, num_rays=4, texture=True) == 7


def test_env_uses_the_new_fields_and_repeated_stack_mode():
    cfg = TestbedConfig(num_frames=4, stack_mode='repeated', num_rays=12, texture_period=4.0)
    env = RacingTestbedEnv(cfg)
    assert env.observation_space.shape == (4 * 14,)
    env.reset(seed=0)
    obs, *_ = env.step(2)
    frame = obs[-14:]
    np.testing.assert_array_equal(obs, np.tile(frame, 4))
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_testbed_observation_v8.py -v`
Expected: FAIL with `TypeError: observe() got an unexpected keyword argument` (and `TestbedConfig` rejecting `stack_mode`).

- [ ] **Step 3: Rewrite `observation.py`**

```python
"""
Observation for the testbed.

Mirrors the DeepRacer sensor situation: cameras and LIDAR report where the car
is, never how fast it is going. The rays read upcoming track curvature, a pure
function of position. Revision 8 adds an optional road-texture phase,
sin/cos(2*pi*x/P) at the continuous position, so that consecutive frames
differ everywhere, as camera frames do. With it, two ordered frames give the
displacement (= speed) and one frame gives nothing. The velocity switch serves
the arms where speed IS observable.

Layout: [rays | texture sin, cos | speed]. Speed stays last and the rays
first, so Revision 1-7 code that slices obs[:NUM_RAYS] or obs[-1] keeps
working.
"""
from __future__ import annotations

import math

import numpy as np

NUM_RAYS: int = 8


def observation_dim(include_velocity: bool, num_rays: int = NUM_RAYS, texture: bool = False) -> int:
    return num_rays + (2 if texture else 0) + (1 if include_velocity else 0)


def observe(
    track: np.ndarray,
    position: int,
    speed: float,
    include_velocity: bool,
    num_rays: int = NUM_RAYS,
    ray_scale: float = 1.0,
    texture_period: float | None = None,
    position_f: float | None = None,
) -> np.ndarray:
    """
    Curvature of the next `num_rays` cells ahead (times `ray_scale`),
    optionally the texture phase, optionally the speed.

    Reads past the end of the track as zero curvature (open road), so the
    observation is defined everywhere without wrapping.
    """
    ahead = np.zeros(num_rays, dtype=np.float64)
    for i in range(num_rays):
        cell = position + 1 + i
        if 0 <= cell < track.shape[0]:
            ahead[i] = track[cell]
    parts = [ahead * ray_scale if ray_scale != 1.0 else ahead]
    if texture_period is not None:
        x = float(position if position_f is None else position_f)
        angle = 2.0 * math.pi * x / texture_period
        parts.append(np.array([math.sin(angle), math.cos(angle)]))
    if include_velocity:
        parts.append(np.array([float(speed)]))
    return np.concatenate(parts).astype(np.float32)
```

- [ ] **Step 4: Wire the fields into `env.py`**

Add to `TestbedConfig`, after `policy`:

```python
    # Revision 8 (spec §4.1). Every default reproduces Revisions 1-7 exactly
    # (tests/test_testbed_legacy_golden.py).
    num_rays: int = NUM_RAYS
    ray_scale: float = 1.0
    texture_period: float | None = None
    stack_mode: str | None = None      # None: 'shuffled' if shuffle_frames else 'ordered'
```

Import `NUM_RAYS` in env.py: `from testbed.observation import NUM_RAYS, observation_dim, observe`.

In `__init__`, compute `self._per_frame_dim` with `observation_dim(cfg.include_velocity, cfg.num_rays, cfg.texture_period is not None)`. Construct the stack as `StackBuffer(per_frame_dim=..., num_frames=cfg.num_frames, shuffle=cfg.shuffle_frames, rng=self._rng, mode=cfg.stack_mode)`.

In `_frame`, add the new arguments: `num_rays=self.cfg.num_rays, ray_scale=self.cfg.ray_scale, texture_period=self.cfg.texture_period, position_f=self._position_f`.

- [ ] **Step 5: Run the new tests, the legacy golden and the fast suite**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_testbed_observation_v8.py tests/test_testbed_legacy_golden.py tests/test_testbed_observation.py -v` and then run the fast suite.
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add deepracer/testbed/observation.py deepracer/testbed/env.py tests/test_testbed_observation_v8.py
git commit -m "feat(testbed): configurable rays, ray scaling, texture phase and stack mode"
```

---

### Task 4: Random tracks, speed noise, delta reward, credited distance

**Files:**
- Modify: `deepracer/testbed/track.py` (append)
- Modify: `deepracer/testbed/env.py`
- Test: `tests/test_testbed_env_v8.py`

**Interfaces:**
- Produces:
  - `track.limit_to_curvature(limit_speed, mu=1.0) -> float`
  - `track.make_random_track(rng, length, mean_spacing, limit_range=(0.55, 1.15), corner_width=3, first_severe_corner_at=None, severe_limit=0.6, pre_severe_min_limit=0.8, mu=1.0) -> np.ndarray`
  - `env.required_length(max_episode_steps, num_rays) -> int`
  - New `TestbedConfig` fields: `random_track=False`, `mean_corner_spacing=60.0`, `limit_range=(0.55, 1.15)`, `first_severe_corner_at=None`, `speed_noise_sigma=0.0`, `cap_mode='terminal'`. `reward` also accepts `'delta'`.
  - `env.reset(options={'episode_seed': s})` forces the per-episode seed.
  - `info['episode']` gains `'distance'` (credited distance) and `'track_seed'` (int or None).
- The per-episode track uses `np.random.default_rng([s, 0])` and the noise sequence uses `np.random.default_rng([s, 1]).normal(0, σ, max_episode_steps)`. **Task 6 reproduces exactly this.**

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_testbed_env_v8.py
import math

import numpy as np
import pytest

from testbed.dynamics import G
from testbed.env import RacingTestbedEnv, TestbedConfig, required_length
from testbed.track import limit_to_curvature, make_random_track


def _v8(**kw):
    base = dict(random_track=True, texture_period=4.0, ray_scale=0.1, reward='delta',
                cap_mode='timeout', max_episode_steps=400, num_rays=12)
    base.update(kw)
    base['length'] = required_length(base['max_episode_steps'], base['num_rays'])
    return TestbedConfig(**base)


def _limits(track):
    return sorted({round(math.sqrt(G / c), 6) for c in track if c > 0})


def _corner_starts(track):
    return [i for i in range(len(track)) if track[i] > 0 and (i == 0 or track[i - 1] == 0)]


def test_limit_to_curvature_inverts_the_limit_speed():
    assert math.isclose(math.sqrt(G / limit_to_curvature(0.8)), 0.8)


def test_random_track_is_reproducible_and_within_the_declared_ranges():
    a = make_random_track(np.random.default_rng([7, 0]), 500, 40.0)
    b = make_random_track(np.random.default_rng([7, 0]), 500, 40.0)
    np.testing.assert_array_equal(a, b)
    assert all(0.55 - 1e-9 <= lim <= 1.15 + 1e-9 for lim in _limits(a))
    starts = _corner_starts(a)
    gaps = np.diff(starts)
    assert len(starts) >= 5 and gaps.min() >= 3 + 20 and gaps.max() <= 3 + 60


def test_first_severe_corner_is_placed_and_earlier_corners_are_milder():
    t = make_random_track(np.random.default_rng([3, 0]), 500, 40.0, first_severe_corner_at=150)
    assert math.isclose(math.sqrt(G / t[150]), 0.6)
    for s in _corner_starts(t):
        lim = math.sqrt(G / t[s])
        if s < 150:
            assert lim >= 0.8 - 1e-9 and s + 3 + 20 <= 150


def test_length_rule_is_enforced():
    with pytest.raises(ValueError):
        RacingTestbedEnv(TestbedConfig(random_track=True, length=300, max_episode_steps=400))


def test_episode_seed_option_fixes_the_track_and_is_reported():
    env = RacingTestbedEnv(_v8())
    env.reset(seed=0, options={'episode_seed': 42})
    track_a = env._track.copy()
    env.reset(options={'episode_seed': 42})
    np.testing.assert_array_equal(track_a, env._track)
    done = False
    while not done:
        _, _, te, tr, info = env.step(0)
        done = te or tr
    assert info['episode']['track_seed'] == 42


def test_delta_reward_sums_to_the_credited_distance_and_crash_step_pays_zero():
    env = RacingTestbedEnv(_v8())
    env.reset(seed=1, options={'episode_seed': 5})
    total, done = 0.0, False
    while not done:
        _, r, te, tr, info = env.step(2)          # flat out: must crash at some corner
        total += r
        done = te or tr
    assert te and r == 0.0
    assert math.isclose(total, info['episode']['distance'], rel_tol=1e-12)
    assert math.isclose(total, info['episode']['r'], rel_tol=1e-12)


def test_speed_noise_is_the_seeded_sequence_and_zero_sigma_is_noise_free():
    noisy = RacingTestbedEnv(_v8(speed_noise_sigma=0.02))
    clean = RacingTestbedEnv(_v8())
    for env in (noisy, clean):
        env.reset(seed=0, options={'episode_seed': 9})
        env.step(1)
    expected_noise = np.random.default_rng([9, 1]).normal(0.0, 0.02, 400)[0]
    assert math.isclose(noisy._speed, max(0.0, clean._speed + expected_noise), rel_tol=1e-12, abs_tol=1e-15)


def test_noise_requires_random_tracks_and_cap_mode_is_validated():
    with pytest.raises(ValueError):
        RacingTestbedEnv(TestbedConfig(speed_noise_sigma=0.02))
    with pytest.raises(ValueError):
        RacingTestbedEnv(TestbedConfig(cap_mode='bootstrap'))


def test_timeout_truncates_without_crash_at_the_cap():
    env = RacingTestbedEnv(_v8(max_episode_steps=50))
    env.reset(seed=0, options={'episode_seed': 11})
    for _ in range(50):
        _, _, te, tr, info = env.step(0)             # slowest tier never crashes (limits >= 0.55)
    assert tr and not te and info['episode']['l'] == 50
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_testbed_env_v8.py -v`
Expected: FAIL with `ImportError: cannot import name 'required_length'` / `'limit_to_curvature'`.

- [ ] **Step 3: Append to `track.py`**

```python
def limit_to_curvature(limit_speed: float, mu: float = 1.0) -> float:
    """The curvature whose sustainable speed is `limit_speed` (inverse of limit_speed)."""
    return mu * G / limit_speed ** 2


def make_random_track(
    rng: np.random.Generator,
    length: int,
    mean_spacing: float,
    limit_range: tuple[float, float] = (0.55, 1.15),
    corner_width: int = 3,
    first_severe_corner_at: int | None = None,
    severe_limit: float = 0.6,
    pre_severe_min_limit: float = 0.8,
    mu: float = 1.0,
) -> np.ndarray:
    """
    Revision 8 (spec §4.1): a fresh track per episode, so no timing can be
    memorised and speed knowledge is needed at every corner.

    Straights between corners have length uniform in [0.5, 1.5] x mean_spacing.
    Each corner is `corner_width` cells at a limit speed uniform in
    `limit_range`. With `first_severe_corner_at` (T4), a corner of limit
    `severe_limit` sits there. Corners before it are drawn with limits at
    least `pre_severe_min_limit`, and none come within a minimum gap of it.
    """
    if mean_spacing <= corner_width:
        raise ValueError(f'mean_spacing must exceed corner_width, got {mean_spacing}')
    lo, hi = 0.5 * mean_spacing, 1.5 * mean_spacing
    fs = first_severe_corner_at
    track = np.zeros(length, dtype=np.float64)

    def gap() -> int:
        return int(round(rng.uniform(lo, hi)))

    pos = gap()
    while pos + corner_width <= length:
        if fs is not None and fs - corner_width - lo < pos < fs + corner_width + lo:
            pos = fs + corner_width + gap()       # keep clear of the severe corner
            continue
        floor = pre_severe_min_limit if (fs is not None and pos < fs) else limit_range[0]
        limit = rng.uniform(floor, limit_range[1])
        track[pos:pos + corner_width] = limit_to_curvature(limit, mu)
        pos += corner_width + gap()
    if fs is not None:
        if not 0 < fs <= length - corner_width:
            raise ValueError(f'first_severe_corner_at out of range: {fs}')
        track[fs:fs + corner_width] = limit_to_curvature(severe_limit, mu)
    return track
```

- [ ] **Step 4: Change `env.py`**

1. Add imports: `import math`; `from testbed.dynamics import SPEED_TIERS, is_crash, step_speed` (unchanged); and `from testbed.track import make_random_track, make_track`.

2. Add a module function:

```python
def required_length(max_episode_steps: int, num_rays: int) -> int:
    """Revision 8 (spec §0.6): the shortest track the fastest car cannot finish within the cap."""
    return math.ceil(max(SPEED_TIERS) * max_episode_steps) + num_rays + 2
```

3. Add these `TestbedConfig` fields after `stack_mode`:

```python
    random_track: bool = False
    mean_corner_spacing: float = 60.0
    limit_range: tuple[float, float] = (0.55, 1.15)
    first_severe_corner_at: int | None = None
    speed_noise_sigma: float = 0.0
    cap_mode: str = 'terminal'     # 'terminal' (Revisions 1-7) | 'timeout' (Revision 8: bootstrap at the cap)
```

4. In `__init__`, apply these changes:
   - Validate `cfg.reward in ('absolute', 'ratio', 'delta')` and `cfg.cap_mode in ('terminal', 'timeout')`.
   - Raise `ValueError` if `cfg.speed_noise_sigma > 0 and not cfg.random_track`.
   - When `cfg.random_track`, raise `ValueError` if `cfg.length < required_length(cfg.max_episode_steps, cfg.num_rays)`.
   - Build the legacy track only when `not cfg.random_track`; otherwise set `self._track = np.zeros(cfg.length)` as a placeholder until reset.
   - Initialise `self._episode_seed = None`, `self._noise_seq = None` and `self._distance = 0.0`.

5. In `reset`, after the existing `if seed is not None:` block and before resetting the state, insert:

```python
        if self.cfg.random_track:
            if options and 'episode_seed' in options:
                episode_seed = int(options['episode_seed'])
            else:
                episode_seed = int(self._rng.integers(0, 2**31 - 1))
            self._episode_seed = episode_seed
            self._track = make_random_track(
                np.random.default_rng([episode_seed, 0]),
                length=self.cfg.length, mean_spacing=self.cfg.mean_corner_spacing,
                limit_range=tuple(self.cfg.limit_range),
                first_severe_corner_at=self.cfg.first_severe_corner_at, mu=self.cfg.mu,
            )
            if self.cfg.speed_noise_sigma > 0:
                self._noise_seq = np.random.default_rng([episode_seed, 1]).normal(
                    0.0, self.cfg.speed_noise_sigma, size=self.cfg.max_episode_steps)
```

Also reset `self._distance = 0.0` alongside the other state.

6. In `step`, after the `step_speed` line, add:

```python
        if self._noise_seq is not None:
            self._speed = max(0.0, self._speed + float(self._noise_seq[self._steps - 1]))
        x_before = self._position_f
```

Change `_reward` to take `x_before` (`def _reward(self, x_before: float) -> float:`) and add a first branch:

```python
        if self.cfg.reward == 'delta':
            return float(self._position_f - x_before)
```

The call becomes `reward = 0.0 if terminated else self._reward(x_before)`. After it, add `self._distance += (0.0 if terminated else float(self._position_f - x_before))`. The `info['episode']` dict gains `'distance': self._distance` and `'track_seed': self._episode_seed`.

- [ ] **Step 5: Run the new tests, the legacy golden and the fast suite**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_testbed_env_v8.py tests/test_testbed_legacy_golden.py -v` and then the fast suite.
Expected: all pass. The golden stays bit-identical: no random-track path runs by default, and the legacy info keys are unchanged.

- [ ] **Step 6: Commit**

```bash
git add deepracer/testbed/track.py deepracer/testbed/env.py tests/test_testbed_env_v8.py
git commit -m "feat(testbed): random tracks, speed noise, delta reward and credited distance (Revision 8)"
```

---

### Task 5: Time-out bootstrapping, and recording distance and track seed per episode

**Files:**
- Modify: `deepracer/testbed/train.py`
- Test: `tests/test_testbed_train_v8.py`

**Interfaces:**
- Consumes: `cfg.cap_mode`, and `info['episode']['distance']` / `['track_seed']` (Task 4).
- Produces:
  - `train.timeout_bootstrap(reward, terminated, truncated, cap_mode, gamma, final_value: Callable[[], float]) -> float`
  - `TrainResult.episode_distances: list[float]` and `TrainResult.episode_track_seeds: list[int | None]`, parallel to `episode_lengths`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_testbed_train_v8.py
import pytest

import testbed.train as train_mod
from testbed.env import TestbedConfig, required_length
from testbed.train import timeout_bootstrap, train


def _small_v8(**kw):
    base = dict(random_track=True, texture_period=4.0, ray_scale=0.1, reward='delta',
                cap_mode='timeout', max_episode_steps=40, num_rays=12, include_velocity=True)
    base.update(kw)
    base['length'] = required_length(base['max_episode_steps'], base['num_rays'])
    return TestbedConfig(**base)


def test_terminal_mode_never_bootstraps():
    assert timeout_bootstrap(1.0, False, True, 'terminal', 0.99, lambda: 100.0) == 1.0


def test_timeout_bootstraps_only_a_truncation_that_did_not_crash():
    assert timeout_bootstrap(1.0, False, True, 'timeout', 0.99, lambda: 100.0) == pytest.approx(100.0)
    assert timeout_bootstrap(1.0, True, False, 'timeout', 0.99, lambda: 100.0) == 1.0
    assert timeout_bootstrap(1.0, False, False, 'timeout', 0.99, lambda: 100.0) == 1.0


@pytest.mark.parametrize('policy', ['mlp', 'gru'])
def test_v8_run_records_distance_and_track_seed_and_bootstraps(policy, monkeypatch):
    calls = []
    real = train_mod.timeout_bootstrap

    def spy(reward, terminated, truncated, cap_mode, gamma, final_value):
        out = real(reward, terminated, truncated, cap_mode, gamma, final_value)
        if truncated and not terminated:
            calls.append(out - reward)
        return out

    monkeypatch.setattr(train_mod, 'timeout_bootstrap', spy)
    r = train(_small_v8(policy=policy), total_timesteps=512, seed=0, num_steps=128, minibatch_size=64)
    n = len(r.episode_lengths)
    assert n > 0 and len(r.episode_distances) == n and len(r.episode_track_seeds) == n
    assert all(isinstance(s, int) for s in r.episode_track_seeds)
    assert calls and all(c != 0.0 for c in calls)        # γ·V was added at every time-out


def test_unknown_cap_mode_is_rejected():
    with pytest.raises(ValueError):
        train(TestbedConfig(cap_mode='nope'), total_timesteps=128, seed=0, num_steps=64)
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_testbed_train_v8.py -v`
Expected: FAIL with `ImportError: cannot import name 'timeout_bootstrap'`.

- [ ] **Step 3: Implement**

1. Add after `mean_crash_position`:

```python
def timeout_bootstrap(
    reward: float, terminated: bool, truncated: bool, cap_mode: str, gamma: float,
    final_value: Callable[[], float],
) -> float:
    """
    Revision 8 (spec §4.1; Pardo et al., ICML 2018). When the step cap cuts
    off an episode that did not crash, the cap is a time-out, not a terminal
    state. The return target bootstraps through it: r + gamma * V(s_final).
    The step is still marked done for GAE, so nothing is counted twice.
    cap_mode='terminal' (Revisions 1-7) returns the reward unchanged.
    """
    if cap_mode == 'timeout' and truncated and not terminated:
        return reward + gamma * final_value()
    return reward
```

Add `from typing import Callable` to the imports.

2. Add to `TrainResult`:

```python
    # Revision 8: the credited distance (endpoint numerator) and the episode's
    # track seed (for the per-track reference denominator), parallel to
    # episode_lengths.
    episode_distances: list[float] = field(default_factory=list)
    episode_track_seeds: list = field(default_factory=list)
```

3. In `train`, before the `if cfg.policy == 'gru':` dispatch, add:

```python
    if cfg.cap_mode not in ('terminal', 'timeout'):
        raise ValueError(f"cfg.cap_mode must be 'terminal' or 'timeout', got {cfg.cap_mode!r}")
```

4. In the MLP loop, replace `rew_buf[step] = float(reward)` with:

```python
            def _final_value(obs=observation):
                with torch.no_grad():
                    return float(agent.get_value(torch.tensor(obs, dtype=torch.float32).unsqueeze(0)).item())
            rew_buf[step] = timeout_bootstrap(float(reward), terminated, truncated, cfg.cap_mode,
                                              gamma, _final_value)
```

5. In `_train_gru`, make the same replacement:

```python
            def _final_value(obs=observation, hidden=next_hidden):
                return float(agent.value_of(torch.tensor(obs, dtype=torch.float32).unsqueeze(0), hidden).item())
            rew_buf[step] = timeout_bootstrap(float(reward), terminated, truncated, cfg.cap_mode,
                                              gamma, _final_value)
```

`next_hidden` here is the post-step hidden state; it is assigned just above, before the reset.

6. In both loops, where episode records are appended, add:

```python
                    result.episode_distances.append(float(episode.get('distance', 0.0)))
                    result.episode_track_seeds.append(episode.get('track_seed'))
```

- [ ] **Step 4: Run the new tests, the existing train tests, the golden, and the fast suite**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_testbed_train_v8.py tests/test_testbed_train.py tests/test_testbed_legacy_golden.py -m "not slow" -v`, then the fast suite.
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add deepracer/testbed/train.py tests/test_testbed_train_v8.py
git commit -m "feat(testbed): bootstrap through the time-out cap; record distance and track seed per episode"
```

---

### Task 6: Vectorised testbed, pinned to the gym env

**Files:**
- Create: `deepracer/testbed/vec_sim.py`
- Test: `tests/test_testbed_vec_sim.py`

**Interfaces:**
- Consumes: `make_random_track`, `observation_dim`, `STACK_MODES`, `SPEED_TIERS`, `G`, and the Task 4 seeding convention.
- Produces: `VecTestbed(cfg, n_envs, seeds: Iterable[int], num_frames=1, stack_mode='ordered', include_velocity=False, auto_reset=True, rng=None)`, with:
  - `.obs_dim`
  - `.observe() -> np.ndarray[float32] (B, K*D)`
  - `.step(actions) -> (obs, reward, crashed, truncated, final_obs, episodes)`, where each entry of `episodes` is a dict with keys `distance, crashed, seed, steps`
  - `.v` (true speeds, used for decoding)
  - `.active` (bool mask; with `auto_reset=False` it goes False once an env finishes)

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_testbed_vec_sim.py
import numpy as np
import pytest

from testbed.env import RacingTestbedEnv, TestbedConfig, required_length
from testbed.vec_sim import VecTestbed


def _v8(**kw):
    base = dict(random_track=True, texture_period=4.0, ray_scale=0.1, reward='delta',
                cap_mode='timeout', max_episode_steps=120, num_rays=12, mean_corner_spacing=40.0)
    base.update(kw)
    base['length'] = required_length(base['max_episode_steps'], base['num_rays'])
    return TestbedConfig(**base)


@pytest.mark.parametrize('sigma', [0.0, 0.02])
@pytest.mark.parametrize('k,mode,vel', [(1, 'ordered', False), (4, 'ordered', False),
                                        (4, 'repeated', False), (1, 'ordered', True)])
def test_vec_matches_the_gym_env_step_for_step(sigma, k, mode, vel):
    seeds = [101, 102, 103, 104]
    cfg = _v8(speed_noise_sigma=sigma, num_frames=k, stack_mode=mode, include_velocity=vel)
    vec = VecTestbed(cfg, 4, iter(seeds), num_frames=k, stack_mode=mode,
                     include_velocity=vel, auto_reset=False)
    envs = [RacingTestbedEnv(cfg) for _ in seeds]
    obs_env = [e.reset(seed=0, options={'episode_seed': s})[0] for e, s in zip(envs, seeds)]
    actions = np.random.default_rng(0).integers(0, 3, size=(cfg.max_episode_steps, 4))
    np.testing.assert_array_equal(vec.observe(), np.stack(obs_env))
    alive = [True] * 4
    for t in range(cfg.max_episode_steps):
        obs, rew, crashed, trunc, final_obs, eps = vec.step(actions[t])
        for i, env in enumerate(envs):
            if not alive[i]:
                continue
            o, r, te, tr, info = env.step(int(actions[t, i]))
            assert r == rew[i] and te == crashed[i] and tr == trunc[i]
            np.testing.assert_array_equal(o, final_obs[i])
            if te or tr:
                alive[i] = False
                ep = [e for e in eps if e['seed'] == seeds[i]][0]
                assert ep['distance'] == info['episode']['distance']
        if not any(alive):
            break
    assert not any(alive)


def test_shuffled_observation_is_a_permutation_of_the_ordered_frames():
    cfg = _v8()
    rng = np.random.default_rng(0)
    vec = VecTestbed(cfg, 8, iter(range(8)), num_frames=4, stack_mode='shuffled', rng=rng)
    for _ in range(10):
        vec.step(np.full(8, 1))
    shuffled = vec.observe().reshape(8, 4, -1)
    ordered = vec.frames
    for i in range(8):
        assert sorted(map(tuple, shuffled[i])) == sorted(map(tuple, ordered[i]))


def test_auto_reset_draws_fresh_seeds_and_reports_episodes():
    cfg = _v8(max_episode_steps=20)
    vec = VecTestbed(cfg, 2, iter(range(10)), auto_reset=True)
    seen = []
    for _ in range(45):
        *_, eps = vec.step(np.zeros(2, dtype=int))
        seen += [e['seed'] for e in eps]
    assert seen[:4] == [0, 1, 2, 3] and all(e['steps'] == 20 for e in eps)


def test_vec_requires_random_tracks():
    with pytest.raises(ValueError):
        VecTestbed(TestbedConfig(), 2, iter(range(2)))
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_testbed_vec_sim.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'testbed.vec_sim'`.

- [ ] **Step 3: Implement `vec_sim.py`**

```python
"""
Vectorised Revision 8 testbed for the ceiling gate (spec §4.2).

Runs B episodes of RacingTestbedEnv's random-track dynamics in NumPy arrays.
Tracks, noise, reward, crash rule and observation layout are identical to the
gym env, step for step (tests/test_testbed_vec_sim.py). The ceilings computed
on this simulator therefore describe the same MDP PPO trains on.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

from src.framestack import STACK_MODES
from testbed.dynamics import G, SPEED_TIERS
from testbed.env import TestbedConfig
from testbed.observation import observation_dim
from testbed.track import make_random_track


class VecTestbed:
    def __init__(self, cfg: TestbedConfig, n_envs: int, seeds: Iterable[int],
                 num_frames: int = 1, stack_mode: str = 'ordered',
                 include_velocity: bool = False, auto_reset: bool = True,
                 rng: np.random.Generator | None = None):
        if not cfg.random_track:
            raise ValueError('VecTestbed models Revision 8 random tracks only')
        if stack_mode not in STACK_MODES:
            raise ValueError(f'stack_mode must be one of {STACK_MODES}, got {stack_mode!r}')
        self.cfg, self.B, self.K, self.mode = cfg, n_envs, num_frames, stack_mode
        self.include_velocity, self.auto_reset = include_velocity, auto_reset
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self._seeds = iter(seeds)
        self.L, self.T = cfg.length, cfg.max_episode_steps
        self.tiers = np.asarray(SPEED_TIERS, dtype=np.float64)
        self.alpha = (1.0 - cfg.inertia) * 1.0
        self.D = observation_dim(include_velocity, cfg.num_rays, cfg.texture_period is not None)
        self.obs_dim = self.K * self.D
        self._rows = np.arange(n_envs)
        self.tracks = np.zeros((n_envs, self.L))
        self.limits = np.full((n_envs, self.L), np.inf)
        self.noise = np.zeros((n_envs, self.T))
        self.x = np.zeros(n_envs); self.v = np.zeros(n_envs); self.dist = np.zeros(n_envs)
        self.t = np.zeros(n_envs, dtype=np.int64); self.seed = np.zeros(n_envs, dtype=np.int64)
        self.active = np.ones(n_envs, dtype=bool)
        self.frames = np.zeros((n_envs, self.K, self.D))
        for i in range(n_envs):
            self._start_episode(i)

    def _start_episode(self, i: int) -> None:
        cfg = self.cfg
        s = int(next(self._seeds))
        track = make_random_track(np.random.default_rng([s, 0]), length=self.L,
                                  mean_spacing=cfg.mean_corner_spacing,
                                  limit_range=tuple(cfg.limit_range),
                                  first_severe_corner_at=cfg.first_severe_corner_at, mu=cfg.mu)
        self.tracks[i] = track
        safe_c = np.where(track > 0, track, 1.0)
        self.limits[i] = np.where(track > 0, np.sqrt(cfg.mu * G / safe_c), np.inf)
        self.noise[i] = (np.random.default_rng([s, 1]).normal(0.0, cfg.speed_noise_sigma, size=self.T)
                         if cfg.speed_noise_sigma > 0 else 0.0)
        self.x[i] = self.v[i] = self.dist[i] = 0.0
        self.t[i] = 0; self.seed[i] = s; self.active[i] = True
        self.frames[i] = self._features(np.array([i]))[0]

    def _features(self, idx: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        pos = self.x[idx].astype(np.int64)
        cells = pos[:, None] + 1 + np.arange(cfg.num_rays)
        valid = cells < self.L
        rays = np.where(valid, self.tracks[idx[:, None], np.minimum(cells, self.L - 1)], 0.0)
        parts = [rays * cfg.ray_scale if cfg.ray_scale != 1.0 else rays]
        if cfg.texture_period is not None:
            angle = 2.0 * np.pi * self.x[idx] / cfg.texture_period
            parts += [np.sin(angle)[:, None], np.cos(angle)[:, None]]
        if self.include_velocity:
            parts.append(self.v[idx][:, None])
        return np.concatenate(parts, axis=1).astype(np.float32).astype(np.float64)

    def observe(self) -> np.ndarray:
        f = self.frames
        if self.mode == 'repeated':
            f = np.repeat(f[:, -1:, :], self.K, axis=1)
        elif self.mode == 'shuffled':
            order = np.argsort(self.rng.random((self.B, self.K)), axis=1)
            f = np.take_along_axis(f, order[:, :, None], axis=1)
        return f.reshape(self.B, self.obs_dim).astype(np.float32)

    def step(self, actions):
        a = np.asarray(actions, dtype=np.int64)
        act, rows = self.active, self._rows
        v_new = np.maximum(0.0, self.v + self.alpha * (self.tiers[a] - self.v))
        if self.cfg.speed_noise_sigma > 0:
            v_new = np.maximum(0.0, v_new + self.noise[rows, np.minimum(self.t, self.T - 1)])
        x_new = np.minimum(self.x + v_new, self.L - 1)
        crashed = act & (v_new > self.limits[rows, x_new.astype(np.int64)])
        reward = np.where(act & ~crashed, x_new - self.x, 0.0)
        self.v = np.where(act, v_new, self.v)
        self.x = np.where(act, x_new, self.x)
        self.dist += reward
        self.t = np.where(act, self.t + 1, self.t)
        reached_end = self.x >= self.L - 1
        truncated = act & ~crashed & ((self.t >= self.T) | reached_end)
        idx = np.nonzero(act)[0]
        if idx.size:
            self.frames[idx, :-1] = self.frames[idx, 1:]
            self.frames[idx, -1] = self._features(idx)
        final_obs = self.observe()
        done = crashed | truncated
        episodes = [dict(distance=float(self.dist[i]), crashed=bool(crashed[i]),
                         seed=int(self.seed[i]), steps=int(self.t[i])) for i in np.nonzero(done)[0]]
        for i in np.nonzero(done)[0]:
            if self.auto_reset:
                self._start_episode(int(i))
            else:
                self.active[i] = False
        return self.observe(), reward, crashed, truncated, final_obs, episodes
```

The `.astype(np.float32).astype(np.float64)` in `_features` is deliberate. The gym env stores frames as float32, so the vectorised frames are rounded identically, and the exact-equality tests hold.

- [ ] **Step 4: Run the tests**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_testbed_vec_sim.py -v`
Expected: 11 passed. If an equality test fails, fix `vec_sim.py`. Never loosen the assertion.

- [ ] **Step 5: Commit**

```bash
git add deepracer/testbed/vec_sim.py tests/test_testbed_vec_sim.py
git commit -m "feat(testbed): vectorised Revision 8 simulator, pinned step-for-step to the gym env"
```

---

### Task 7: Full-information reference (speed envelope)

**Files:**
- Create: `deepracer/testbed/reference.py`
- Test: `tests/test_testbed_reference.py`

**Interfaces:**
- Produces:
  - `track_limits(track, mu) -> np.ndarray`
  - `speed_envelope(limits, inertia) -> tuple[np.ndarray, np.ndarray]` returning `(xs, E)`
  - `greedy_actions(limits, xs, E, x, v, inertia, margin) -> np.ndarray`
  - `reference_distance(cfg, episode_seed, n_noise=16, margins=(0, 1, 2, 3)) -> float`
  - `reference_distances(cfg, seeds) -> np.ndarray`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_testbed_reference.py
import numpy as np

from testbed.env import TestbedConfig, required_length
from testbed.reference import (greedy_actions, reference_distance, speed_envelope,
                               track_limits)
from testbed.track import make_random_track
from testbed.vec_sim import VecTestbed


def _v8(**kw):
    base = dict(random_track=True, texture_period=4.0, ray_scale=0.1, reward='delta',
                cap_mode='timeout', max_episode_steps=400, num_rays=12, mean_corner_spacing=40.0)
    base.update(kw)
    base['length'] = required_length(base['max_episode_steps'], base['num_rays'])
    return TestbedConfig(**base)


def test_greedy_reference_never_crashes_without_noise():
    cfg = _v8()
    for s in range(30):
        track = make_random_track(np.random.default_rng([s, 0]), cfg.length, cfg.mean_corner_spacing)
        lim = track_limits(track, cfg.mu)
        xs, E = speed_envelope(lim, cfg.inertia)
        x, v = np.zeros(1), np.zeros(1)
        for _ in range(cfg.max_episode_steps):
            a = greedy_actions(lim, xs, E, x, v, cfg.inertia, 0.0)
            v = np.maximum(0.0, v + (1 - cfg.inertia) * (np.array([0.5, 0.8, 1.2])[a] - v))
            x = np.minimum(x + v, cfg.length - 1)
            assert v[0] <= lim[int(x[0])], f'seed {s} crashed at x={x[0]:.2f}'


def test_envelope_respects_corner_limits():
    cfg = _v8()
    track = make_random_track(np.random.default_rng([4, 0]), cfg.length, cfg.mean_corner_spacing)
    lim = track_limits(track, cfg.mu)
    xs, E = speed_envelope(lim, cfg.inertia)
    assert np.all(E <= lim[xs.astype(int)] + 1e-9)


def _policy_distance(cfg, seed, policy):
    vec = VecTestbed(cfg, 64, iter([seed] * 64), auto_reset=False, rng=np.random.default_rng(1))
    rng = np.random.default_rng(2)
    while vec.active.any():
        vec.step(policy(rng))
    return vec.dist.mean()


def test_reference_beats_constant_tiers_and_a_blind_mixture():
    cfg = _v8()
    for s in range(5):
        ref = reference_distance(cfg, s)
        for tier in range(3):
            assert ref >= _policy_distance(cfg, s, lambda rng, k=tier: np.full(64, k)) - 1e-9
        mix = lambda rng: np.where(rng.random(64) < 0.7, 2, 1)
        assert ref >= _policy_distance(cfg, s, mix) - 1e-9


def test_reference_is_deterministic_and_handles_noise():
    cfg = _v8(speed_noise_sigma=0.02)
    assert reference_distance(cfg, 3) == reference_distance(cfg, 3)
    assert 0 < reference_distance(cfg, 3) <= 1.2 * cfg.max_episode_steps + 1
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_testbed_reference.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'testbed.reference'`.

- [ ] **Step 3: Implement `reference.py`**

```python
"""
Full-information reference for the testbed's normalised-distance endpoint
(Revision 8 spec §4.2, as amended in §0.6).

Speed envelope: E(x) is the largest speed at x from which braking at the
slowest tier never exceeds a downstream corner limit. It is found by binary
search, with braking feasibility checked by forward simulation. The greedy
reference commands the fastest tier whose next state stays under the
envelope, minus a safety margin.

With noise, the reference is the best, over margins {0,1,2,3}*sigma, of the
mean credited distance over 16 noise draws. This is the standard
forward-backward construction for minimum-time driving under speed limits.
It is a heuristic optimum; the gate report checks that no best-found class
policy beats it by more than 2%.
"""
from __future__ import annotations

import numpy as np

from testbed.dynamics import G, SPEED_TIERS
from testbed.env import TestbedConfig
from testbed.track import make_random_track

DX = 0.1
BRAKE_STEPS = 120
SEARCH_ITERS = 24
TIERS = np.asarray(SPEED_TIERS, dtype=np.float64)


def track_limits(track: np.ndarray, mu: float) -> np.ndarray:
    safe_c = np.where(track > 0, track, 1.0)
    return np.where(track > 0, np.sqrt(mu * G / safe_c), np.inf)


def _braking_is_safe(limits: np.ndarray, x0: np.ndarray, v0: np.ndarray, inertia: float) -> np.ndarray:
    n_cells = limits.shape[0]
    x, v = x0.copy(), v0.copy()
    ok = v <= limits[x.astype(np.int64)]
    a = 1.0 - inertia
    for _ in range(BRAKE_STEPS):
        v = np.maximum(0.0, v + a * (TIERS[0] - v))
        x = np.minimum(x + v, n_cells - 1)
        ok &= v <= limits[x.astype(np.int64)]
    return ok


def speed_envelope(limits: np.ndarray, inertia: float) -> tuple[np.ndarray, np.ndarray]:
    xs = np.arange(0.0, limits.shape[0] - 1, DX)
    top = np.full_like(xs, TIERS[-1] + 0.5)          # headroom for noise
    lo, hi = np.zeros_like(xs), top.copy()
    top_safe = _braking_is_safe(limits, xs, top, inertia)
    for _ in range(SEARCH_ITERS):
        mid = 0.5 * (lo + hi)
        safe = _braking_is_safe(limits, xs, mid, inertia)
        lo = np.where(safe, mid, lo)
        hi = np.where(safe, hi, mid)
    return xs, np.where(top_safe, top, lo)


def _envelope_at(xs: np.ndarray, E: np.ndarray, xq: np.ndarray) -> np.ndarray:
    i = np.clip((xq / DX).astype(np.int64), 0, len(xs) - 1)
    j = np.minimum(i + 1, len(xs) - 1)
    return np.minimum(E[i], E[j])


def greedy_actions(limits, xs, E, x, v, inertia, margin) -> np.ndarray:
    n_cells = limits.shape[0]
    a = 1.0 - inertia
    act = np.zeros(x.shape[0], dtype=np.int64)
    chosen = np.zeros(x.shape[0], dtype=bool)
    for k in range(len(TIERS) - 1, -1, -1):
        v2 = np.maximum(0.0, v + a * (TIERS[k] - v))
        x2 = np.minimum(x + v2, n_cells - 1)
        ok = ~chosen & (v2 + margin <= _envelope_at(xs, E, x2))
        act = np.where(ok, k, act)
        chosen |= ok
    return act


def reference_distance(cfg: TestbedConfig, episode_seed: int, n_noise: int = 16,
                       margins: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0)) -> float:
    track = make_random_track(np.random.default_rng([episode_seed, 0]), cfg.length,
                              cfg.mean_corner_spacing, limit_range=tuple(cfg.limit_range),
                              first_severe_corner_at=cfg.first_severe_corner_at, mu=cfg.mu)
    limits = track_limits(track, cfg.mu)
    xs, E = speed_envelope(limits, cfg.inertia)
    sigma, T, a = cfg.speed_noise_sigma, cfg.max_episode_steps, 1.0 - cfg.inertia
    if sigma > 0:
        noise = np.stack([np.random.default_rng([episode_seed, 2, i]).normal(0.0, sigma, T)
                          for i in range(n_noise)])
        margin_values = [m * sigma for m in margins]
    else:
        noise, margin_values = np.zeros((1, T)), [0.0]
    best = 0.0
    for margin in margin_values:
        n = noise.shape[0]
        x, v, alive = np.zeros(n), np.zeros(n), np.ones(n, dtype=bool)
        for t in range(T):
            act = greedy_actions(limits, xs, E, x, v, cfg.inertia, margin)
            v_new = np.maximum(0.0, v + a * (TIERS[act] - v))
            v_new = np.maximum(0.0, v_new + noise[:, t])
            x_new = np.minimum(x + v_new, cfg.length - 1)
            crash = alive & (v_new > limits[x_new.astype(np.int64)])
            x = np.where(alive & ~crash, x_new, x)
            v = v_new
            alive &= ~crash
        best = max(best, float(x.mean()))
    return best


def reference_distances(cfg: TestbedConfig, seeds) -> np.ndarray:
    return np.array([reference_distance(cfg, int(s)) for s in seeds])
```

- [ ] **Step 4: Run the tests**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_testbed_reference.py -v`
Expected: 4 passed. If the no-crash test fails, the envelope is wrong: fix it. Do not add a margin just to make the test pass.

- [ ] **Step 5: Commit**

```bash
git add deepracer/testbed/reference.py tests/test_testbed_reference.py
git commit -m "feat(testbed): speed-envelope full-information reference for the normalised endpoint"
```

---

### Task 8: The ceiling optimiser — vectorised PPO for each observation class

**Files:**
- Create: `deepracer/testbed/ceiling.py`
- Test: `tests/test_testbed_ceiling.py`

**Interfaces:**
- Consumes: `VecTestbed` (Task 6); `MLPActorCritic`; `src.ppo_core.PPOConfig`, `compute_gae` and `ppo_update`. `compute_gae` works unchanged on `(T, B)` tensors, with `last_value`/`last_done` of shape `(B,)`.
- Produces:
  - `CLASSES: dict[str, dict]` with keys `blind_k1, repeated_k4, shuffled_k4, ordered_k2, ordered_k3, ordered_k4, sighted_k1`. Each value is a dict with `num_frames, stack_mode, include_velocity`.
  - `OptimizerConfig` (a dataclass: `total_steps=100_000_000, n_envs=1024, rollout=128, lr=3e-4, ent_start=0.01, ent_end=0.0, epochs=4, minibatch=4096, gamma=0.99, lam=0.95, clip=0.2, hidden=64`)
  - `SMOKE_OPTIMIZER` (a tiny instance)
  - `train_class_policy(cfg, cls, opt, seed) -> MLPActorCritic`
  - `evaluate_class_policy(cfg, cls, agent, eval_seeds, greedy) -> np.ndarray`, giving credited distances in `eval_seeds` order
  - `knn_r2(X, y, k=10, folds=5, rng=None) -> float`
  - `speed_decoding_r2(cfg, cls, agent, seeds, n_points=4000) -> float`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_testbed_ceiling.py
import numpy as np
import pytest
import torch

from testbed.ceiling import (CLASSES, SMOKE_OPTIMIZER, evaluate_class_policy, knn_r2,
                             speed_decoding_r2, train_class_policy)
from testbed.env import TestbedConfig, required_length
from testbed.reference import reference_distances


def _v8(**kw):
    base = dict(random_track=True, texture_period=4.0, ray_scale=0.1, reward='delta',
                cap_mode='timeout', max_episode_steps=100, num_rays=12, mean_corner_spacing=40.0)
    base.update(kw)
    base['length'] = required_length(base['max_episode_steps'], base['num_rays'])
    return TestbedConfig(**base)


def test_class_table_matches_the_spec():
    assert set(CLASSES) == {'blind_k1', 'repeated_k4', 'shuffled_k4', 'ordered_k2',
                            'ordered_k3', 'ordered_k4', 'sighted_k1'}
    assert CLASSES['repeated_k4'] == dict(num_frames=4, stack_mode='repeated', include_velocity=False)
    assert CLASSES['sighted_k1']['include_velocity'] is True


def test_knn_r2_is_near_one_for_a_function_and_near_zero_for_noise():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 3))
    assert knn_r2(X, X[:, 0], rng=rng) > 0.9
    assert abs(knn_r2(X, rng.normal(size=2000), rng=rng)) < 0.2     # kNN on noise sits near -1/k


@pytest.mark.parametrize('cls', ['blind_k1', 'shuffled_k4', 'sighted_k1'])
def test_smoke_training_and_evaluation_run_for_each_class(cls):
    torch.set_num_threads(1)
    cfg = _v8()
    agent = train_class_policy(cfg, cls, SMOKE_OPTIMIZER, seed=0)
    d_greedy = evaluate_class_policy(cfg, cls, agent, list(range(900, 916)), greedy=True)
    assert d_greedy.shape == (16,) and np.all(d_greedy >= 0)
    np.testing.assert_array_equal(
        d_greedy, evaluate_class_policy(cfg, cls, agent, list(range(900, 916)), greedy=True))


def test_blind_speed_decoding_is_weaker_than_sighted():
    torch.set_num_threads(1)
    cfg = _v8(speed_noise_sigma=0.02)
    blind = train_class_policy(cfg, 'blind_k1', SMOKE_OPTIMIZER, seed=0)
    sighted = train_class_policy(cfg, 'sighted_k1', SMOKE_OPTIMIZER, seed=0)
    seeds = list(range(700, 764))
    assert speed_decoding_r2(cfg, 'blind_k1', blind, seeds) < speed_decoding_r2(cfg, 'sighted_k1', sighted, seeds)


@pytest.mark.slow
def test_optimiser_learns_the_sighted_class_on_an_easy_track():
    # Review Focus 3: the optimiser must be able to find a good policy where one exists
    from dataclasses import replace
    from testbed.ceiling import OptimizerConfig
    torch.set_num_threads(4)
    cfg = _v8(max_episode_steps=200, mean_corner_spacing=80.0)
    opt = replace(OptimizerConfig(), total_steps=5_000_000, n_envs=256)
    agent = train_class_policy(cfg, 'sighted_k1', opt, seed=0)
    seeds = list(range(800, 864))
    d = evaluate_class_policy(cfg, 'sighted_k1', agent, seeds, greedy=True)
    assert np.mean(d / reference_distances(cfg, seeds)) > 0.85
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_testbed_ceiling.py -m "not slow" -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'testbed.ceiling'`.

- [ ] **Step 3: Implement `ceiling.py`**

```python
"""
Observation-class ceilings for the instrument-validity gate (Revision 8 spec
§4.2, as amended in §0.6).

For each class of observation, find the best stochastic policy with a
large-budget vectorised PPO optimiser (1,024 environments, 100M steps,
entropy annealed to zero). These are best-found LOWER bounds. A weak
optimiser would understate a class's ceiling, and for the blind class that
biases gate G1 toward a false pass. The gate therefore requires the SAME
optimiser to clear G2 (ordered k=2) and G3 (sighted) on the neighbouring
classes (see gates.py).

The optimiser uses the study's PPO core (compute_gae and ppo_update run
unchanged on (T, B) batches), but not the study's hyperparameters: it is an
instrument, not an arm.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import torch
from torch.distributions import Categorical

from src.ppo_core import PPOConfig, compute_gae, ppo_update
from testbed.env import TestbedConfig
from testbed.policy import MLPActorCritic
from testbed.vec_sim import VecTestbed

CLASSES: dict[str, dict] = {
    'blind_k1': dict(num_frames=1, stack_mode='ordered', include_velocity=False),
    'repeated_k4': dict(num_frames=4, stack_mode='repeated', include_velocity=False),
    'shuffled_k4': dict(num_frames=4, stack_mode='shuffled', include_velocity=False),
    'ordered_k2': dict(num_frames=2, stack_mode='ordered', include_velocity=False),
    'ordered_k3': dict(num_frames=3, stack_mode='ordered', include_velocity=False),
    'ordered_k4': dict(num_frames=4, stack_mode='ordered', include_velocity=False),
    'sighted_k1': dict(num_frames=1, stack_mode='ordered', include_velocity=True),
}
TRAIN_SEED_BASE = 1_000_000_000      # training tracks; evaluation tracks come from the caller


@dataclass(frozen=True)
class OptimizerConfig:
    total_steps: int = 100_000_000
    n_envs: int = 1024
    rollout: int = 128
    lr: float = 3e-4
    ent_start: float = 0.01
    ent_end: float = 0.0
    epochs: int = 4
    minibatch: int = 4096
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    hidden: int = 64


SMOKE_OPTIMIZER = OptimizerConfig(total_steps=16_384, n_envs=64, rollout=64, minibatch=1024)


def _vec(cfg, cls, n_envs, seeds, auto_reset, rng):
    return VecTestbed(cfg, n_envs, seeds, auto_reset=auto_reset, rng=rng, **CLASSES[cls])


def train_class_policy(cfg: TestbedConfig, cls: str, opt: OptimizerConfig, seed: int) -> MLPActorCritic:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = _vec(cfg, cls, opt.n_envs, itertools.count(TRAIN_SEED_BASE + seed * 100_000_000), True, rng)
    agent = MLPActorCritic(env.obs_dim, 3, hidden=opt.hidden)
    optimizer = torch.optim.Adam(agent.parameters(), lr=opt.lr, eps=1e-5)
    T, B = opt.rollout, opt.n_envs
    n_updates = max(1, opt.total_steps // (T * B))
    obs = torch.tensor(env.observe())
    next_done = torch.zeros(B)
    for update in range(n_updates):
        frac = update / max(1, n_updates - 1)
        optimizer.param_groups[0]['lr'] = opt.lr * (1.0 - frac)
        ent = opt.ent_start + (opt.ent_end - opt.ent_start) * frac
        buf = {k: [] for k in ('obs', 'actions', 'logprobs', 'rewards', 'dones', 'values')}
        for _ in range(T):
            with torch.no_grad():
                action, logp, _, value = agent.get_action_and_value(obs)
            nobs, rew, crashed, trunc, final_obs, _ = env.step(action.numpy())
            rew = torch.tensor(rew, dtype=torch.float32)
            if trunc.any():                       # time-out: bootstrap through the cap
                with torch.no_grad():
                    v_final = agent.get_value(torch.tensor(final_obs[trunc])).reshape(-1)
                rew[torch.tensor(trunc)] += opt.gamma * v_final
            for k, val in (('obs', obs), ('actions', action), ('logprobs', logp),
                           ('rewards', rew), ('dones', next_done), ('values', value.reshape(-1))):
                buf[k].append(val)
            obs = torch.tensor(nobs)
            next_done = torch.tensor(crashed | trunc, dtype=torch.float32)
        with torch.no_grad():
            last_value = agent.get_value(obs).reshape(-1)
        stacked = {k: torch.stack(v) for k, v in buf.items()}
        adv, ret = compute_gae(stacked['rewards'], stacked['values'], stacked['dones'],
                               last_value, next_done, opt.gamma, opt.lam)
        flat = {
            'obs': stacked['obs'].reshape(T * B, -1), 'actions': stacked['actions'].reshape(-1),
            'logprobs': stacked['logprobs'].reshape(-1), 'advantages': adv.reshape(-1),
            'returns': ret.reshape(-1), 'values': stacked['values'].reshape(-1),
        }
        ppo_update(agent, optimizer, flat, PPOConfig(
            clip_coef=opt.clip, ent_coef=ent, vf_coef=0.5, max_grad_norm=0.5,
            num_epochs=opt.epochs, minibatch_size=opt.minibatch))
    return agent


def _act(agent, obs, greedy, gen):
    with torch.no_grad():
        logits = agent.actor(agent._encode(torch.tensor(obs)))
    if greedy:
        return logits.argmax(-1).numpy()
    return Categorical(logits=logits).sample(generator=gen).numpy() if gen is not None \
        else Categorical(logits=logits).sample().numpy()


def evaluate_class_policy(cfg, cls, agent, eval_seeds, greedy: bool) -> np.ndarray:
    torch.manual_seed(12345)
    env = _vec(cfg, cls, len(eval_seeds), iter(eval_seeds), False, np.random.default_rng(12345))
    obs = env.observe()
    while env.active.any():
        obs, *_ = env.step(_act(agent, obs, greedy, None))
    return env.dist.copy()


def knn_r2(X, y, k: int = 10, folds: int = 5, rng=None) -> float:
    rng = rng if rng is not None else np.random.default_rng(0)
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    idx = rng.permutation(len(y))
    pred = np.empty_like(y, dtype=float)
    for fold in np.array_split(idx, folds):
        train = np.setdiff1d(idx, fold)
        sq = (X ** 2).sum(1)
        d = sq[fold, None] + sq[None, train] - 2.0 * X[fold] @ X[train].T   # no (n, m, D) tensor
        nn = np.argpartition(d, k, axis=1)[:, :k]
        pred[fold] = y[train][nn].mean(1)
    return float(1.0 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def speed_decoding_r2(cfg, cls, agent, seeds, n_points: int = 4000) -> float:
    """How well the class's own observation predicts the true speed, over
    states its best policy visits (spec §4.2 item 3)."""
    torch.manual_seed(54321)
    rng = np.random.default_rng(54321)
    env = _vec(cfg, cls, len(seeds), iter(seeds), False, rng)
    X, y = [], []
    obs = env.observe()
    while env.active.any():
        live = env.active.copy()
        X.append(obs[live]); y.append(env.v[live].copy())
        obs, *_ = env.step(_act(agent, obs, False, None))
    X, y = np.concatenate(X), np.concatenate(y)
    take = rng.choice(len(y), size=min(n_points, len(y)), replace=False)
    return knn_r2(X[take].astype(np.float64), y[take], rng=rng)
```

- [ ] **Step 4: Run the fast tests**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_testbed_ceiling.py -m "not slow" -v`
Expected: 6 passed. Then run the slow test once and record its time and result in the report: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_testbed_ceiling.py -m slow -v`. If the slow test fails, report DONE_WITH_CONCERNS with the number. Don't tune the threshold.

- [ ] **Step 5: Commit**

```bash
git add deepracer/testbed/ceiling.py tests/test_testbed_ceiling.py
git commit -m "feat(testbed): vectorised PPO ceiling optimiser, class evaluation and speed-decoding R^2"
```

---

### Task 9: Gate logic and the ceiling-search CLI

**Files:**
- Create: `deepracer/testbed/gates.py`, `deepracer/testbed/ceiling_search.py`
- Test: `tests/test_testbed_gates.py`

**Interfaces:**
- Produces:
  - `gates.BASE_V8: dict`
  - `gates.v8_config(**overrides) -> TestbedConfig`
  - `gates.SEARCH_GRID: list[dict]`, in declared order
  - `gates.THRESHOLDS: dict`
  - `gates.evaluate_gates(c: dict) -> dict`. `c` has the keys `blind_k1, repeated_k4, ordered_k2, sighted_k1, blind_k1_inertia0, r2_blind_k1, r2_repeated_k4`. The result has the keys `G1`–`G5` and `passed`.
  - `gates.t5_predictions(ceilings_by_inertia: dict[float, dict]) -> dict[float, str]`
  - `gates.config_id(overrides) -> str`
- CLI `python deepracer/testbed/ceiling_search.py [--smoke --out DIR] [--workers N]` writes:
  - `deepracer/sweeps/rev8/ceiling/<config_id>.json`
  - `results/ceiling_search.csv`
  - either `results/ceiling_gate_adopted.json` (containing `overrides`, `ceilings`, `r2`, `t5_ceilings`, `t5_predictions`, `max_class_over_reference`), or `results/ceiling_gate_blocked.json` with exit code 1

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_testbed_gates.py
import json

import pytest

from testbed.gates import (SEARCH_GRID, THRESHOLDS, config_id, evaluate_gates,
                           t5_predictions, v8_config)


def _c(**kw):
    base = dict(blind_k1=0.6, repeated_k4=0.61, ordered_k2=0.95, sighted_k1=0.96,
                blind_k1_inertia0=0.97, r2_blind_k1=0.1, r2_repeated_k4=0.12)
    base.update(kw)
    return base


def test_search_grid_is_the_declared_order():
    assert len(SEARCH_GRID) == 12
    assert SEARCH_GRID[0] == dict(speed_noise_sigma=0.01, mean_corner_spacing=80.0, num_rays=12)
    assert SEARCH_GRID[1] == dict(speed_noise_sigma=0.01, mean_corner_spacing=80.0, num_rays=16)
    assert SEARCH_GRID[2] == dict(speed_noise_sigma=0.01, mean_corner_spacing=40.0, num_rays=12)
    assert SEARCH_GRID[-1] == dict(speed_noise_sigma=0.04, mean_corner_spacing=40.0, num_rays=16)


def test_thresholds_are_the_spec_values():
    assert THRESHOLDS == dict(G1_blind_max=0.75, G2_k2_min=0.90, G3_sighted_min=0.90,
                              G4_ceiling_tol=0.03, G4_r2_tol=0.05, G5_inertia0_min=0.90)


def test_all_gates_pass_on_a_valid_instrument():
    assert evaluate_gates(_c())['passed'] is True


@pytest.mark.parametrize('field,value,gate', [
    ('blind_k1', 0.76, 'G1'), ('ordered_k2', 0.89, 'G2'), ('sighted_k1', 0.89, 'G3'),
    ('repeated_k4', 0.64, 'G4'), ('r2_repeated_k4', 0.2, 'G4'), ('blind_k1_inertia0', 0.89, 'G5'),
])
def test_each_gate_fails_on_its_own_criterion(field, value, gate):
    g = evaluate_gates(_c(**{field: value}))
    assert g[gate] is False and g['passed'] is False


def test_t5_prediction_rule():
    got = t5_predictions({0.0: dict(blind_k1=0.95, ordered_k4=0.96),
                          0.75: dict(blind_k1=0.85, ordered_k4=0.91),
                          0.96: dict(blind_k1=0.60, ordered_k4=0.95)})
    assert got == {0.0: 'absent', 0.75: 'descriptive', 0.96: 'present'}


def test_v8_config_applies_the_length_rule_and_base():
    cfg = v8_config(num_rays=16)
    assert cfg.length == 480 + 16 + 2 and cfg.random_track and cfg.cap_mode == 'timeout'
    assert config_id(SEARCH_GRID[0]) == 'sigma0.01_spacing80_rays12'


@pytest.mark.slow
def test_smoke_search_writes_its_outputs(tmp_path):
    from testbed import ceiling_search
    code = ceiling_search.main(['--smoke', '--out', str(tmp_path), '--workers', '2'])
    rows = (tmp_path / 'ceiling_search.csv').read_text().splitlines()
    assert rows[0].startswith('config_id,') and len(rows) >= 2
    raw = json.loads(next((tmp_path / 'raw').glob('*.json')).read_text())
    assert {'ceilings', 'r2', 'gates', 'reference_mean'} <= set(raw)
    assert code in (0, 1)
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_testbed_gates.py -m "not slow" -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'testbed.gates'`.

- [ ] **Step 3: Implement `gates.py`**

```python
"""
Instrument-validity gate for the Revision 8 testbed (spec §4.2): the declared
search grid, G1-G5, and the T5 predictions derived from ceilings.

Why a best-found blind ceiling can be trusted for G1: the ceilings are
lower bounds from one optimiser (ceiling.py). If that optimiser were too
weak it would understate every class. G1 (blind <= 0.75) would then pass
falsely, but G2 (ordered k=2 >= 0.90) and G3 (sighted >= 0.90) would fail,
because they need the same optimiser to find near-optimal policies on the
neighbouring classes. A passing gate therefore certifies the optimiser too.
"""
from __future__ import annotations

from testbed.env import TestbedConfig, required_length
from testbed.observation import NUM_RAYS

BASE_V8: dict = dict(
    random_track=True, texture_period=4.0, ray_scale=0.1, reward='delta', cap_mode='timeout',
    max_episode_steps=400, inertia=0.96, limit_range=(0.55, 1.15),
    include_velocity=False, num_frames=1,
)
THRESHOLDS: dict = dict(G1_blind_max=0.75, G2_k2_min=0.90, G3_sighted_min=0.90,
                        G4_ceiling_tol=0.03, G4_r2_tol=0.05, G5_inertia0_min=0.90)
# Lexicographic: smallest sigma, then widest spacing, then fewest rays (spec §4.2).
SEARCH_GRID: list[dict] = [
    dict(speed_noise_sigma=s, mean_corner_spacing=sp, num_rays=r)
    for s in (0.01, 0.02, 0.04) for sp in (80.0, 40.0) for r in (12, 16)
]
T5_INERTIAS: tuple[float, ...] = (0.0, 0.75, 0.96)
T5_PRESENT_GAP, T5_ABSENT_GAP = 0.10, 0.03


def v8_config(**overrides) -> TestbedConfig:
    d = {**BASE_V8, **overrides}
    d['limit_range'] = tuple(d['limit_range'])
    d['length'] = required_length(d['max_episode_steps'], d.get('num_rays', NUM_RAYS))
    return TestbedConfig(**d)


def config_id(overrides: dict) -> str:
    return (f"sigma{overrides['speed_noise_sigma']:g}_spacing{overrides['mean_corner_spacing']:g}"
            f"_rays{overrides['num_rays']}")


def evaluate_gates(c: dict) -> dict:
    t = THRESHOLDS
    g = {
        'G1': c['blind_k1'] <= t['G1_blind_max'],
        'G2': c['ordered_k2'] >= t['G2_k2_min'],
        'G3': c['sighted_k1'] >= t['G3_sighted_min'],
        'G4': (abs(c['repeated_k4'] - c['blind_k1']) <= t['G4_ceiling_tol']
               and abs(c['r2_repeated_k4'] - c['r2_blind_k1']) <= t['G4_r2_tol']),
        'G5': c['blind_k1_inertia0'] >= t['G5_inertia0_min'],
    }
    g = {k: bool(v) for k, v in g.items()}
    g['passed'] = all(g.values())
    return g


def t5_predictions(ceilings_by_inertia: dict) -> dict:
    out = {}
    for inertia, c in ceilings_by_inertia.items():
        gap = c['ordered_k4'] - c['blind_k1']
        out[inertia] = ('present' if gap >= T5_PRESENT_GAP
                        else 'absent' if gap < T5_ABSENT_GAP else 'descriptive')
    return out
```

- [ ] **Step 4: Implement `ceiling_search.py`**

```python
"""
Revision 8 ceiling search (spec §4.2): walks the declared grid in order and
adopts the first configuration that passes G1-G5. If none passes, it reports
BLOCKED. The grid is never extended.

    python deepracer/testbed/ceiling_search.py [--workers 4]
    python deepracer/testbed/ceiling_search.py --smoke --out /tmp/x   # tests

Resumable: each configuration's raw result is cached, and skipped when present.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent          # deepracer/
_REPO = _ROOT.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from testbed.gates import (SEARCH_GRID, T5_INERTIAS, config_id, evaluate_gates,  # noqa: E402
                           t5_predictions, v8_config)

EVAL_SEED_BASE = 900_000_000
N_EVAL = 1024
OPT_SEEDS = (0, 1)
GATE_JOBS = ('blind_k1', 'repeated_k4', 'ordered_k2', 'sighted_k1')
EXTRA_JOBS = ('shuffled_k4', 'ordered_k3', 'ordered_k4')


def _job(args):
    """One (class, inertia, optimiser seed) training and evaluation. Returns
    normalised ceilings (sampled and greedy) and R^2."""
    overrides, cls, inertia, opt_seed, n_eval, smoke = args
    import numpy as np
    import torch
    torch.set_num_threads(2)
    from testbed.ceiling import (SMOKE_OPTIMIZER, OptimizerConfig, evaluate_class_policy,
                                 speed_decoding_r2, train_class_policy)
    from testbed.reference import reference_distances
    cfg = v8_config(**overrides, inertia=inertia)
    opt = SMOKE_OPTIMIZER if smoke else OptimizerConfig()
    seeds = list(range(EVAL_SEED_BASE, EVAL_SEED_BASE + n_eval))
    ref = reference_distances(cfg, seeds)
    agent = train_class_policy(cfg, cls, opt, seed=opt_seed)
    out = {}
    for greedy in (False, True):
        d = evaluate_class_policy(cfg, cls, agent, seeds, greedy=greedy)
        out['greedy' if greedy else 'sampled'] = float(np.mean(d / ref))
    out['r2'] = speed_decoding_r2(cfg, cls, agent, seeds[: min(256, n_eval)])
    out['reference_mean'] = float(ref.mean())
    return (cls, inertia, opt_seed, out, asdict(opt))


def _ceilings(overrides, jobs, workers, n_eval, smoke):
    """jobs: list of (cls, inertia). Returns {(cls, inertia): best}, {(cls, inertia): r2 of best}, raw."""
    tasks = [(overrides, cls, inertia, s, n_eval, smoke) for cls, inertia in jobs for s in OPT_SEEDS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_job, tasks))
    best, r2, raw, ref_mean = {}, {}, [], {}
    for cls, inertia, s, out, opt in results:
        raw.append(dict(cls=cls, inertia=inertia, opt_seed=s, **out, optimizer=opt))
        value = max(out['sampled'], out['greedy'])
        key = (cls, inertia)
        if key not in best or value > best[key]:
            best[key], r2[key] = value, out['r2']
        ref_mean[inertia] = out['reference_mean']
    return best, r2, raw, ref_mean


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--out', default=None)
    a = p.parse_args(argv)
    out = Path(a.out) if a.out else _REPO / 'results'
    raw_dir = (out / 'raw') if a.out else _ROOT / 'sweeps' / 'rev8' / 'ceiling'
    raw_dir.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    grid = SEARCH_GRID[:1] if a.smoke else SEARCH_GRID
    n_eval = 32 if a.smoke else N_EVAL
    csv_path = out / 'ceiling_search.csv'
    fields = ['config_id', 'blind_k1', 'repeated_k4', 'ordered_k2', 'sighted_k1',
              'blind_k1_inertia0', 'r2_blind_k1', 'r2_repeated_k4', 'G1', 'G2', 'G3', 'G4', 'G5', 'passed']
    rows = []
    for overrides in grid:
        cid = config_id(overrides)
        path = raw_dir / f'{cid}.json'
        if path.exists():
            rec = json.loads(path.read_text())
        else:
            jobs = [(c, 0.96) for c in GATE_JOBS] + [('blind_k1', 0.0)]
            best, r2, raw, ref_mean = _ceilings(overrides, jobs, a.workers, n_eval, a.smoke)
            c = {cls: best[(cls, 0.96)] for cls in GATE_JOBS}
            c.update(blind_k1_inertia0=best[('blind_k1', 0.0)],
                     r2_blind_k1=r2[('blind_k1', 0.96)], r2_repeated_k4=r2[('repeated_k4', 0.96)])
            rec = dict(config_id=cid, overrides=overrides, ceilings=c,
                       r2={k[0]: v for k, v in r2.items() if k[1] == 0.96},
                       gates=evaluate_gates(c), reference_mean=ref_mean, raw=raw)
            path.write_text(json.dumps(rec, indent=2))
        rows.append({'config_id': cid, **rec['ceilings'], **rec['gates']})
        print(f"{cid}: {rec['gates']}")
        if rec['gates']['passed']:
            break
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    if not rows[-1]['passed']:
        (out / 'ceiling_gate_blocked.json').write_text(json.dumps({'evaluated': rows}, indent=2))
        print('BLOCKED: no configuration in the declared grid passes G1-G5 (spec §4.2). STOP.')
        return 1
    rec = json.loads((raw_dir / f"{rows[-1]['config_id']}.json").read_text())
    overrides = rec['overrides']
    extra = [(c, 0.96) for c in EXTRA_JOBS] + [(c, i) for i in T5_INERTIAS if i != 0.96
                                              for c in ('blind_k1', 'ordered_k4')]
    extra = [j for j in extra if j != ('blind_k1', 0.0)]
    best, r2, raw, _ = _ceilings(overrides, extra, a.workers, n_eval, a.smoke)
    ceilings = dict(rec['ceilings'], **{c: best[(c, 0.96)] for c in EXTRA_JOBS})
    t5 = {i: dict(blind_k1=(rec['ceilings']['blind_k1'] if i == 0.96 else
                            rec['ceilings']['blind_k1_inertia0'] if i == 0.0 else best[('blind_k1', i)]),
                  ordered_k4=best[('ordered_k4', i)]) for i in T5_INERTIAS}
    adopted = dict(overrides=overrides, ceilings=ceilings,
                   r2=dict(rec['r2'], **{k[0]: v for k, v in r2.items() if k[1] == 0.96}),
                   t5_ceilings={str(i): v for i, v in t5.items()},
                   t5_predictions={str(i): v for i, v in t5_predictions(t5).items()},
                   max_class_over_reference=max(ceilings[c] for c in GATE_JOBS + EXTRA_JOBS),
                   reference_check_ok=max(ceilings[c] for c in GATE_JOBS + EXTRA_JOBS) <= 1.02,
                   raw_extra=raw)
    (out / 'ceiling_gate_adopted.json').write_text(json.dumps(adopted, indent=2))
    print(f"ADOPTED {rows[-1]['config_id']}; max class/reference = {adopted['max_class_over_reference']:.3f}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
```

- [ ] **Step 5: Run the tests**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_testbed_gates.py -m "not slow" -v`, then the slow smoke once: `-m slow tests/test_testbed_gates.py`.
Expected: 11 fast tests pass. The smoke test passes and writes into `tmp_path` only.

- [ ] **Step 6: Commit**

```bash
git add deepracer/testbed/gates.py deepracer/testbed/ceiling_search.py tests/test_testbed_gates.py
git commit -m "feat(testbed): G1-G5 gate logic and the declared-order ceiling search"
```

---

### Task 10: Run the ceiling search (compute)

This task runs compute. It adds no new code.

**Files:**
- Create (generated): `deepracer/sweeps/rev8/ceiling/*.json`, `results/ceiling_search.csv`, and either `results/ceiling_gate_adopted.json` or `results/ceiling_gate_blocked.json`.

- [ ] **Step 1: Launch the search in the background, logging to a file**

```bash
mkdir -p deepracer/logs && ~/miniconda3/envs/deepracer/bin/python deepracer/testbed/ceiling_search.py --workers 4 > deepracer/logs/rev8_ceiling_search.log 2>&1
```

Each configuration takes about 20–40 minutes, and there are at most 12. The search is resumable: if it is interrupted, re-run the same command.

- [ ] **Step 2: Read the outcome**

Run: `cat results/ceiling_search.csv; tail -5 deepracer/logs/rev8_ceiling_search.log`

- **ADOPTED:** go to Step 3.
- **BLOCKED:** commit the outputs (Step 3) and **stop the plan**. Report BLOCKED with the CSV. Do not change the grid, the thresholds or the environment.

- [ ] **Step 3: Commit the outputs**

```bash
git add deepracer/sweeps/rev8/ceiling results/ceiling_search.csv results/ceiling_gate_*.json
git commit -m "results(testbed): Revision 8 ceiling search"
```

If `reference_check_ok` is false in the adopted file, report it: a class beat the reference by more than 2%. That is a finding. Do not tune anything to remove it.

---

### Task 11: The normalised endpoint and the learnability gate

**Files:**
- Create: `deepracer/testbed/endpoint.py`, `deepracer/testbed/learnability_gate.py`
- Test: `tests/test_testbed_endpoint.py`

**Interfaces:**
- Consumes: `reference_distances` (Task 7); `TrainResult.episode_distances` and `.episode_track_seeds` (Task 5); `final_window_indices`; `results/ceiling_gate_adopted.json` (Task 10).
- Produces:
  - `endpoint.final_window_normalized_distance(result, cfg, total_timesteps, fraction=0.1) -> float`
  - The CLI `python deepracer/testbed/learnability_gate.py [--workers 5]`. It writes `deepracer/sweeps/rev8/learnability/b<budget>_seed<s>.json` and `results/learnability_gate.json`, which contains `budget`, `per_seed`, `mean`, `ceiling`, `threshold`, `passed` and `tried`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_testbed_endpoint.py
import numpy as np
import pytest

from testbed.endpoint import final_window_normalized_distance
from testbed.env import TestbedConfig, required_length
from testbed.reference import reference_distance
from testbed.train import TrainResult


def _cfg():
    return TestbedConfig(random_track=True, texture_period=4.0, ray_scale=0.1, reward='delta',
                         cap_mode='timeout', max_episode_steps=100, num_rays=12,
                         mean_corner_spacing=40.0, length=required_length(100, 12))


def test_endpoint_is_the_mean_per_track_ratio_over_the_final_step_window():
    cfg = _cfg()
    r = TrainResult()
    for i, (end, dist, seed) in enumerate([(100, 50.0, 1), (950, 60.0, 2), (1000, 30.0, 3)]):
        r.episode_lengths.append(10); r.episode_end_steps.append(end)
        r.episode_distances.append(dist); r.episode_track_seeds.append(seed)
    got = final_window_normalized_distance(r, cfg, total_timesteps=1000, fraction=0.1)
    expected = np.mean([60.0 / reference_distance(cfg, 2), 30.0 / reference_distance(cfg, 3)])
    assert got == pytest.approx(expected)


def test_endpoint_refuses_legacy_episodes_without_track_seeds():
    r = TrainResult()
    r.episode_lengths.append(10); r.episode_end_steps.append(10)
    r.episode_distances.append(5.0); r.episode_track_seeds.append(None)
    with pytest.raises(ValueError):
        final_window_normalized_distance(r, _cfg(), total_timesteps=10)
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_testbed_endpoint.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'testbed.endpoint'`.

- [ ] **Step 3: Implement `endpoint.py`**

```python
"""
The Revision 8 testbed primary endpoint (spec §4.1): normalised distance,
meaning an episode's credited distance divided by the full-information
reference distance on the same track. It is averaged over the episodes that
end in the final 10% of training steps.
"""
from __future__ import annotations

import numpy as np

from testbed.env import TestbedConfig
from testbed.reference import reference_distances
from testbed.train import TrainResult, final_window_indices


def final_window_normalized_distance(result: TrainResult, cfg: TestbedConfig,
                                     total_timesteps: int, fraction: float = 0.1) -> float:
    idx = final_window_indices(result, fraction=fraction, total_timesteps=total_timesteps)
    seeds = [result.episode_track_seeds[i] for i in idx]
    if any(s is None for s in seeds):
        raise ValueError('normalised distance needs Revision 8 random-track episodes (track_seed)')
    dist = np.array([result.episode_distances[i] for i in idx])
    return float(np.mean(dist / reference_distances(cfg, seeds)))
```

- [ ] **Step 4: Implement `learnability_gate.py`**

```python
"""
Revision 8 learnability gate (spec §4.3). PPO with the study's v2
hyperparameters (the train() defaults) trains the SIGHTED k=1 arm of the
adopted configuration at budgets 1M, 2M and 4M, in order, 5 seeds each. The
smallest budget whose seed-mean endpoint is >= 0.70 x the sighted ceiling
becomes the production budget. If 4M fails: STOP, BLOCKED.

Only the sighted arm is trained here. No blind, stacked, repeated or
shuffled arm may train before prereg-v8.

    python deepracer/testbed/learnability_gate.py [--workers 5]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_REPO = _ROOT.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

BUDGETS = (1_000_000, 2_000_000, 4_000_000)
SEEDS = tuple(range(5))
FRACTION_OF_CEILING = 0.70
RAW = _ROOT / 'sweeps' / 'rev8' / 'learnability'


def _run(args):
    overrides, budget, seed = args
    path = RAW / f'b{budget}_seed{seed}.json'
    if path.exists():
        return json.loads(path.read_text())
    import torch
    torch.set_num_threads(1)
    from testbed.endpoint import final_window_normalized_distance
    from testbed.gates import v8_config
    from testbed.train import train
    cfg = v8_config(**overrides, include_velocity=True, num_frames=1)
    t0 = time.time()
    result = train(cfg=cfg, total_timesteps=budget, seed=seed)
    rec = dict(budget=budget, seed=seed, overrides=overrides,
               endpoint=final_window_normalized_distance(result, cfg, budget),
               episodes=len(result.episode_lengths), wall_clock_seconds=time.time() - t0)
    RAW.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.tmp'); tmp.write_text(json.dumps(rec, indent=2)); tmp.rename(path)
    return rec


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=5)
    a = p.parse_args(argv)
    adopted = json.loads((_REPO / 'results' / 'ceiling_gate_adopted.json').read_text())
    ceiling = adopted['ceilings']['sighted_k1']
    threshold = FRACTION_OF_CEILING * ceiling
    tried = []
    for budget in BUDGETS:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            recs = list(pool.map(_run, [(adopted['overrides'], budget, s) for s in SEEDS]))
        per_seed = [r['endpoint'] for r in recs]
        mean = sum(per_seed) / len(per_seed)
        tried.append(dict(budget=budget, per_seed=per_seed, mean=mean))
        print(f'budget {budget:,}: mean endpoint {mean:.3f} (threshold {threshold:.3f})')
        if mean >= threshold:
            out = dict(budget=budget, per_seed=per_seed, mean=mean, ceiling=ceiling,
                       threshold=threshold, passed=True, tried=tried)
            (_REPO / 'results' / 'learnability_gate.json').write_text(json.dumps(out, indent=2))
            return 0
    out = dict(budget=None, ceiling=ceiling, threshold=threshold, passed=False, tried=tried)
    (_REPO / 'results' / 'learnability_gate.json').write_text(json.dumps(out, indent=2))
    print('BLOCKED: sighted PPO did not reach 0.70 x ceiling by 4M steps (spec §4.3). STOP.')
    return 1


if __name__ == '__main__':
    sys.exit(main())
```

- [ ] **Step 5: Run the tests, then commit the code**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_testbed_endpoint.py -v` and then the fast suite.
Expected: 2 passed, and the suite is green.

```bash
git add deepracer/testbed/endpoint.py deepracer/testbed/learnability_gate.py tests/test_testbed_endpoint.py
git commit -m "feat(testbed): normalised-distance endpoint and the learnability gate"
```

- [ ] **Step 6: Run the gate (compute), then commit the results**

```bash
~/miniconda3/envs/deepracer/bin/python deepracer/testbed/learnability_gate.py --workers 5 > deepracer/logs/rev8_learnability.log 2>&1
```

Expected: 20–80 minutes. If it exits 1 (BLOCKED), commit the results and **stop the plan**.

```bash
git add deepracer/sweeps/rev8/learnability results/learnability_gate.json
git commit -m "results(testbed): Revision 8 learnability gate"
```

---

### Task 12: Testbed seed count from a power analysis

**Files:**
- Create: `analysis/testbed_power.py`
- Test: `tests/test_testbed_power.py`

**Interfaces:**
- Consumes: `results/learnability_gate.json` (`per_seed`).
- Produces:
  - `seeds_for_power(sd, delta=0.10, alpha=0.05, family_size=5, power=0.80, floor=10, cap=20) -> int`
  - `results/testbed_power.json`, containing `sd`, `n_raw`, `n`, `delta`, `alpha`, `family_size` and `power`. **Plan 4 copies `n` into `protocol.yaml`.**

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_testbed_power.py
from analysis.testbed_power import seeds_for_power


def test_known_values_with_floor_and_cap():
    assert seeds_for_power(0.05) == 10          # n_raw = 7  -> floor
    assert seeds_for_power(0.08) == 18          # n_raw = 18
    assert seeds_for_power(0.10) == 20          # n_raw = 27 -> cap


def test_monotone_in_sd():
    assert seeds_for_power(0.06) <= seeds_for_power(0.07) <= seeds_for_power(0.09)
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_testbed_power.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement**

```python
"""
Testbed seed count (Revision 8 spec §4.5, amended in §0.6).

Two-sample normal approximation for 80% power to detect a 0.10
normalised-distance difference at alpha = 0.05 / 5 (Holm's first step for
T3, the largest testbed family). The between-seed SD comes from the sighted
learnability runs. The result is floored at 10 and capped at 20.

    python analysis/testbed_power.py
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _n_raw(sd, delta, alpha, family_size, power) -> int:
    z = statistics.NormalDist()
    z_a = z.inv_cdf(1 - alpha / family_size / 2)
    z_b = z.inv_cdf(power)
    return math.ceil(2 * ((z_a + z_b) * sd / delta) ** 2)


def seeds_for_power(sd: float, delta: float = 0.10, alpha: float = 0.05, family_size: int = 5,
                    power: float = 0.80, floor: int = 10, cap: int = 20) -> int:
    return min(cap, max(floor, _n_raw(sd, delta, alpha, family_size, power)))


def main() -> None:
    gate = json.loads((REPO / 'results' / 'learnability_gate.json').read_text())
    if not gate.get('passed'):
        raise SystemExit('learnability gate did not pass; no seed count to compute')
    sd = statistics.stdev(gate['per_seed'])
    out = dict(sd=sd, n_raw=_n_raw(sd, 0.10, 0.05, 5, 0.80), n=seeds_for_power(sd),
               delta=0.10, alpha=0.05, family_size=5, power=0.80, source='results/learnability_gate.json')
    (REPO / 'results' / 'testbed_power.json').write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == '__main__':
    main()
```

- [ ] **Step 4: Run the tests, run the analysis, and commit**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_testbed_power.py -v` and then `~/miniconda3/envs/deepracer/bin/python analysis/testbed_power.py`.
Expected: 2 passed, then the printed dict.

```bash
git add analysis/testbed_power.py tests/test_testbed_power.py results/testbed_power.json
git commit -m "analysis: testbed seed count from the learnability-gate variance"
```

---

### Task 13: The Revision 8 grid behind the pre-registration guard

**Files:**
- Modify: `deepracer/testbed/sweep.py`
- Test: `tests/test_testbed_sweep_v8.py`

**Interfaces:**
- Consumes:
  - `v8_config` (Task 9)
  - `final_window_normalized_distance` (Task 11)
  - `results/ceiling_gate_adopted.json`, `learnability_gate.json`, `testbed_power.json`
- Produces:
  - `sweep.RESULTS_DIR`
  - `sweep.v8_inputs() -> tuple[dict, int, tuple[int, ...]]`
  - `sweep.GRIDS_V8` with keys `T2v8, T3v8, T4v8, T5v8`
  - `sweep.assert_preregistered()`
  - Run records for random-track configs gain `normalized_distance`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_testbed_sweep_v8.py
import json
import subprocess

import pytest

import testbed.sweep as sweep


@pytest.fixture
def results(tmp_path, monkeypatch):
    (tmp_path / 'ceiling_gate_adopted.json').write_text(json.dumps(
        {'overrides': dict(speed_noise_sigma=0.02, mean_corner_spacing=40.0, num_rays=12)}))
    (tmp_path / 'learnability_gate.json').write_text(json.dumps({'budget': 2_000_000, 'passed': True}))
    (tmp_path / 'testbed_power.json').write_text(json.dumps({'n': 12}))
    monkeypatch.setattr(sweep, 'RESULTS_DIR', tmp_path)
    return tmp_path


def test_v8_grids_have_the_spec_arms_and_the_power_seed_count(results):
    counts = {name: len(fn()) for name, fn in sweep.GRIDS_V8.items()}
    assert counts == {'T2v8': 4 * 12, 'T3v8': 5 * 12, 'T4v8': 3 * 12, 'T5v8': 6 * 12}
    t3 = {cell for cell, cfg, seed in sweep.GRIDS_V8['T3v8']()}
    assert t3 == {'sighted_k1', 'gru_k1', 'ordered_k4', 'repeated_k4', 'shuffled_k4'}
    cfg = sweep.GRIDS_V8['T3v8']()[0][1]
    assert cfg.random_track and cfg.speed_noise_sigma == 0.02 and cfg.cap_mode == 'timeout'


def test_repeated_arm_uses_the_repeated_stack(results):
    arms = {cell: cfg for cell, cfg, _ in sweep.GRIDS_V8['T3v8']()}
    assert arms['repeated_k4'].stack_mode == 'repeated' and arms['repeated_k4'].num_frames == 4


def test_t4_places_the_severe_corner(results):
    corners = sorted({cfg.first_severe_corner_at for _, cfg, _ in sweep.GRIDS_V8['T4v8']()})
    assert corners == [100, 150, 200]


def test_guard_refuses_without_the_prereg_tag(monkeypatch):
    def fake_run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, stdout='', stderr='')
    monkeypatch.setattr(sweep.subprocess, 'run', fake_run)
    with pytest.raises(SystemExit, match='prereg-v8'):
        sweep.assert_preregistered()


def test_guard_refuses_when_head_does_not_descend_from_the_tag(monkeypatch):
    def fake_run(cmd, **kw):
        if 'tag' in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout='prereg-v8\n', stderr='')
        return subprocess.CompletedProcess(cmd, 1, stdout='', stderr='')
    monkeypatch.setattr(sweep.subprocess, 'run', fake_run)
    with pytest.raises(SystemExit, match='descend'):
        sweep.assert_preregistered()
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_testbed_sweep_v8.py -v`
Expected: FAIL with `AttributeError: module 'testbed.sweep' has no attribute 'GRIDS_V8'`.

- [ ] **Step 3: Implement (append to `sweep.py`, and adjust `_run_one`, `build_jobs` and `main`)**

Add `import subprocess` to the imports. Then append after `GRIDS = {...}`:

```python
# ---------------------------------------------------------------------------
# Revision 8 (spec §4.4). The configuration, budget and seed count come from
# the committed gate outputs, never from constants here. The grid refuses to
# run (only --dry-run works) until the prereg-v8 tag exists and HEAD
# descends from it.
RESULTS_DIR = _TESTBED_ROOT.parent / 'results'


def v8_inputs() -> tuple[dict, int, tuple[int, ...]]:
    overrides = json.loads((RESULTS_DIR / 'ceiling_gate_adopted.json').read_text())['overrides']
    budget = json.loads((RESULTS_DIR / 'learnability_gate.json').read_text())['budget']
    n = json.loads((RESULTS_DIR / 'testbed_power.json').read_text())['n']
    return overrides, int(budget), tuple(range(int(n)))


def _v8_cells(cell_id: str, extra: dict) -> list[tuple[str, TestbedConfig, int]]:
    from testbed.gates import v8_config
    overrides, _, seeds = v8_inputs()
    return [(cell_id, v8_config(**overrides, **extra), s) for s in seeds]


def grid_v8_t2():
    return [c for k in (1, 2, 3, 4) for c in _v8_cells(f'k{k}', dict(num_frames=k))]


def grid_v8_t3():
    arms = {
        'sighted_k1': dict(num_frames=1, include_velocity=True),
        'gru_k1': dict(num_frames=1, policy='gru'),
        'ordered_k4': dict(num_frames=4),
        'repeated_k4': dict(num_frames=4, stack_mode='repeated'),
        'shuffled_k4': dict(num_frames=4, stack_mode='shuffled'),
    }
    return [c for cell, extra in arms.items() for c in _v8_cells(cell, extra)]


def grid_v8_t4():
    return [c for fs in (100, 150, 200)
            for c in _v8_cells(f'severe{fs}', dict(num_frames=1, first_severe_corner_at=fs))]


def grid_v8_t5():
    return [c for inertia in (0.0, 0.75, 0.96) for k in (1, 4)
            for c in _v8_cells(f'inertia{inertia}_k{k}', dict(inertia=inertia, num_frames=k))]


GRIDS_V8 = {'T2v8': grid_v8_t2, 'T3v8': grid_v8_t3, 'T4v8': grid_v8_t4, 'T5v8': grid_v8_t5}


def assert_preregistered() -> None:
    tag = subprocess.run(['git', 'tag', '--list', 'prereg-v8'], capture_output=True, text=True,
                         cwd=_TESTBED_ROOT.parent)
    if 'prereg-v8' not in tag.stdout.split():
        raise SystemExit('Revision 8 grid refused: tag prereg-v8 does not exist (spec §3: freeze first).')
    anc = subprocess.run(['git', 'merge-base', '--is-ancestor', 'prereg-v8', 'HEAD'],
                         capture_output=True, text=True, cwd=_TESTBED_ROOT.parent)
    if anc.returncode != 0:
        raise SystemExit('Revision 8 grid refused: HEAD does not descend from prereg-v8.')
```

In `_run_one`, after the endpoint statistics, add a random-track branch:

```python
    if cfg.random_track:
        from testbed.endpoint import final_window_normalized_distance
        record['normalized_distance'] = final_window_normalized_distance(result, cfg, budget, WINDOW_FRACTION)
```

This goes before the record is written, which means the record dict must be built before the branch. Use `dataclasses.asdict(cfg)` for `config` as it is now; for `limit_range`, JSON turns the tuple into a list.

Change `build_jobs` to use `GRIDS_V8` for v8 experiment names:

```python
        grids = GRIDS_V8 if experiment in GRIDS_V8 else GRIDS
        for cell_id, cfg, seed in grids[experiment]():
```

In `main`:
- Add the v8 names to `--experiment` choices: `choices=list(GRIDS) + list(GRIDS_V8) + ['all']`. `'all'` stays the legacy set.
- For the dry-run counts, use the same `grids` selection.
- After the dry-run block, if any requested experiment is in `GRIDS_V8`, call `assert_preregistered()`, and default `args.budget` to `v8_inputs()[1]` unless `--budget` was given explicitly. To tell the two apart, change the argument's default to `None` and fall back to `BUDGET` for legacy experiments.

- [ ] **Step 4: Run the tests, the existing sweep tests and the fast suite**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_testbed_sweep_v8.py tests/test_testbed_sweep.py -v`, then the fast suite.
Expected: all pass.

- [ ] **Step 5: Dry-run check against the real results**

Run: `~/miniconda3/envs/deepracer/bin/python deepracer/testbed/sweep.py --experiment T3v8 --dry-run`
Expected: `T3v8: 5 cells, <5·n> runs`. No training happens and no guard error appears, because the dry-run returns before the guard.

- [ ] **Step 6: Commit**

```bash
git add deepracer/testbed/sweep.py tests/test_testbed_sweep_v8.py
git commit -m "feat(testbed): Revision 8 grid (T2-T5) behind the prereg-v8 guard"
```
