# Testbed Foundations Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the controlled testbed — a minimal racing MDP where velocity is genuinely hidden state — on a PPO implementation shared with the DeepRacer tier, so the observability hypothesis can be tested at 10 seeds per cell instead of 1.

**Architecture:** Extract the environment-agnostic parts of the existing DeepRacer PPO (GAE, the clipped-surrogate update) into `src/ppo_core.py`, leaving `src/run.py` as the DeepRacer-specific rollout loop. Build `testbed/` against that same core: track geometry → inertial dynamics → geometry-only observation → gymnasium environment → MLP actor-critic. Observability, frame depth, inertia and corner distance are configuration, never code paths. Before any of it, run the zero-compute geometry check that could weaken the hypothesis for free.

**Tech Stack:** Python 3.10, PyTorch, gymnasium, numpy, pytest (introduced by this plan; the repo's existing `scripts/test_*.py` assert-scripts are left untouched).

**Spec:** `docs/specs/2026-09-08-observability-plateau-study-design.md`

## Global Constraints

- **One PPO implementation across both tiers.** The testbed must import the same core as DeepRacer. A second algorithm would confound every cross-tier comparison the paper makes (spec §4).
- **Observability, frame depth, inertia and corner distance are configuration, not code paths** (spec §4).
- **Inertia is load-bearing:** `v[t+1] = clip(v[t] + a(action))`. If the commanded tier became the speed instantly, velocity would not be hidden state and the environment would not model the pathology (spec §4).
- **Observation is a function of position only** unless the velocity switch is on. This is the environment's core invariant and is directly tested (spec §4).
- **PPO hyperparameters held at v2 values everywhere:** lr 1.0e-4 annealed, γ 0.99, λ 0.95, clip 0.2, 4 epochs, minibatch 128, 512-step rollouts, grad-norm 0.5, ent_coef 0.015 (spec §5.2).
- **Ordering guard:** the DeepRacer confirmation cells and their predicted outcomes are already fixed in the spec. Nothing in this plan may add, remove or reword them (spec §4).
- **No result is reported without its seed count and endpoint.** The endpoint is mean episodic length over the final 10% of training steps (spec §6).
- Existing DeepRacer behaviour must not change. `DR_NUM_FRAMES` semantics, full-state resume, and the ZMQ recovery path are load-bearing and verified by `scripts/test_frame_stack.py` and `scripts/test_integration.py`.

---

### Task 1: Zero-compute geometry check

Spec §5.3. This runs before any training and could weaken H_obs at zero cost. **Both outcomes are informative** — the task is to compute and report, not to confirm.

The hypothesis predicts the ~34-step plateau corresponds to the first corner whose curvature-limited speed falls below the speed the v1 agent was carrying. This task computes that corner's location from waypoint geometry and compares.

**Files:**
- Create: `analysis/phase2a_geometry_check.py`
- Create: `tests/test_geometry_check.py`
- Create: `tests/__init__.py` (empty)
- Modify: `deepracer/requirements.txt` (add `pytest>=7.4`)

**Interfaces:**
- Consumes: `deepracer/configs/racing_lines/<track>.json` — schema `{track_name, num_waypoints, track_width_estimate, corner_apex_indices, waypoints:[{idx,x,y,heading,target_lane,is_corner}]}`
- Produces:
  - `menger_curvature(p0, p1, p2) -> float` — curvature in 1/m, 0.0 for collinear points
  - `waypoint_curvatures(waypoints) -> np.ndarray` — shape `(n,)`, index-aligned to waypoints
  - `first_limiting_corner(waypoints, cruise_speed, mu) -> int | None` — first waypoint index whose curvature-limited speed is below `cruise_speed`
  - `steps_to_waypoint(idx, n_waypoints, progress_pct, steps) -> float`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_geometry_check.py
import math
import numpy as np
import pytest

from analysis.phase2a_geometry_check import (
    menger_curvature,
    waypoint_curvatures,
    first_limiting_corner,
    steps_to_waypoint,
)


def test_collinear_points_have_zero_curvature():
    assert menger_curvature((0.0, 0.0), (1.0, 0.0), (2.0, 0.0)) == 0.0


def test_circle_curvature_is_inverse_radius():
    # Three points on a circle of radius 2 must give curvature 0.5.
    r = 2.0
    pts = [(r * math.cos(t), r * math.sin(t)) for t in (0.0, 0.4, 0.8)]
    assert menger_curvature(*pts) == pytest.approx(0.5, rel=1e-6)


def test_waypoint_curvatures_are_index_aligned_and_wrap():
    # A closed square-ish loop: curvature array must be one value per waypoint.
    wps = [
        {'idx': i, 'x': x, 'y': y}
        for i, (x, y) in enumerate([(0, 0), (1, 0), (2, 0), (2, 1), (1, 1), (0, 1)])
    ]
    k = waypoint_curvatures(wps)
    assert k.shape == (6,)
    assert k[1] == pytest.approx(0.0, abs=1e-9)   # straight run
    assert k[2] > 0.0                              # the turn


def test_first_limiting_corner_finds_the_earliest_slow_corner():
    # Curvature 0 everywhere except index 3, where radius 0.5 m forces
    # v_max = sqrt(mu * g * r) = sqrt(1.0 * 9.81 * 0.5) = 2.21 m/s.
    # At cruise_speed 1.2 that corner is NOT limiting; at 3.0 it is.
    wps = [{'idx': i, 'x': float(i), 'y': 0.0} for i in range(8)]
    wps[3]['y'] = 0.5
    assert first_limiting_corner(wps, cruise_speed=0.1, mu=1.0) is None
    assert first_limiting_corner(wps, cruise_speed=99.0, mu=1.0) == 3


def test_steps_to_waypoint_converts_via_observed_progress_rate():
    # 111 waypoints, agent reached 12.7% progress in 34 steps.
    # Waypoint 14 is 12.6% of the lap, so it should land at ~33.8 steps.
    assert steps_to_waypoint(14, 111, progress_pct=12.7, steps=34) == pytest.approx(
        33.8, abs=0.5
    )
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd <repo> && python -m pytest tests/test_geometry_check.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'analysis.phase2a_geometry_check'`

- [ ] **Step 3: Write minimal implementation**

```python
# analysis/phase2a_geometry_check.py
"""
Zero-compute geometry check (study design §5.3).

H_obs predicts the v1 plateau's *value*: episodes should end at the first
corner whose curvature-limited speed falls below the speed the agent was
carrying, because a velocity-blind agent cannot decelerate for it.

This script computes that corner's position from track waypoints and compares
it with the observed ~34-step ceiling. No simulator, no training.

Agreement is prior confirmation at no cost. Disagreement weakens H_obs before
a single PACE hour is spent, which is the point of running it first.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

G = 9.81  # m/s^2

# Observed v1 plateau (README, archived run): progress asymptote and the
# episode length it was pinned at.
V1_PLATEAU_PROGRESS_PCT = 12.7
V1_PLATEAU_STEPS = 34.0

# Middle speed tier from configs/agent_params.json; the v1 agent's action
# distribution is not recoverable, so this is swept rather than assumed.
SPEED_TIERS = (0.5, 0.8, 1.2)

# Tyre-road friction is not measurable from the artifacts; swept, not assumed.
MU_RANGE = (0.6, 0.8, 1.0, 1.2)


def menger_curvature(p0, p1, p2) -> float:
    """Curvature (1/m) of the circle through three points; 0.0 if collinear."""
    (x0, y0), (x1, y1), (x2, y2) = p0, p1, p2
    area2 = abs((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0))
    a = math.dist((x0, y0), (x1, y1))
    b = math.dist((x1, y1), (x2, y2))
    c = math.dist((x2, y2), (x0, y0))
    if a == 0.0 or b == 0.0 or c == 0.0:
        return 0.0
    return 2.0 * area2 / (a * b * c) if area2 > 0.0 else 0.0


def waypoint_curvatures(waypoints) -> np.ndarray:
    """Curvature at each waypoint, wrapping around the closed track."""
    pts = [(float(w['x']), float(w['y'])) for w in waypoints]
    n = len(pts)
    return np.array(
        [menger_curvature(pts[(i - 1) % n], pts[i], pts[(i + 1) % n]) for i in range(n)]
    )


def limit_speeds(waypoints, mu: float) -> np.ndarray:
    """Curvature-limited cornering speed at each waypoint: v = sqrt(mu*g*r)."""
    k = waypoint_curvatures(waypoints)
    with np.errstate(divide='ignore'):
        radius = np.where(k > 0.0, 1.0 / np.maximum(k, 1e-12), np.inf)
    return np.sqrt(mu * G * radius)


def first_limiting_corner(waypoints, cruise_speed: float, mu: float):
    """First waypoint index whose limit speed is below cruise_speed."""
    limits = limit_speeds(waypoints, mu)
    below = np.flatnonzero(limits < cruise_speed)
    return int(below[0]) if below.size else None


def steps_to_waypoint(
    idx: int, n_waypoints: int, progress_pct: float, steps: float
) -> float:
    """Convert a waypoint index into steps, using the observed progress rate."""
    lap_fraction_pct = 100.0 * idx / n_waypoints
    steps_per_pct = steps / progress_pct
    return lap_fraction_pct * steps_per_pct


def main() -> None:
    track_path = (
        Path(__file__).resolve().parents[1]
        / 'deepracer/configs/racing_lines/reInvent2019_wide.json'
    )
    track = json.loads(track_path.read_text())
    wps = track['waypoints']
    n = track['num_waypoints']

    print(f"track: {track['track_name']}  waypoints: {n}")
    print(
        f"observed v1 plateau: {V1_PLATEAU_STEPS:.0f} steps at "
        f"{V1_PLATEAU_PROGRESS_PCT}% progress\n"
    )
    print(f"{'cruise':>7} {'mu':>5} {'corner idx':>11} {'predicted steps':>16}")
    print('-' * 44)
    for cruise in SPEED_TIERS:
        for mu in MU_RANGE:
            idx = first_limiting_corner(wps, cruise_speed=cruise, mu=mu)
            if idx is None:
                print(f'{cruise:>7} {mu:>5} {"none":>11} {"—":>16}')
                continue
            pred = steps_to_waypoint(idx, n, V1_PLATEAU_PROGRESS_PCT, V1_PLATEAU_STEPS)
            print(f'{cruise:>7} {mu:>5} {idx:>11} {pred:>16.1f}')

    print(
        '\nRead this against the observed 34 steps. Agreement for a plausible\n'
        '(cruise, mu) is prior support for H_obs; if no plausible combination\n'
        'lands near 34, that weakens H_obs and belongs in the paper.'
    )


if __name__ == '__main__':
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd <repo> && python -m pytest tests/test_geometry_check.py -v`
Expected: PASS, 5 tests

- [ ] **Step 5: Run the check and record the result**

Run: `cd <repo> && python analysis/phase2a_geometry_check.py | tee docs/geometry_check_result.txt`

Read the table. Record the finding in `DONE_STATE.md` §12 under **Observed**, tagged `[observed]` with this script as its source, stating plainly whether a plausible `(cruise, mu)` lands near 34 steps. **If none does, say so** — that is a real result and the paper reports it. Do not adjust `MU_RANGE` or `SPEED_TIERS` to manufacture agreement; if the ranges are genuinely wrong, say why in the commit message.

- [ ] **Step 6: Commit**

```bash
cd <repo>
git add tests/__init__.py tests/test_geometry_check.py \
        analysis/phase2a_geometry_check.py docs/geometry_check_result.txt \
        deepracer/requirements.txt DONE_STATE.md
git commit -m "Add zero-compute geometry check for the plateau's predicted value"
```

---

### Task 2: Extract the environment-agnostic PPO core

The testbed and DeepRacer must share one PPO implementation (Global Constraints). GAE and the clipped-surrogate update are pure functions of tensors; the rollout loop is environment-specific. That is the seam.

**Files:**
- Create: `deepracer/src/ppo_core.py`
- Create: `tests/test_ppo_core.py`
- Modify: `deepracer/src/run.py` — replace the inline GAE and update block with calls to the core

**Interfaces:**
- Consumes: nothing from earlier tasks
- Produces:
  - `compute_gae(rewards, values, dones, last_value, last_done, gamma, gae_lambda) -> (advantages, returns)` — all args `torch.Tensor` of shape `(T,)` except `last_value`/`last_done` (scalars); returns two `(T,)` tensors
  - `PPOConfig(clip_coef, ent_coef, vf_coef, max_grad_norm, num_epochs, minibatch_size)` — dataclass
  - `ppo_update(agent, optimizer, batch, cfg) -> dict[str, float]` where `batch` is a dict with keys `obs, actions, logprobs, advantages, returns`; returns `{'policy_loss','value_loss','entropy','approx_kl','clipfrac'}`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ppo_core.py
import torch
import pytest

from src.ppo_core import compute_gae, ppo_update, PPOConfig


def test_gae_on_a_two_step_episode_matches_hand_computation():
    # r = [1, 2], v = [0.5, 0.5], no dones, bootstrap value 0, gamma .9, lam .8
    # delta_1 = 2 + .9*0 - .5      = 1.5      -> adv_1 = 1.5
    # delta_0 = 1 + .9*.5 - .5     = 0.95     -> adv_0 = .95 + .9*.8*1.5 = 2.03
    adv, ret = compute_gae(
        rewards=torch.tensor([1.0, 2.0]),
        values=torch.tensor([0.5, 0.5]),
        dones=torch.tensor([0.0, 0.0]),
        last_value=torch.tensor(0.0),
        last_done=torch.tensor(0.0),
        gamma=0.9,
        gae_lambda=0.8,
    )
    assert adv[1].item() == pytest.approx(1.5, abs=1e-6)
    assert adv[0].item() == pytest.approx(2.03, abs=1e-6)
    # returns = advantages + values
    assert ret[0].item() == pytest.approx(2.53, abs=1e-6)


def test_gae_stops_bootstrapping_across_a_terminal_step():
    # done at index 1 means step 0 must not bootstrap through it.
    adv, _ = compute_gae(
        rewards=torch.tensor([1.0, 2.0]),
        values=torch.tensor([0.5, 0.5]),
        dones=torch.tensor([0.0, 1.0]),
        last_value=torch.tensor(0.0),
        last_done=torch.tensor(0.0),
        gamma=0.9,
        gae_lambda=0.8,
    )
    # delta_0 = 1 + .9*.5*(1-done_1) - .5 = 1 - .5 = 0.5, and no lambda carry
    assert adv[0].item() == pytest.approx(0.5, abs=1e-6)


class _TinyAgent(torch.nn.Module):
    """Minimal actor-critic with the interface ppo_update requires."""
    def __init__(self):
        super().__init__()
        self.actor = torch.nn.Linear(3, 2)
        self.critic = torch.nn.Linear(3, 1)

    def get_action_and_value(self, x, action=None):
        logits = self.actor(x)
        dist = torch.distributions.Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(x)


def test_ppo_update_returns_finite_losses_and_changes_parameters():
    torch.manual_seed(0)
    agent = _TinyAgent()
    before = agent.actor.weight.detach().clone()
    optimizer = torch.optim.Adam(agent.parameters(), lr=1e-2)
    n = 8
    batch = {
        'obs': torch.randn(n, 3),
        'actions': torch.randint(0, 2, (n,)),
        'logprobs': torch.randn(n),
        'advantages': torch.randn(n),
        'returns': torch.randn(n),
    }
    cfg = PPOConfig(
        clip_coef=0.2, ent_coef=0.015, vf_coef=0.5, max_grad_norm=0.5,
        num_epochs=2, minibatch_size=4,
    )
    stats = ppo_update(agent, optimizer, batch, cfg)
    for key in ('policy_loss', 'value_loss', 'entropy', 'approx_kl', 'clipfrac'):
        assert key in stats
        assert torch.isfinite(torch.tensor(stats[key]))
    assert not torch.allclose(before, agent.actor.weight)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest ../tests/test_ppo_core.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.ppo_core'`

- [ ] **Step 3: Write minimal implementation**

```python
# deepracer/src/ppo_core.py
"""
Environment-agnostic PPO: GAE and the clipped-surrogate update.

Shared by the DeepRacer tier (src/run.py) and the testbed (testbed/train.py).
A second PPO implementation would confound every cross-tier comparison the
study makes, so this module has no environment imports and must keep none.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class PPOConfig:
    clip_coef: float
    ent_coef: float
    vf_coef: float
    max_grad_norm: float
    num_epochs: int
    minibatch_size: int


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_value: torch.Tensor,
    last_done: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalized advantage estimation over a single rollout of length T."""
    num_steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros((), device=rewards.device, dtype=rewards.dtype)
    for t in reversed(range(num_steps)):
        if t == num_steps - 1:
            next_nonterminal = 1.0 - last_done
            next_value = last_value
        else:
            next_nonterminal = 1.0 - dones[t + 1]
            next_value = values[t + 1]
        delta = rewards[t] + gamma * next_value * next_nonterminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
        advantages[t] = last_gae
    return advantages, advantages + values


def ppo_update(
    agent: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    cfg: PPOConfig,
) -> dict[str, float]:
    """Clipped-surrogate PPO update. Returns the last minibatch's statistics."""
    batch_size = batch['obs'].shape[0]
    indices = np.arange(batch_size)
    stats: dict[str, float] = {}

    for _ in range(cfg.num_epochs):
        np.random.shuffle(indices)
        for start in range(0, batch_size, cfg.minibatch_size):
            mb = indices[start:start + cfg.minibatch_size]

            _, new_logprob, entropy, new_value = agent.get_action_and_value(
                batch['obs'][mb], batch['actions'][mb]
            )
            log_ratio = new_logprob - batch['logprobs'][mb]
            ratio = log_ratio.exp()

            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean()
                clipfrac = ((ratio - 1.0).abs() > cfg.clip_coef).float().mean()

            mb_adv = batch['advantages'][mb]
            if mb_adv.numel() > 1:
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

            policy_loss = torch.max(
                -mb_adv * ratio,
                -mb_adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef),
            ).mean()
            value_loss = 0.5 * ((new_value.view(-1) - batch['returns'][mb]) ** 2).mean()
            entropy_loss = entropy.mean()

            loss = policy_loss - cfg.ent_coef * entropy_loss + cfg.vf_coef * value_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
            optimizer.step()

            stats = {
                'policy_loss': policy_loss.item(),
                'value_loss': value_loss.item(),
                'entropy': entropy_loss.item(),
                'approx_kl': approx_kl.item(),
                'clipfrac': clipfrac.item(),
            }
    return stats
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd <repo>/deepracer && python -m pytest ../tests/test_ppo_core.py -v`
Expected: PASS, 3 tests

- [ ] **Step 5: Rewire `src/run.py` to use the core**

In `src/run.py`, replace the inline GAE block and the inline epoch/minibatch update loop with:

```python
from src.ppo_core import PPOConfig, compute_gae, ppo_update
```

and, at the point where the rollout ends and `next_obs`/`next_done` hold the bootstrap state:

```python
with torch.no_grad():
    last_value = agent.get_value(next_obs.unsqueeze(0)).squeeze()
advantages, returns = compute_gae(
    rewards=rew_buf, values=val_buf, dones=done_buf,
    last_value=last_value, last_done=next_done,
    gamma=gamma, gae_lambda=gae_lambda,
)
stats = ppo_update(
    agent, optimizer,
    batch={
        'obs': obs_buf, 'actions': act_buf, 'logprobs': logp_buf,
        'advantages': advantages, 'returns': returns,
    },
    cfg=PPOConfig(
        clip_coef=clip_coef, ent_coef=ent_coef, vf_coef=vf_coef,
        max_grad_norm=max_grad_norm, num_epochs=num_epochs,
        minibatch_size=minibatch_size,
    ),
)
for key, value in stats.items():
    writer.add_scalar(f'losses/{key}', value, global_step)
```

Keep every other line of `run.py` — the ZMQ recovery, checkpointing, resume guards and SIGINT handling are load-bearing and out of scope.

- [ ] **Step 6: Verify DeepRacer behaviour is unchanged**

Run: `cd <repo>/deepracer && python scripts/test_frame_stack.py && python -m pytest ../tests/ -v`
Expected: the frame-stack script prints its assertions passing; pytest passes 8 tests.

The full DeepRacer integration path needs a simulator and is verified in the PACE plan, not here.

- [ ] **Step 7: Commit**

```bash
cd <repo>
git add deepracer/src/ppo_core.py deepracer/src/run.py tests/test_ppo_core.py
git commit -m "refactor: extract environment-agnostic PPO core for both study tiers"
```

---

### Task 3: Testbed dynamics

Inertia is what makes velocity hidden state. Setting `inertia=0` must make the commanded tier the speed immediately — that is the T5 falsification condition (spec §5.1), so it is tested here rather than discovered later.

**Files:**
- Create: `deepracer/testbed/__init__.py` (empty)
- Create: `deepracer/testbed/dynamics.py`
- Create: `tests/test_testbed_dynamics.py`

**Interfaces:**
- Consumes: nothing
- Produces:
  - `SPEED_TIERS: tuple[float, ...]` = `(0.5, 0.8, 1.2)`
  - `step_speed(speed, target_speed, inertia, dt=1.0) -> float` — `inertia=0.0` snaps to target; higher values approach it more slowly
  - `is_crash(speed, curvature, mu=1.0, g=9.81) -> bool` — True when `speed` exceeds the curvature-limited speed

- [ ] **Step 1: Write the failing test**

```python
# tests/test_testbed_dynamics.py
import pytest

from testbed.dynamics import SPEED_TIERS, step_speed, is_crash


def test_zero_inertia_snaps_to_the_commanded_tier():
    # The T5 falsification condition: with no inertia the commanded tier IS
    # the speed, so velocity is fully determined by the last action and is no
    # longer hidden state.
    assert step_speed(speed=0.0, target_speed=1.2, inertia=0.0) == pytest.approx(1.2)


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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd <repo>/deepracer && python -m pytest ../tests/test_testbed_dynamics.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'testbed.dynamics'`

- [ ] **Step 3: Write minimal implementation**

```python
# deepracer/testbed/dynamics.py
"""
Longitudinal dynamics for the testbed.

Inertia is the load-bearing design choice (study design §4). With inertia the
car's speed is a function of its own history, so an observation that reports
only position leaves velocity as genuinely hidden state. With inertia = 0 the
commanded tier IS the speed, velocity stops being hidden, and the observability
effect must vanish — which is the T5 falsification condition.
"""
from __future__ import annotations

import math

G: float = 9.81

# Mirrors the three speed tiers of the DeepRacer 15-action space.
SPEED_TIERS: tuple[float, ...] = (0.5, 0.8, 1.2)


def step_speed(
    speed: float, target_speed: float, inertia: float, dt: float = 1.0
) -> float:
    """
    Advance longitudinal speed one step toward the commanded tier.

    inertia = 0.0  -> speed becomes target_speed immediately (no hidden state)
    inertia -> 1.0 -> speed responds ever more slowly
    """
    if not 0.0 <= inertia < 1.0:
        raise ValueError(f'inertia must be in [0, 1), got {inertia}')
    target = max(0.0, float(target_speed))
    alpha = (1.0 - inertia) * dt
    return max(0.0, speed + alpha * (target - speed))


def limit_speed(curvature: float, mu: float = 1.0, g: float = G) -> float:
    """Maximum speed sustainable at this curvature: v = sqrt(mu * g * r)."""
    if curvature <= 0.0:
        return math.inf
    return math.sqrt(mu * g / curvature)


def is_crash(speed: float, curvature: float, mu: float = 1.0, g: float = G) -> bool:
    """True when speed exceeds what the local curvature can sustain."""
    return speed > limit_speed(curvature, mu=mu, g=g)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd <repo>/deepracer && python -m pytest ../tests/test_testbed_dynamics.py -v`
Expected: PASS, 7 tests

- [ ] **Step 5: Commit**

```bash
cd <repo>
git add deepracer/testbed/__init__.py deepracer/testbed/dynamics.py \
        tests/test_testbed_dynamics.py
git commit -m "feat(testbed): inertial speed dynamics and curvature crash limit"
```

---

### Task 4: Track geometry with a placeable first hard corner

T4 varies the distance to the first corner requiring deceleration and predicts the plateau moves with it (spec §5.1). The generator therefore takes that distance as a parameter and guarantees it.

**Files:**
- Create: `deepracer/testbed/track.py`
- Create: `tests/test_testbed_track.py`

**Interfaces:**
- Consumes: `testbed.dynamics.limit_speed`
- Produces:
  - `make_track(length, first_corner_at, corner_radius=0.5, corner_width=3, seed=0) -> np.ndarray` — curvature per track cell, shape `(length,)`
  - `first_limiting_cell(track, speed, mu=1.0) -> int | None`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_testbed_track.py
import numpy as np
import pytest

from testbed.track import make_track, first_limiting_cell
from testbed.dynamics import SPEED_TIERS


def test_track_has_the_requested_length():
    assert make_track(length=100, first_corner_at=40).shape == (100,)


def test_first_hard_corner_sits_where_requested():
    track = make_track(length=100, first_corner_at=40, corner_radius=0.1)
    # The top speed tier cannot survive a 0.5 m radius corner, so the first
    # limiting cell must be the corner we asked for.
    assert first_limiting_cell(track, speed=SPEED_TIERS[-1]) == 40


def test_corner_position_is_controllable():
    for at in (20, 40, 70):
        track = make_track(length=100, first_corner_at=at, corner_radius=0.1)
        assert first_limiting_cell(track, speed=SPEED_TIERS[-1]) == at


def test_approach_to_the_corner_is_straight():
    track = make_track(length=100, first_corner_at=40)
    assert np.all(track[:40] == 0.0)


def test_slow_enough_agent_is_never_limited():
    track = make_track(length=100, first_corner_at=40, corner_radius=5.0)
    # radius 5 m, mu 1.0 -> v_max = 7.0 m/s, far above every tier
    assert first_limiting_cell(track, speed=SPEED_TIERS[-1]) is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd <repo>/deepracer && python -m pytest ../tests/test_testbed_track.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'testbed.track'`

- [ ] **Step 3: Write minimal implementation**

```python
# deepracer/testbed/track.py
"""
Track geometry for the testbed: a 1-D sequence of curvature values.

The first deceleration-requiring corner is placed by parameter, because T4
predicts the plateau's episode length tracks that position (study design §5.1).
Everything before it is straight, so the agent's only reason to fail is that it
arrives too fast.
"""
from __future__ import annotations

import numpy as np

from testbed.dynamics import limit_speed


def make_track(
    length: int,
    first_corner_at: int,
    corner_radius: float = 0.1,
    corner_width: int = 3,
    seed: int = 0,
) -> np.ndarray:
    """
    Curvature per cell. Straight up to `first_corner_at`, then a corner of
    `corner_width` cells at `1 / corner_radius`, then gentle curvature after.

    The default 0.1 m radius gives a limit speed of sqrt(1.0 * 9.81 * 0.1) =
    0.99 m/s, so the top tier (1.2) crashes there and the two lower tiers do
    not. That asymmetry is the task: carry speed for progress, shed it before
    the corner.
    """
    if not 0 < first_corner_at < length:
        raise ValueError(
            f'first_corner_at must be in (0, {length}), got {first_corner_at}'
        )
    rng = np.random.default_rng(seed)
    track = np.zeros(length, dtype=np.float64)
    end = min(length, first_corner_at + corner_width)
    track[first_corner_at:end] = 1.0 / corner_radius
    # Mild, non-limiting curvature after the corner so the track is not a
    # straight line the agent can memorise as "always safe".
    if end < length:
        track[end:] = rng.uniform(0.0, 0.1, size=length - end)
    return track


def first_limiting_cell(track: np.ndarray, speed: float, mu: float = 1.0):
    """First cell whose curvature cannot sustain `speed`."""
    for i, curvature in enumerate(track):
        if speed > limit_speed(float(curvature), mu=mu):
            return i
    return None
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd <repo>/deepracer && python -m pytest ../tests/test_testbed_track.py -v`
Expected: PASS, 5 tests

- [ ] **Step 5: Commit**

```bash
cd <repo>
git add deepracer/testbed/track.py tests/test_testbed_track.py
git commit -m "feat(testbed): track generator with a placeable first hard corner"
```

---

### Task 5: Geometry-only observation with a velocity switch

This is where the environment's core invariant lives: **the observation must be a function of position alone unless the velocity switch is on**. The test for that invariant is the most important test in this plan.

**Files:**
- Create: `deepracer/testbed/observation.py`
- Create: `tests/test_testbed_observation.py`

**Interfaces:**
- Consumes: `testbed.track`
- Produces:
  - `NUM_RAYS: int` = 8
  - `observe(track, position, speed, include_velocity) -> np.ndarray` — shape `(NUM_RAYS,)` or `(NUM_RAYS + 1,)`, dtype float32
  - `observation_dim(include_velocity) -> int`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_testbed_observation.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd <repo>/deepracer && python -m pytest ../tests/test_testbed_observation.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'testbed.observation'`

- [ ] **Step 3: Write minimal implementation**

```python
# deepracer/testbed/observation.py
"""
Observation for the testbed.

Mirrors the DeepRacer sensor situation: cameras and LIDAR report where the car
is, never how fast it is going. Here that is literal — the rays read upcoming
track curvature, a pure function of position. The velocity switch exists so the
same environment can serve the T1/T3 conditions where speed IS observable.
"""
from __future__ import annotations

import numpy as np

NUM_RAYS: int = 8


def observation_dim(include_velocity: bool) -> int:
    return NUM_RAYS + (1 if include_velocity else 0)


def observe(
    track: np.ndarray,
    position: int,
    speed: float,
    include_velocity: bool,
) -> np.ndarray:
    """
    Curvature of the next NUM_RAYS cells ahead, optionally with speed appended.

    Reads past the end of the track as zero curvature (open road), so the
    observation is defined everywhere without wrapping.
    """
    ahead = np.zeros(NUM_RAYS, dtype=np.float64)
    for i in range(NUM_RAYS):
        cell = position + 1 + i
        if cell < track.shape[0]:
            ahead[i] = track[cell]
    if include_velocity:
        ahead = np.concatenate([ahead, [float(speed)]])
    return ahead.astype(np.float32)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd <repo>/deepracer && python -m pytest ../tests/test_testbed_observation.py -v`
Expected: PASS, 5 tests

- [ ] **Step 5: Commit**

```bash
cd <repo>
git add deepracer/testbed/observation.py tests/test_testbed_observation.py
git commit -m "feat(testbed): geometry-only observation with a velocity switch"
```

---

### Task 6: Frame stacking, ordered and shuffled, in one wrapper

Cell E and T3 need a shuffled stack: identical input dimension and parameter count, temporal ordering destroyed. Ordered and shuffled must share one code path so they cannot silently diverge in dimension (spec §7.6).

**Files:**
- Create: `deepracer/src/framestack.py`
- Create: `tests/test_framestack.py`

**Interfaces:**
- Consumes: nothing
- Produces:
  - `StackBuffer(per_frame_dim, num_frames, shuffle=False, rng=None)` with `.reset(frame) -> np.ndarray`, `.step(frame) -> np.ndarray`, `.stacked_dim: int`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_framestack.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd <repo>/deepracer && python -m pytest ../tests/test_framestack.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.framestack'`

- [ ] **Step 3: Write minimal implementation**

```python
# deepracer/src/framestack.py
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd <repo>/deepracer && python -m pytest ../tests/test_framestack.py -v`
Expected: PASS, 6 tests

- [ ] **Step 5: Commit**

```bash
cd <repo>
git add deepracer/src/framestack.py tests/test_framestack.py
git commit -m "feat: shared ordered/shuffled frame stacking for the capacity control"
```

---

### Task 7: The testbed gymnasium environment

Assembles tasks 3-6 behind a standard gymnasium interface, with every study switch as configuration.

**Files:**
- Create: `deepracer/testbed/env.py`
- Create: `tests/test_testbed_env.py`

**Interfaces:**
- Consumes: `testbed.dynamics`, `testbed.track`, `testbed.observation`, `src.framestack.StackBuffer`
- Produces:
  - `TestbedConfig(length=200, first_corner_at=40, corner_radius=0.5, inertia=0.75, include_velocity=False, num_frames=1, shuffle_frames=False, mu=1.0, reward='absolute', seed=0)` — dataclass
  - `RacingTestbedEnv(cfg)` — gymnasium `Env`; `observation_space` is `Box(shape=(observation_dim * num_frames,))`, `action_space` is `Discrete(len(SPEED_TIERS))`
  - `env.reset(seed=None) -> (obs, info)`, `env.step(action) -> (obs, reward, terminated, truncated, info)` with `info['progress_pct']` and, on episode end, `info['episode']['l']` and `info['episode']['r']`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_testbed_env.py
import numpy as np
import pytest

from testbed.env import RacingTestbedEnv, TestbedConfig
from testbed.dynamics import SPEED_TIERS


def test_observation_space_matches_the_configured_switches():
    env = RacingTestbedEnv(TestbedConfig(num_frames=1, include_velocity=False))
    assert env.observation_space.shape == (8,)
    env4 = RacingTestbedEnv(TestbedConfig(num_frames=4, include_velocity=False))
    assert env4.observation_space.shape == (32,)
    env_v = RacingTestbedEnv(TestbedConfig(num_frames=1, include_velocity=True))
    assert env_v.observation_space.shape == (9,)


def test_action_space_is_the_speed_tiers():
    env = RacingTestbedEnv(TestbedConfig())
    assert env.action_space.n == len(SPEED_TIERS)


def test_reset_returns_an_observation_in_the_space():
    env = RacingTestbedEnv(TestbedConfig())
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert info['progress_pct'] == 0.0


def test_always_fast_agent_crashes_at_the_first_hard_corner():
    # The central dynamic: commanding top speed into a 0.5 m corner ends the
    # episode there, and a velocity-blind agent cannot know to do otherwise.
    cfg = TestbedConfig(length=200, first_corner_at=40, inertia=0.0)
    env = RacingTestbedEnv(cfg)
    env.reset(seed=0)
    steps = 0
    terminated = False
    while not terminated and steps < 400:
        _, _, terminated, _, info = env.step(len(SPEED_TIERS) - 1)
        steps += 1
    assert terminated
    # At 1.2 cells/step the corner at cell 40 arrives on step ceil(40/1.2) = 34.
    assert info['episode']['l'] == pytest.approx(34, abs=2)


def test_crash_point_moves_with_the_corner():
    lengths = []
    for at in (20, 60):
        env = RacingTestbedEnv(
            TestbedConfig(length=200, first_corner_at=at, inertia=0.0)
        )
        env.reset(seed=0)
        terminated = False
        info = {}
        while not terminated:
            _, _, terminated, _, info = env.step(len(SPEED_TIERS) - 1)
        lengths.append(info['episode']['l'])
    # 20/1.2 = 17 steps vs 60/1.2 = 50 steps.
    assert lengths[1] > lengths[0] + 20


def test_slow_agent_survives_the_corner():
    cfg = TestbedConfig(length=60, first_corner_at=40, inertia=0.0)
    env = RacingTestbedEnv(cfg)
    env.reset(seed=0)
    terminated = truncated = False
    while not (terminated or truncated):
        _, _, terminated, truncated, info = env.step(0)   # slowest tier
    assert truncated and not terminated   # finished the track, did not crash


def test_seeding_is_reproducible():
    a = RacingTestbedEnv(TestbedConfig(seed=7)); obs_a, _ = a.reset(seed=7)
    b = RacingTestbedEnv(TestbedConfig(seed=7)); obs_b, _ = b.reset(seed=7)
    np.testing.assert_array_equal(obs_a, obs_b)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd <repo>/deepracer && python -m pytest ../tests/test_testbed_env.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'testbed.env'`

- [ ] **Step 3: Write minimal implementation**

```python
# deepracer/testbed/env.py
"""
The controlled testbed: a minimal racing MDP that manufactures the DeepRacer
pathology on purpose (study design §4).

Every study switch — velocity observability, frame depth, shuffling, inertia,
corner distance, reward form — is configuration on TestbedConfig, never a code
path, so a cell is a config and nothing else varies between cells.
"""
from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.framestack import StackBuffer
from testbed.dynamics import SPEED_TIERS, is_crash, step_speed
from testbed.observation import observation_dim, observe
from testbed.track import make_track


@dataclass
class TestbedConfig:
    length: int = 200
    first_corner_at: int = 40
    corner_radius: float = 0.1
    inertia: float = 0.75
    include_velocity: bool = False
    num_frames: int = 1
    shuffle_frames: bool = False
    mu: float = 1.0
    reward: str = 'absolute'     # 'absolute' (v2 form) or 'ratio' (v1 form)
    seed: int = 0


class RacingTestbedEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, cfg: TestbedConfig):
        super().__init__()
        if cfg.reward not in ('absolute', 'ratio'):
            raise ValueError(f"reward must be 'absolute' or 'ratio', got {cfg.reward}")
        self.cfg = cfg
        self._per_frame_dim = observation_dim(cfg.include_velocity)
        self._rng = np.random.default_rng(cfg.seed)
        self._stack = StackBuffer(
            per_frame_dim=self._per_frame_dim,
            num_frames=cfg.num_frames,
            shuffle=cfg.shuffle_frames,
            rng=self._rng,
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self._stack.stacked_dim,), dtype=np.float32,
        )
        self.action_space = spaces.Discrete(len(SPEED_TIERS))
        self._track = make_track(
            length=cfg.length,
            first_corner_at=cfg.first_corner_at,
            corner_radius=cfg.corner_radius,
            seed=cfg.seed,
        )
        self._position_f = 0.0
        self._position = 0
        self._speed = 0.0
        self._steps = 0
        self._return = 0.0

    def _frame(self) -> np.ndarray:
        return observe(
            self._track, self._position, self._speed, self.cfg.include_velocity
        )

    def _progress_pct(self) -> float:
        return 100.0 * self._position / self.cfg.length

    def reset(self, seed: int | None = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self._stack.rng = self._rng
        self._position_f = 0.0
        self._position = 0
        self._speed = 0.0
        self._steps = 0
        self._return = 0.0
        obs = self._stack.reset(self._frame())
        return obs, {'progress_pct': 0.0}

    def _reward(self) -> float:
        progress = self._progress_pct() / 100.0
        if self.cfg.reward == 'ratio':
            # v1 form: min(1, 2p/t), the reward the report blamed.
            return float(min(1.0, (progress / max(self._steps, 1)) * 200.0))
        return float(progress)

    def step(self, action: int):
        self._steps += 1
        self._speed = step_speed(
            speed=self._speed,
            target_speed=SPEED_TIERS[int(action)],
            inertia=self.cfg.inertia,
        )
        # Distance covered scales with speed, so carrying speed earns progress
        # and the agent faces a real trade-off against the corner. Advancing a
        # fixed cell per step would make the slowest tier trivially optimal and
        # velocity irrelevant — there would be no pathology left to study.
        self._position_f = min(
            self._position_f + self._speed, float(self.cfg.length - 1)
        )
        self._position = int(self._position_f)

        curvature = float(self._track[self._position])
        terminated = is_crash(self._speed, curvature, mu=self.cfg.mu)
        truncated = (not terminated) and self._position >= self.cfg.length - 1

        reward = 0.0 if terminated else self._reward()
        self._return += reward

        obs = self._stack.step(self._frame())
        info: dict = {'progress_pct': self._progress_pct()}
        if terminated or truncated:
            info['episode'] = {'l': self._steps, 'r': self._return}
        return obs, reward, terminated, truncated, info
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd <repo>/deepracer && python -m pytest ../tests/test_testbed_env.py -v`
Expected: PASS, 7 tests

- [ ] **Step 5: Commit**

```bash
cd <repo>
git add deepracer/testbed/env.py tests/test_testbed_env.py
git commit -m "feat(testbed): gymnasium env with every study switch as configuration"
```

---

### Task 8: MLP actor-critic for the testbed

The DeepRacer encoder is image-specific and cannot read an 8-ray vector. The testbed needs its own network, exposing exactly the interface `ppo_core.ppo_update` consumes.

**Files:**
- Create: `deepracer/testbed/policy.py`
- Create: `tests/test_testbed_policy.py`

**Interfaces:**
- Consumes: `src.ppo_core` (interface contract only)
- Produces:
  - `MLPActorCritic(obs_dim, n_actions, hidden=256)` with `get_value(x)`, `get_action_and_value(x, action=None)`, `get_action(x)` — the same four methods `PPOAgent` exposes

- [ ] **Step 1: Write the failing test**

```python
# tests/test_testbed_policy.py
import torch

from testbed.policy import MLPActorCritic


def test_forward_shapes_match_the_ppo_core_contract():
    net = MLPActorCritic(obs_dim=8, n_actions=3)
    x = torch.randn(5, 8)
    action, logprob, entropy, value = net.get_action_and_value(x)
    assert action.shape == (5,)
    assert logprob.shape == (5,)
    assert entropy.shape == (5,)
    assert value.shape == (5, 1)


def test_passing_actions_back_returns_their_logprobs():
    torch.manual_seed(0)
    net = MLPActorCritic(obs_dim=8, n_actions=3)
    x = torch.randn(4, 8)
    action, logprob, _, _ = net.get_action_and_value(x)
    _, logprob_again, _, _ = net.get_action_and_value(x, action)
    torch.testing.assert_close(logprob, logprob_again)


def test_get_value_returns_one_value_per_row():
    net = MLPActorCritic(obs_dim=9, n_actions=3)
    assert net.get_value(torch.randn(6, 9)).shape == (6, 1)


def test_parameter_count_is_independent_of_frame_ordering():
    # Ordered and shuffled stacks have the same obs_dim, so the capacity
    # control really does control for capacity.
    a = MLPActorCritic(obs_dim=32, n_actions=3)
    b = MLPActorCritic(obs_dim=32, n_actions=3)
    assert sum(p.numel() for p in a.parameters()) == sum(
        p.numel() for p in b.parameters()
    )
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd <repo>/deepracer && python -m pytest ../tests/test_testbed_policy.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'testbed.policy'`

- [ ] **Step 3: Write minimal implementation**

```python
# deepracer/testbed/policy.py
"""
MLP actor-critic for the testbed.

Exposes exactly the interface src/ppo_core.py consumes, and the same four
methods as src/agents.py PPOAgent, so both tiers drive one PPO implementation.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from src.transforms import initialize


class MLPActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 256):
        super().__init__()
        self.trunk = nn.Sequential(
            initialize(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
        )
        self.actor = nn.Sequential(
            initialize(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            initialize(nn.Linear(hidden, n_actions), std=0.01),
        )
        self.critic = nn.Sequential(
            initialize(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            initialize(nn.Linear(hidden, 1), std=1.0),
        )

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return self.trunk(x)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(self._encode(x))

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor = None):
        latent = self._encode(x)
        dist = Categorical(logits=self.actor(latent))
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(latent)

    def get_action(self, x: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            dist = Categorical(logits=self.actor(self._encode(x)))
            return dist.sample().cpu().numpy()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd <repo>/deepracer && python -m pytest ../tests/test_testbed_policy.py -v`
Expected: PASS, 4 tests

- [ ] **Step 5: Commit**

```bash
cd <repo>
git add deepracer/testbed/policy.py tests/test_testbed_policy.py
git commit -m "feat(testbed): MLP actor-critic on the shared PPO interface"
```

---

### Task 9: Training loop, and the learning test that proves the testbed works

The plan's acceptance gate. A testbed that cannot learn when velocity IS observable is broken, and every later result would be meaningless — so that is the test.

**Files:**
- Create: `deepracer/testbed/train.py`
- Create: `tests/test_testbed_train.py`

**Interfaces:**
- Consumes: `testbed.env.RacingTestbedEnv`, `testbed.policy.MLPActorCritic`, `src.ppo_core`
- Produces:
  - `TrainResult(episode_lengths, episode_returns, global_steps)` — dataclass, lists index-aligned by completed episode
  - `train(cfg, total_timesteps, seed, num_steps=512, learning_rate=1e-4, anneal_lr=True, gamma=0.99, gae_lambda=0.95, log_dir=None) -> TrainResult`
  - `final_window_mean_length(result, fraction=0.1) -> float` — the study's pre-declared primary endpoint (spec §6)

- [ ] **Step 1: Write the failing test**

```python
# tests/test_testbed_train.py
import pytest

from testbed.env import TestbedConfig
from testbed.train import train, final_window_mean_length


def test_short_run_completes_and_records_episodes():
    result = train(
        cfg=TestbedConfig(length=100, first_corner_at=30),
        total_timesteps=2048, seed=0,
    )
    assert result.global_steps == 2048
    assert len(result.episode_lengths) > 0
    assert len(result.episode_lengths) == len(result.episode_returns)


def test_primary_endpoint_averages_the_final_window():
    result = train(
        cfg=TestbedConfig(length=100, first_corner_at=30),
        total_timesteps=2048, seed=0,
    )
    endpoint = final_window_mean_length(result, fraction=0.1)
    assert endpoint > 0
    assert endpoint == pytest.approx(
        sum(result.episode_lengths[-max(1, len(result.episode_lengths) // 10):])
        / max(1, len(result.episode_lengths) // 10),
        rel=1e-6,
    )


def test_agent_learns_when_velocity_is_observable():
    # THE acceptance gate for the whole testbed. With speed in the observation
    # the task is a straightforward MDP, so episodes must get longer. If this
    # fails, no result from this environment means anything.
    cfg = TestbedConfig(
        length=300, first_corner_at=60, include_velocity=True, num_frames=1
    )
    result = train(cfg=cfg, total_timesteps=60_000, seed=0)
    first = result.episode_lengths[:20]
    last = result.episode_lengths[-20:]
    assert sum(last) / len(last) > sum(first) / len(first) + 5


def test_seeds_are_reproducible():
    a = train(cfg=TestbedConfig(length=100, first_corner_at=30),
              total_timesteps=2048, seed=3)
    b = train(cfg=TestbedConfig(length=100, first_corner_at=30),
              total_timesteps=2048, seed=3)
    assert a.episode_lengths == b.episode_lengths
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd <repo>/deepracer && python -m pytest ../tests/test_testbed_train.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'testbed.train'`

- [ ] **Step 3: Write minimal implementation**

```python
# deepracer/testbed/train.py
"""
PPO training on the testbed, driving src/ppo_core.py.

Hyperparameters default to the v2 values held constant across the whole study
(study design §5.2) so a testbed cell differs from a DeepRacer cell only in the
environment, never in the algorithm.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from src.ppo_core import PPOConfig, compute_gae, ppo_update
from testbed.env import RacingTestbedEnv, TestbedConfig
from testbed.policy import MLPActorCritic


@dataclass
class TrainResult:
    episode_lengths: list[int] = field(default_factory=list)
    episode_returns: list[float] = field(default_factory=list)
    global_steps: int = 0


def final_window_mean_length(result: TrainResult, fraction: float = 0.1) -> float:
    """
    The study's pre-declared primary endpoint (§6): mean episodic length over
    the final `fraction` of training. Declared in advance so the measurement
    point cannot be chosen after seeing the curves.
    """
    n = len(result.episode_lengths)
    if n == 0:
        return 0.0
    window = max(1, int(n * fraction))
    return float(np.mean(result.episode_lengths[-window:]))


def train(
    cfg: TestbedConfig,
    total_timesteps: int,
    seed: int,
    num_steps: int = 512,
    learning_rate: float = 1.0e-4,
    anneal_lr: bool = True,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.2,
    ent_coef: float = 0.015,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    num_epochs: int = 4,
    minibatch_size: int = 128,
    log_dir: str | None = None,
) -> TrainResult:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = RacingTestbedEnv(cfg)
    obs_dim = env.observation_space.shape[0]
    agent = MLPActorCritic(obs_dim=obs_dim, n_actions=env.action_space.n)
    optimizer = torch.optim.Adam(agent.parameters(), lr=learning_rate, eps=1e-5)
    writer = SummaryWriter(log_dir) if log_dir else None

    ppo_cfg = PPOConfig(
        clip_coef=clip_coef, ent_coef=ent_coef, vf_coef=vf_coef,
        max_grad_norm=max_grad_norm, num_epochs=num_epochs,
        minibatch_size=minibatch_size,
    )

    obs_buf = torch.zeros((num_steps, obs_dim))
    act_buf = torch.zeros(num_steps, dtype=torch.long)
    logp_buf = torch.zeros(num_steps)
    rew_buf = torch.zeros(num_steps)
    done_buf = torch.zeros(num_steps)
    val_buf = torch.zeros(num_steps)

    result = TrainResult()
    num_updates = total_timesteps // num_steps

    observation, _ = env.reset(seed=seed)
    next_obs = torch.tensor(observation, dtype=torch.float32)
    next_done = torch.zeros(())

    for update in range(1, num_updates + 1):
        if anneal_lr:
            frac = 1.0 - (update - 1.0) / num_updates
            optimizer.param_groups[0]['lr'] = frac * learning_rate

        for step in range(num_steps):
            result.global_steps += 1
            obs_buf[step] = next_obs
            done_buf[step] = next_done

            with torch.no_grad():
                action, logp, _, value = agent.get_action_and_value(
                    next_obs.unsqueeze(0)
                )
            act_buf[step] = action
            logp_buf[step] = logp
            val_buf[step] = value.squeeze()

            observation, reward, terminated, truncated, info = env.step(
                int(action.item())
            )
            rew_buf[step] = float(reward)
            done = terminated or truncated

            if done:
                episode = info.get('episode')
                if episode is not None:
                    result.episode_lengths.append(int(episode['l']))
                    result.episode_returns.append(float(episode['r']))
                    if writer:
                        writer.add_scalar(
                            'charts/episodic_length', episode['l'],
                            result.global_steps,
                        )
                        writer.add_scalar(
                            'charts/episodic_return', episode['r'],
                            result.global_steps,
                        )
                observation, _ = env.reset()

            next_obs = torch.tensor(observation, dtype=torch.float32)
            next_done = torch.tensor(1.0 if done else 0.0)

        with torch.no_grad():
            last_value = agent.get_value(next_obs.unsqueeze(0)).squeeze()
        advantages, returns = compute_gae(
            rewards=rew_buf, values=val_buf, dones=done_buf,
            last_value=last_value, last_done=next_done,
            gamma=gamma, gae_lambda=gae_lambda,
        )
        stats = ppo_update(
            agent, optimizer,
            batch={
                'obs': obs_buf, 'actions': act_buf, 'logprobs': logp_buf,
                'advantages': advantages, 'returns': returns,
            },
            cfg=ppo_cfg,
        )
        if writer:
            for key, value in stats.items():
                writer.add_scalar(f'losses/{key}', value, result.global_steps)

    if writer:
        writer.close()
    return result
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd <repo>/deepracer && python -m pytest ../tests/test_testbed_train.py -v`
Expected: PASS, 4 tests. The learning test trains 60,000 steps and takes roughly a minute on CPU.

**If `test_agent_learns_when_velocity_is_observable` fails, stop.** Do not proceed to the sweep plan and do not tune the environment to make the study's expected result appear. Diagnose it as a bug: check that reward is non-zero on surviving steps, that `first_corner_at` is reachable within `length`, and that the crash condition is not firing on the straight. A testbed that cannot learn the observable version cannot support any claim about the unobservable one.

- [ ] **Step 5: Run the full suite**

Run: `cd <repo>/deepracer && python -m pytest ../tests/ -v && python scripts/test_frame_stack.py`
Expected: 41 pytest tests pass; the DeepRacer frame-stack script still passes.

- [ ] **Step 6: Commit**

```bash
cd <repo>
git add deepracer/testbed/train.py tests/test_testbed_train.py
git commit -m "feat(testbed): PPO training loop and the learning-gate test"
```

---

## Done when

- [ ] The geometry check has run and its result is recorded in `DONE_STATE.md` §12, whichever way it came out
- [ ] `src/ppo_core.py` is the only PPO implementation, imported by both `src/run.py` and `testbed/train.py`
- [ ] `python -m pytest tests/ -v` passes from a clean checkout
- [ ] `test_observation_is_a_function_of_position_only` passes — velocity is genuinely hidden state
- [ ] `test_agent_learns_when_velocity_is_observable` passes — the testbed can learn the observable task
- [ ] `scripts/test_frame_stack.py` still passes — DeepRacer behaviour is unchanged

## Not in this plan

- The T1-T5 sweep, seed matrix, and IQM/bootstrap/permutation analysis → **Plan 2**
- ICE throughput measurement, job-unique sim port, SLURM arrays → **Plan 3**
- DeepRacer cells C/A/B/D/E, the verdict script, the preprint → **Plan 4**
- The GRU-recurrent arm of T3 → Plan 2, where it is one config among the sweep's cells
