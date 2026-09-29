# Revision 8 · Plan 3 — Standard benchmarks with velocity removed

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Test the stacking and capacity signatures in three standard environments this project did not design (CartPole-v1, Acrobot-v1, LunarLander-v3), with the velocity components removed. Use the study's PPO core. First gate the full-observation positive control against the rl-baselines3-zoo reference score, then prepare the pre-registered arms behind the `prereg-v8` guard.

**Architecture:**
- `benchmarks/envs.py` pins each environment's masking indices, zoo hyperparameters and zoo score, and builds a per-arm frame wrapper on top of the shared `src/framestack.StackBuffer`.
- `benchmarks/vec.py` is a minimal list-of-envs vector with manual auto-reset. It exposes the pre-reset final observation for time-out bootstrapping, plus VecNormalize-style running normalisation.
- `benchmarks/train.py` drives `src.ppo_core`. MLP arms use `compute_gae`/`ppo_update`. The GRU arm uses a batched, segment-aware update.
- `benchmarks/gate.py` runs the full-observation gate. `benchmarks/sweep.py` runs the grid behind the guard.

**Tech Stack:** Python 3, NumPy, PyTorch, gymnasium 1.1.1 (+ Box2D for LunarLander), pytest. Everything runs locally on the `deepracer` conda env.

**Spec:** `docs/specs/2026-09-27-observability-study-rev8-design.md` §5. Task 1 adds the pre-freeze §0.6 rows this plan needs.

## Global Constraints

- **Environments and removed components.** Velocity components are dropped; everything else is kept.
  - CartPole-v1: keep indices [0, 2] (x, θ).
  - Acrobot-v1: keep [0, 1, 2, 3] (cos/sin θ₁, cos/sin θ₂).
  - LunarLander-v3: keep [0, 1, 4, 6, 7] (x, y, angle, both leg contacts).
- **Hyperparameters.** These are verbatim from rl-baselines3-zoo `hyperparams/ppo.yml` (master, fetched 2026-09-29). Unlisted fields take stable-baselines3 defaults: lr 3e-4, batch 64, clip 0.2, vf_coef 0.5, max_grad_norm 0.5, separate 64-64 tanh actor and critic.
  - CartPole-v1: n_envs 8, n_timesteps 1e5, n_steps 32, batch 256, λ 0.8, γ 0.98, epochs 20, ent 0.0, lr lin_0.001, clip lin_0.2.
  - Acrobot-v1: normalize true, n_envs 16, 1e6, n_steps 256, λ 0.94, γ 0.99, epochs 4, ent 0.0.
  - LunarLander-v3: n_envs 16, 1e6, n_steps 1024, batch 64, λ 0.98, γ 0.999, epochs 4, ent 0.01.
- **Reference scores** (zoo `benchmark.md`): CartPole-v1 500.000, Acrobot-v1 −73.506, LunarLander-v2 242.119. The zoo benchmarks v2; v3 fixes a physics bug and is the zoo's current key.
- **Gate.** The full-observation arm passes if the seed-mean final-window return, over 5 seeds at the pinned budget, is ≥ zoo − 0.10·|zoo|. The thresholds are 450.0, −80.857 and 217.907.
- **Gate fallback, declared before any data.** A failing environment is re-run once with reward normalisation added (the Acrobot recipe). If it still fails, the environment is dropped and recorded in `results/benchmark_gate.json`. Nothing else may be tuned.
- **Arms**, all at the same pinned hyperparameters: `full` (unmasked, k=1), `masked_k1`, `masked_k2`, `masked_k4` (ordered), `masked_k4_repeated`, `masked_k4_shuffled`, `masked_gru` (k=1, recurrent). Each arm runs 10 seeds in the grid.
- **Endpoint.** The mean raw episodic return over episodes ending in the final 10% of training steps. Normalisation by the full arm's IQM happens in Plan 4.
- **Pre-registration.** Only the `full` arm may train before `prereg-v8`. The grid refuses to run otherwise; it reuses `testbed.sweep.assert_preregistered`.
- `src/ppo_core.py` must stay bit-identical for every existing caller. `tests/test_ppo_core.py` is the parity pin.
- Fast suite: `~/miniconda3/envs/deepracer/bin/python -m pytest -q -m "not slow" tests`, green before and after every task. Commands run from the repository root. Never delete files under the repository beyond the listed edits.

## Review Focus

1. **The auto-reset/bootstrap bookkeeping in `ListVecEnv`.**
   - A time-out must bootstrap from the pre-reset observation. A termination must not.
   - The first observation of a new episode must carry `done = 1` in the rollout buffer.
   - This is pinned in Task 4 against a hand-driven single env.
2. **Masking.** The wrong indices would quietly leave velocity in. This is pinned in Task 3 against gymnasium's documented observation layout, with the kept values checked against the raw observation.
3. **The GRU hidden state crossing an episode boundary inside a rollout.** It would let the recurrent arm "see" the previous episode. This is pinned in Task 6 with a segment test.
4. **`ppo_core` parity.** The new `clip_value_loss` switch must default to the current behaviour. This is pinned in Task 2 by the existing bit-for-bit test.
5. **A masked arm training before the freeze.** This is pinned in Task 9 by the guard test.

---

## File Structure

| File | Responsibility |
|---|---|
| `docs/specs/2026-09-27-observability-study-rev8-design.md` (modify) | §0.6 rows for the benchmark tier |
| `deepracer/src/ppo_core.py` (modify) | `PPOConfig.clip_value_loss: bool = True` |
| `deepracer/benchmarks/__init__.py` (create) | package marker |
| `deepracer/benchmarks/envs.py` (create) | `ENV_SPECS`, `ARMS`, `FrameWrapper`, `make_env` |
| `deepracer/benchmarks/vec.py` (create) | `RunningMeanStd`, `ListVecEnv` |
| `deepracer/benchmarks/policy.py` (create) | `SeparateMLPActorCritic` |
| `deepracer/benchmarks/train.py` (create) | `train_benchmark`, `BenchResult`, `final_window_mean_return` |
| `deepracer/benchmarks/gate.py` (create) | the full-observation gate CLI |
| `deepracer/benchmarks/sweep.py` (create) | the guarded grid CLI |
| `tests/test_bench_*.py` (create) | tests |

---

### Task 1: Pre-freeze spec rows for the benchmark tier

**Files:**
- Modify: `docs/specs/2026-09-27-observability-study-rev8-design.md`

- [ ] **Step 1: Append these rows to the §0.6 table** (4 columns, same format)

```markdown
| §5 environments | LunarLander (version unstated) | **LunarLander-v3** (rl-baselines3-zoo's current key); reference score taken from the zoo's LunarLander-v2 benchmark (242.119), the only one published | v3 fixes a v2 physics bug; the gate tolerance absorbs the version difference or the environment is dropped |
| §5 algorithm | "the shared PPO core" with zoo hyperparameters | the shared `ppo_update`/`compute_gae` with zoo hyperparameters, SB3-default separate 64-64 tanh actor and critic, **value-loss clipping off** (`PPOConfig.clip_value_loss=False`, SB3's default); DeepRacer and the testbed keep clipping on | the core's clipped value loss is not what the zoo scores were obtained with, and it starves learning when returns are large (testbed diagnosis, §0.6) |
| §5 normalisation | unstated | Acrobot uses running observation and reward normalisation as the zoo's `normalize: true` does; the others use none | the zoo recipe |
| §5 gate | "within 10%" | seed-mean final-window return ≥ zoo − 0.10·\|zoo\| (450.0, −80.857, 217.907); on failure, **one** re-run with reward normalisation added, then drop | makes the negative-score case and the only permitted adjustment explicit before any run |
| §5 arms before the freeze | unstated | only the full-observation arm (the gate) may train before `prereg-v8` | the masked arms are outcome runs |
```

- [ ] **Step 2: Commit**

```bash
git add docs/specs/2026-09-27-observability-study-rev8-design.md
git commit -m "spec: Revision 8 pre-freeze rows for the benchmark tier"
```

---

### Task 2: `PPOConfig.clip_value_loss`

**Files:**
- Modify: `deepracer/src/ppo_core.py`
- Test: `tests/test_ppo_core.py` (append)

**Interfaces:**
- Produces: `PPOConfig(..., clip_value_loss: bool = True)`. With `False`, `value_loss = 0.5 * ((new_value - returns) ** 2).mean()`.

- [ ] **Step 1: Append the failing test**

```python
def test_value_loss_clipping_can_be_turned_off():
    torch.manual_seed(0)

    class A(nn.Module):
        def __init__(self):
            super().__init__()
            self.l = nn.Linear(3, 3)
            self.v = nn.Linear(3, 1)

        def get_action_and_value(self, x, action):
            dist = torch.distributions.Categorical(logits=self.l(x))
            return action, dist.log_prob(action), dist.entropy(), self.v(x)

    a = A()
    x = torch.randn(8, 3)
    with torch.no_grad():
        acts = torch.randint(0, 3, (8,))
        _, lp, _, v = a.get_action_and_value(x, acts)
    v = v.reshape(-1)
    # old values sit 1.0 below the current critic, returns 100 above it:
    #   unclipped: 0.5 * 100^2                        = 5000
    #   clipped:   v_clip = old + clamp(1.0, +-0.2) -> residual 100.8 -> 0.5 * 100.8^2 = 5080.32
    batch = {'obs': x, 'actions': acts, 'logprobs': lp, 'advantages': torch.randn(8),
             'returns': v + 100.0, 'values': v - 1.0}
    base = dict(clip_coef=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=1e9, num_epochs=1, minibatch_size=8)

    def run(**kw):
        agent = copy.deepcopy(a)
        return ppo_update(agent, torch.optim.SGD(agent.parameters(), lr=0.0), batch, PPOConfig(**base, **kw))

    assert run()['value_loss'] == pytest.approx(5080.32, rel=1e-4)                 # default: clipped
    assert run(clip_value_loss=False)['value_loss'] == pytest.approx(5000.0, rel=1e-4)
    assert PPOConfig(**base).clip_value_loss is True
```

- [ ] **Step 2: Run it and confirm it fails**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_ppo_core.py -v`
Expected: FAIL with `TypeError: ... unexpected keyword argument 'clip_value_loss'`.

- [ ] **Step 3: Implement**

In `PPOConfig`, add a last field: `clip_value_loss: bool = True`. In `ppo_update`, replace the value-loss block with:

```python
            new_value = new_value.reshape(-1)
            mb_returns = batch['returns'][mb]
            if cfg.clip_value_loss:
                mb_values = batch['values'][mb]
                v_loss_unclipped = (new_value - mb_returns) ** 2
                v_clipped = mb_values + torch.clamp(
                    new_value - mb_values, -cfg.clip_coef, cfg.clip_coef
                )
                v_loss_clipped = (v_clipped - mb_returns) ** 2
                value_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
            else:
                value_loss = 0.5 * ((new_value - mb_returns) ** 2).mean()
```

- [ ] **Step 4: Run the tests**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_ppo_core.py -v`, then the fast suite.
Expected: all pass. `test_ppo_update_matches_the_pre_extraction_rule_bit_for_bit` must stay green.

- [ ] **Step 5: Commit**

```bash
git add deepracer/src/ppo_core.py tests/test_ppo_core.py
git commit -m "feat(ppo): optional value-loss clipping (default unchanged)"
```

---

### Task 3: Environment specs, masking and per-arm frame wrapper

**Files:**
- Create: `deepracer/benchmarks/__init__.py` (empty), `deepracer/benchmarks/envs.py`
- Test: `tests/test_bench_envs.py`

**Interfaces:**
- Produces:
  - `ENV_SPECS: dict[str, dict]`, with keys `id, keep, zoo, zoo_score`. `zoo` holds the verbatim fields plus the SB3 defaults.
  - `ARMS: dict[str, dict]`, with keys `mask, num_frames, stack_mode, policy`.
  - `gate_threshold(name) -> float`.
  - `FrameWrapper(env, keep: list[int] | None, num_frames, stack_mode, rng)`, a gymnasium `ObservationWrapper`-like wrapper whose `reset`/`step` return the stacked float32 observation.
  - `make_env(name, arm, seed) -> gym.Env`.
  - `ENV_SPECS[name]['zoo']` keys: `n_envs, n_timesteps, n_steps, batch_size, gae_lambda, gamma, n_epochs, ent_coef, learning_rate, lr_linear, clip_range, clip_linear, normalize, vf_coef, max_grad_norm, hidden`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_bench_envs.py
import numpy as np
import pytest

from benchmarks.envs import ARMS, ENV_SPECS, gate_threshold, make_env


def test_zoo_values_are_pinned_verbatim():
    cp = ENV_SPECS['CartPole-v1']['zoo']
    assert (cp['n_envs'], cp['n_timesteps'], cp['n_steps'], cp['batch_size'], cp['gae_lambda'],
            cp['gamma'], cp['n_epochs'], cp['ent_coef'], cp['learning_rate'], cp['lr_linear'],
            cp['clip_range'], cp['clip_linear'], cp['normalize']) == \
        (8, 100_000, 32, 256, 0.8, 0.98, 20, 0.0, 0.001, True, 0.2, True, False)
    ac = ENV_SPECS['Acrobot-v1']['zoo']
    assert (ac['normalize'], ac['n_envs'], ac['n_timesteps'], ac['n_steps'], ac['batch_size'],
            ac['gae_lambda'], ac['gamma'], ac['n_epochs'], ac['ent_coef'], ac['learning_rate'],
            ac['lr_linear']) == (True, 16, 1_000_000, 256, 64, 0.94, 0.99, 4, 0.0, 3e-4, False)
    ll = ENV_SPECS['LunarLander-v3']['zoo']
    assert (ll['n_envs'], ll['n_timesteps'], ll['n_steps'], ll['batch_size'], ll['gae_lambda'],
            ll['gamma'], ll['n_epochs'], ll['ent_coef']) == (16, 1_000_000, 1024, 64, 0.98, 0.999, 4, 0.01)
    for spec in ENV_SPECS.values():
        z = spec['zoo']
        assert (z['vf_coef'], z['max_grad_norm'], z['hidden']) == (0.5, 0.5, 64)


def test_gate_thresholds():
    assert gate_threshold('CartPole-v1') == pytest.approx(450.0)
    assert gate_threshold('Acrobot-v1') == pytest.approx(-80.8566)
    assert gate_threshold('LunarLander-v3') == pytest.approx(217.9071)


def test_arms():
    assert set(ARMS) == {'full', 'masked_k1', 'masked_k2', 'masked_k4', 'masked_k4_repeated',
                         'masked_k4_shuffled', 'masked_gru'}
    assert ARMS['full'] == dict(mask=False, num_frames=1, stack_mode='ordered', policy='mlp')
    assert ARMS['masked_gru'] == dict(mask=True, num_frames=1, stack_mode='ordered', policy='gru')


@pytest.mark.parametrize('name', ['CartPole-v1', 'Acrobot-v1'])
def test_masked_frame_keeps_exactly_the_declared_components(name):
    import gymnasium as gym
    raw = gym.make(name); full_obs, _ = raw.reset(seed=3)
    env = make_env(name, 'masked_k1', seed=3)
    obs, _ = env.reset(seed=3)
    np.testing.assert_array_equal(obs, full_obs[ENV_SPECS[name]['keep']].astype(np.float32))


def test_cartpole_mask_drops_velocities():
    assert ENV_SPECS['CartPole-v1']['keep'] == [0, 2]
    assert ENV_SPECS['Acrobot-v1']['keep'] == [0, 1, 2, 3]
    assert ENV_SPECS['LunarLander-v3']['keep'] == [0, 1, 4, 6, 7]


def test_stacked_and_repeated_arms_have_the_same_dimension():
    a = make_env('CartPole-v1', 'masked_k4', seed=0)
    b = make_env('CartPole-v1', 'masked_k4_repeated', seed=0)
    assert a.observation_space.shape == b.observation_space.shape == (8,)
    b.reset(seed=0)
    obs, *_ = b.step(0)
    np.testing.assert_array_equal(obs, np.tile(obs[-2:], 4))
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_bench_envs.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'benchmarks'`.

- [ ] **Step 3: Implement `envs.py`**

```python
"""
Standard benchmarks with velocity removed (Revision 8 spec §5, §0.6).

Masks follow gymnasium's documented observation layouts:
  CartPole-v1     [x, x_dot, theta, theta_dot]                       keep x, theta
  Acrobot-v1      [cos t1, sin t1, cos t2, sin t2, t1_dot, t2_dot]   keep the four angles
  LunarLander-v3  [x, y, vx, vy, angle, ang_vel, leg1, leg2]         keep x, y, angle, legs
The zoo hyperparameters are verbatim from rl-baselines3-zoo hyperparams/ppo.yml
(master, 2026-09-29). Unlisted fields take stable-baselines3 defaults.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.framestack import StackBuffer

_SB3 = dict(learning_rate=3e-4, lr_linear=False, batch_size=64, clip_range=0.2, clip_linear=False,
            normalize=False, vf_coef=0.5, max_grad_norm=0.5, hidden=64)

ENV_SPECS: dict[str, dict] = {
    'CartPole-v1': dict(id='CartPole-v1', keep=[0, 2], zoo_score=500.000, zoo={
        **_SB3, 'n_envs': 8, 'n_timesteps': 100_000, 'n_steps': 32, 'batch_size': 256,
        'gae_lambda': 0.8, 'gamma': 0.98, 'n_epochs': 20, 'ent_coef': 0.0,
        'learning_rate': 0.001, 'lr_linear': True, 'clip_range': 0.2, 'clip_linear': True}),
    'Acrobot-v1': dict(id='Acrobot-v1', keep=[0, 1, 2, 3], zoo_score=-73.506, zoo={
        **_SB3, 'normalize': True, 'n_envs': 16, 'n_timesteps': 1_000_000, 'n_steps': 256,
        'gae_lambda': 0.94, 'gamma': 0.99, 'n_epochs': 4, 'ent_coef': 0.0}),
    'LunarLander-v3': dict(id='LunarLander-v3', keep=[0, 1, 4, 6, 7], zoo_score=242.119, zoo={
        **_SB3, 'n_envs': 16, 'n_timesteps': 1_000_000, 'n_steps': 1024, 'batch_size': 64,
        'gae_lambda': 0.98, 'gamma': 0.999, 'n_epochs': 4, 'ent_coef': 0.01}),
}

ARMS: dict[str, dict] = {
    'full': dict(mask=False, num_frames=1, stack_mode='ordered', policy='mlp'),
    'masked_k1': dict(mask=True, num_frames=1, stack_mode='ordered', policy='mlp'),
    'masked_k2': dict(mask=True, num_frames=2, stack_mode='ordered', policy='mlp'),
    'masked_k4': dict(mask=True, num_frames=4, stack_mode='ordered', policy='mlp'),
    'masked_k4_repeated': dict(mask=True, num_frames=4, stack_mode='repeated', policy='mlp'),
    'masked_k4_shuffled': dict(mask=True, num_frames=4, stack_mode='shuffled', policy='mlp'),
    'masked_gru': dict(mask=True, num_frames=1, stack_mode='ordered', policy='gru'),
}


def gate_threshold(name: str) -> float:
    s = ENV_SPECS[name]['zoo_score']
    return s - 0.10 * abs(s)


class FrameWrapper(gym.Wrapper):
    """Keep the declared components (or all), then stack `num_frames` of them."""

    def __init__(self, env: gym.Env, keep, num_frames: int, stack_mode: str, rng):
        super().__init__(env)
        self.keep = None if keep is None else np.asarray(keep)
        dim = env.observation_space.shape[0] if keep is None else len(keep)
        self.stack = StackBuffer(per_frame_dim=dim, num_frames=num_frames, mode=stack_mode, rng=rng)
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.stack.stacked_dim,), np.float32)

    def _frame(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        return obs if self.keep is None else obs[self.keep]

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        return self.stack.reset(self._frame(obs)), info

    def step(self, action):
        obs, r, te, tr, info = self.env.step(action)
        return self.stack.step(self._frame(obs)), r, te, tr, info


def make_env(name: str, arm: str, seed: int) -> gym.Env:
    spec, a = ENV_SPECS[name], ARMS[arm]
    env = gym.make(spec['id'])
    env.action_space.seed(seed)
    return FrameWrapper(env, spec['keep'] if a['mask'] else None, a['num_frames'], a['stack_mode'],
                        np.random.default_rng(seed))
```

- [ ] **Step 4: Run the tests and the fast suite, then commit**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_bench_envs.py -v`
Expected: all pass. `make_env` for LunarLander is not exercised yet (Box2D).

```bash
git add deepracer/benchmarks/__init__.py deepracer/benchmarks/envs.py tests/test_bench_envs.py
git commit -m "feat(bench): pinned zoo specs, velocity masks and per-arm frame wrapper"
```

---

### Task 4: `ListVecEnv` — manual auto-reset, final observation, running normalisation

**Files:**
- Create: `deepracer/benchmarks/vec.py`
- Test: `tests/test_bench_vec.py`

**Interfaces:**
- Produces:
  - `RunningMeanStd(shape)` with `.update(x)`, `.mean`, `.var` (the parallel-variance algorithm, as in SB3).
  - `ListVecEnv(envs: list[gym.Env], seed: int, normalize: bool, gamma: float)`, with:
    - `.reset() -> obs (B, D) float32`
    - `.step(actions) -> (obs, reward, terminated, truncated, final_obs, episodes)`
  - `reward` is normalised when `normalize` is set; `episodes` is a list of `dict(ret=raw_return, length=int)`.
  - `final_obs` is the normalised post-step observation before any reset. Rows for envs that did not finish equal the returned `obs`.
  - Normalisation matches VecNormalize: obs uses (x − mean)/sqrt(var + 1e-8) clipped to ±10; reward is divided by sqrt(var(discounted return) + 1e-8) and clipped to ±10. Running stats update on every step.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_bench_vec.py
import numpy as np

from benchmarks.envs import make_env
from benchmarks.vec import ListVecEnv, RunningMeanStd


def test_running_mean_std_matches_numpy():
    rms = RunningMeanStd((3,))
    rng = np.random.default_rng(0)
    data = rng.normal(2.0, 3.0, size=(1000, 3))
    for chunk in np.array_split(data, 7):
        rms.update(chunk)
    np.testing.assert_allclose(rms.mean, data.mean(0), rtol=1e-6)
    np.testing.assert_allclose(rms.var, data.var(0), rtol=1e-6)


def test_auto_reset_returns_the_new_episode_obs_and_keeps_the_final_obs():
    envs = [make_env('CartPole-v1', 'full', seed=s) for s in (0, 1)]
    ref = [make_env('CartPole-v1', 'full', seed=s) for s in (0, 1)]
    vec = ListVecEnv(envs, seed=10, normalize=False, gamma=0.99)
    obs = vec.reset()
    ref_obs = [e.reset(seed=10 + i)[0] for i, e in enumerate(ref)]
    np.testing.assert_array_equal(obs, np.stack(ref_obs))
    episode_count = 0
    reset_counter = [1, 1]
    for t in range(300):
        a = np.array([t % 2, (t // 3) % 2])
        obs, rew, te, tr, final_obs, eps = vec.step(a)
        for i, e in enumerate(ref):
            o, r, t_e, t_r, _ = e.step(int(a[i]))
            assert rew[i] == r and te[i] == t_e and tr[i] == t_r
            np.testing.assert_array_equal(final_obs[i], o)
            if t_e or t_r:
                o, _ = e.reset(seed=10 + i + 2 * reset_counter[i]); reset_counter[i] += 1
                episode_count += 1
            np.testing.assert_array_equal(obs[i], o)
    assert episode_count >= 4


def test_normalized_rewards_and_obs_are_clipped_and_raw_returns_reported():
    envs = [make_env('Acrobot-v1', 'full', seed=s) for s in range(4)]
    vec = ListVecEnv(envs, seed=0, normalize=True, gamma=0.99)
    vec.reset()
    raw_returns = []
    for _ in range(1200):
        obs, rew, *_, eps = vec.step(np.random.default_rng(0).integers(0, 3, 4))
        assert np.all(np.abs(obs) <= 10.0) and np.all(np.abs(rew) <= 10.0)
        raw_returns += [e['ret'] for e in eps]
    assert raw_returns and all(-500 <= r <= 0 for r in raw_returns)
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_bench_vec.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'benchmarks.vec'`.

- [ ] **Step 3: Implement `vec.py`**

```python
"""
A minimal vector of gymnasium envs for the benchmark tier (Revision 8 spec §5).

Manual auto-reset, so the pre-reset final observation of a time-out is
available for bootstrapping. gymnasium 1.x's SyncVectorEnv defers resets to
the following step, which breaks PPO's done bookkeeping. Env i's k-th
episode is reset with seed = seed + i + n_envs * k.
Optional VecNormalize-style running normalisation (the zoo's
`normalize: true`): observations standardised and clipped to +-10, rewards
divided by the running std of the discounted return and clipped to +-10.
Episode returns are reported RAW.
"""
from __future__ import annotations

import numpy as np

CLIP = 10.0
EPS = 1e-8


class RunningMeanStd:
    def __init__(self, shape):
        self.mean = np.zeros(shape, np.float64)
        self.var = np.ones(shape, np.float64)
        self.count = 1e-4

    def update(self, x) -> None:
        x = np.asarray(x, np.float64)
        b_mean, b_var, b_n = x.mean(0), x.var(0), x.shape[0]
        delta, tot = b_mean - self.mean, self.count + b_n
        self.mean = self.mean + delta * b_n / tot
        m2 = self.var * self.count + b_var * b_n + delta ** 2 * self.count * b_n / tot
        self.var, self.count = m2 / tot, tot


class ListVecEnv:
    def __init__(self, envs, seed: int, normalize: bool, gamma: float):
        self.envs, self.B, self.seed = envs, len(envs), seed
        self.normalize, self.gamma = normalize, gamma
        self.resets = [0] * self.B
        self.obs_rms = RunningMeanStd(envs[0].observation_space.shape)
        self.ret_rms = RunningMeanStd(())
        self.disc_ret = np.zeros(self.B)
        self.ep_ret = np.zeros(self.B); self.ep_len = np.zeros(self.B, dtype=np.int64)

    def _reset_one(self, i):
        o, _ = self.envs[i].reset(seed=self.seed + i + self.B * self.resets[i])
        self.resets[i] += 1
        return np.asarray(o, np.float32)

    def _norm_obs(self, raw):
        if not self.normalize:
            return raw.astype(np.float32)
        return np.clip((raw - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + EPS), -CLIP, CLIP).astype(np.float32)

    def reset(self):
        raw = np.stack([self._reset_one(i) for i in range(self.B)])
        if self.normalize:
            self.obs_rms.update(raw)
        return self._norm_obs(raw)

    def step(self, actions):
        raw_final, rew, te, tr, eps = [], np.zeros(self.B), np.zeros(self.B, bool), np.zeros(self.B, bool), []
        raw_next = []
        for i, env in enumerate(self.envs):
            o, r, t_e, t_r, _ = env.step(int(actions[i]))
            o = np.asarray(o, np.float32)
            raw_final.append(o); rew[i], te[i], tr[i] = r, t_e, t_r
            self.ep_ret[i] += r; self.ep_len[i] += 1
            if t_e or t_r:
                eps.append(dict(ret=float(self.ep_ret[i]), length=int(self.ep_len[i])))
                self.ep_ret[i] = 0.0; self.ep_len[i] = 0
                o = self._reset_one(i)
            raw_next.append(o)
        raw_final, raw_next = np.stack(raw_final), np.stack(raw_next)
        if self.normalize:
            self.obs_rms.update(raw_final)
            self.disc_ret = self.disc_ret * self.gamma + rew
            self.ret_rms.update(self.disc_ret)
            out_rew = np.clip(rew / np.sqrt(self.ret_rms.var + EPS), -CLIP, CLIP)
            self.disc_ret[te | tr] = 0.0
        else:
            out_rew = rew
        return (self._norm_obs(raw_next), out_rew, te, tr, self._norm_obs(raw_final), eps)
```

- [ ] **Step 4: Run the tests, then commit**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_bench_vec.py -v`, then the fast suite.
Expected: 3 passed.

```bash
git add deepracer/benchmarks/vec.py tests/test_bench_vec.py
git commit -m "feat(bench): list vector env with manual auto-reset and zoo-style normalisation"
```

---

### Task 5: SB3-style separate actor-critic

**Files:**
- Create: `deepracer/benchmarks/policy.py`
- Test: `tests/test_bench_policy.py`

**Interfaces:**
- Produces: `SeparateMLPActorCritic(obs_dim, n_actions, hidden=64)` with `get_value(x)`, `get_action_and_value(x, action=None)`, `logits(x)`. It uses two separate two-layer tanh networks and orthogonal init (√2 hidden, 0.01 policy head, 1.0 value head), reusing `testbed.policy.initialize`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_bench_policy.py
import torch

from benchmarks.policy import SeparateMLPActorCritic


def test_actor_and_critic_share_no_parameters():
    p = SeparateMLPActorCritic(4, 2)
    actor = {id(t) for t in p.actor.parameters()}
    critic = {id(t) for t in p.critic.parameters()}
    assert actor and critic and not actor & critic
    assert set(map(id, p.parameters())) == actor | critic


def test_interface_shapes_and_near_uniform_initial_policy():
    torch.manual_seed(0)
    p = SeparateMLPActorCritic(4, 3)
    x = torch.randn(5, 4)
    a, lp, ent, v = p.get_action_and_value(x)
    assert a.shape == lp.shape == ent.shape == (5,) and v.shape == (5, 1)
    assert torch.allclose(ent, torch.full((5,), torch.log(torch.tensor(3.0))), atol=0.02)
    assert p.get_value(x).shape == (5, 1)
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_bench_policy.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement**

```python
"""SB3's default MlpPolicy for the benchmark tier: separate 64-64 tanh actor and critic."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from testbed.policy import initialize


def _mlp(inp: int, hidden: int, out: int, out_std: float) -> nn.Sequential:
    return nn.Sequential(
        initialize(nn.Linear(inp, hidden)), nn.Tanh(),
        initialize(nn.Linear(hidden, hidden)), nn.Tanh(),
        initialize(nn.Linear(hidden, out), std=out_std),
    )


class SeparateMLPActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64):
        super().__init__()
        self.actor = _mlp(obs_dim, hidden, n_actions, 0.01)
        self.critic = _mlp(obs_dim, hidden, 1, 1.0)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.actor(x)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x)

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor = None):
        dist = Categorical(logits=self.actor(x))
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(x)
```

- [ ] **Step 4: Run the tests, then commit**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_bench_policy.py -v`
Expected: 2 passed.

```bash
git add deepracer/benchmarks/policy.py tests/test_bench_policy.py
git commit -m "feat(bench): SB3-style separate actor-critic"
```

---

### Task 6: The benchmark trainer (MLP and GRU arms)

**Files:**
- Create: `deepracer/benchmarks/train.py`
- Test: `tests/test_bench_train.py`

**Interfaces:**
- Consumes:
  - `ENV_SPECS`, `ARMS`, `make_env` (Task 3)
  - `ListVecEnv` (Task 4)
  - `SeparateMLPActorCritic` (Task 5)
  - `testbed.recurrent_policy.GRUActorCritic(obs_dim, n_actions, hidden)`. Its `step`/`act`/`value_of` accept a batched obs `(B, D)` with hidden `(1, B, H)`, and `forward_sequence(obs (1, T, D), h0 (1, 1, H))`.
  - `src.ppo_core.PPOConfig`, `compute_gae`, `ppo_update`
- Produces:
  - `BenchResult` (a dataclass with `episode_returns: list[float]`, `episode_end_steps: list[int]`, `global_steps: int`)
  - `train_benchmark(name, arm, seed, total_timesteps=None, reward_normalize=None) -> BenchResult`. `total_timesteps` defaults to the zoo budget. `reward_normalize=None` means the zoo recipe; `True` forces reward normalisation on, for the gate fallback.
  - `final_window_mean_return(result, total_timesteps, fraction=0.1) -> float`
  - `gru_segments(done_col: torch.Tensor) -> list[tuple[int, int]]`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_bench_train.py
import pytest
import torch

from benchmarks.train import BenchResult, final_window_mean_return, gru_segments, train_benchmark


def test_final_window_uses_steps_not_episodes():
    r = BenchResult(episode_returns=[1.0, 5.0, 9.0], episode_end_steps=[100, 950, 1000], global_steps=1000)
    assert final_window_mean_return(r, 1000) == pytest.approx(7.0)


def test_gru_segments_split_at_episode_starts():
    # dones[t] == 1 marks the first obs of a new episode (it starts a segment)
    assert gru_segments(torch.tensor([0., 0., 1., 0., 1., 0.])) == [(0, 2), (2, 4), (4, 6)]
    assert gru_segments(torch.tensor([1., 0., 0.])) == [(0, 3)]


@pytest.mark.parametrize('arm', ['full', 'masked_k4_shuffled', 'masked_gru'])
def test_smoke_runs_and_records_episodes(arm):
    torch.set_num_threads(1)
    r = train_benchmark('CartPole-v1', arm, seed=0, total_timesteps=2048)
    assert r.global_steps >= 2048 and len(r.episode_returns) > 0
    assert len(r.episode_returns) == len(r.episode_end_steps)


def test_seeds_are_reproducible():
    torch.set_num_threads(1)
    a = train_benchmark('CartPole-v1', 'masked_k2', seed=3, total_timesteps=1024)
    b = train_benchmark('CartPole-v1', 'masked_k2', seed=3, total_timesteps=1024)
    assert a.episode_returns == b.episode_returns


@pytest.mark.slow
def test_full_cartpole_reaches_the_zoo_gate():
    torch.set_num_threads(2)
    r = train_benchmark('CartPole-v1', 'full', seed=0)
    assert final_window_mean_return(r, 100_000) >= 450.0
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_bench_train.py -v -m "not slow"`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `train.py`**

```python
"""
PPO on the velocity-masked benchmarks (Revision 8 spec §5, §0.6), driving the
study's PPO core with the zoo hyperparameters, separate actor/critic, and
value-loss clipping off. Time-outs bootstrap from the pre-reset final
observation; terminations do not.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.distributions import Categorical

from benchmarks.envs import ARMS, ENV_SPECS, make_env
from benchmarks.policy import SeparateMLPActorCritic
from benchmarks.vec import ListVecEnv
from src.ppo_core import PPOConfig, compute_gae, ppo_update
from testbed.recurrent_policy import GRUActorCritic


@dataclass
class BenchResult:
    episode_returns: list = field(default_factory=list)
    episode_end_steps: list = field(default_factory=list)
    global_steps: int = 0


def final_window_mean_return(result: BenchResult, total_timesteps: int, fraction: float = 0.1) -> float:
    threshold = (1.0 - fraction) * total_timesteps
    window = [r for r, s in zip(result.episode_returns, result.episode_end_steps) if s >= threshold]
    if not window:
        window = result.episode_returns[-1:]
    return float(np.mean(window))


def gru_segments(done_col: torch.Tensor) -> list[tuple[int, int]]:
    n = done_col.shape[0]
    starts = [0] + [t for t in range(1, n) if done_col[t] > 0.5]
    return list(zip(starts, starts[1:] + [n]))


def _gru_update(agent, optimizer, buf, h0, adv, ret, cfg: PPOConfig) -> None:
    """Clipped PPO over whole segments per env column, so no hidden state crosses an episode start."""
    T, B = buf['actions'].shape
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    for _ in range(cfg.num_epochs):
        new_lp = torch.zeros(T, B); ent = torch.zeros(T, B); new_v = torch.zeros(T, B)
        for b in range(B):
            for s, e in gru_segments(buf['dones'][:, b]):
                h = h0[:, b:b + 1] if s == 0 else torch.zeros_like(h0[:, b:b + 1])
                lat = agent.forward_sequence(buf['obs'][s:e, b].unsqueeze(0), h)
                dist = Categorical(logits=agent.actor(lat))
                new_lp[s:e, b] = dist.log_prob(buf['actions'][s:e, b])
                ent[s:e, b] = dist.entropy()
                new_v[s:e, b] = agent.critic(lat).squeeze(-1)
        ratio = (new_lp - buf['logprobs']).exp()
        pl = torch.max(-adv * ratio, -adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)).mean()
        vl = 0.5 * ((new_v - ret) ** 2).mean()
        loss = pl - cfg.ent_coef * ent.mean() + cfg.vf_coef * vl
        optimizer.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
        optimizer.step()


def train_benchmark(name: str, arm: str, seed: int, total_timesteps: int | None = None,
                    reward_normalize: bool | None = None) -> BenchResult:
    z, a = ENV_SPECS[name]['zoo'], ARMS[arm]
    total = int(total_timesteps if total_timesteps is not None else z['n_timesteps'])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    B, T = z['n_envs'], z['n_steps']
    normalize = z['normalize'] if reward_normalize is None else (z['normalize'] or reward_normalize)
    vec = ListVecEnv([make_env(name, arm, seed * 1000 + i) for i in range(B)], seed=seed * 1000,
                     normalize=normalize, gamma=z['gamma'])
    obs_dim = vec.envs[0].observation_space.shape[0]
    n_act = vec.envs[0].action_space.n
    gru = a['policy'] == 'gru'
    agent = GRUActorCritic(obs_dim, n_act, hidden=z['hidden']) if gru else \
        SeparateMLPActorCritic(obs_dim, n_act, hidden=z['hidden'])
    optimizer = torch.optim.Adam(agent.parameters(), lr=z['learning_rate'], eps=1e-5)
    result = BenchResult()
    obs = torch.tensor(vec.reset())
    next_done = torch.zeros(B)
    hidden = torch.zeros(1, B, z['hidden']) if gru else None
    n_updates = max(1, total // (T * B))
    for update in range(n_updates):
        frac = 1.0 - update / n_updates
        optimizer.param_groups[0]['lr'] = z['learning_rate'] * (frac if z['lr_linear'] else 1.0)
        clip = z['clip_range'] * (frac if z['clip_linear'] else 1.0)
        buf = {k: [] for k in ('obs', 'actions', 'logprobs', 'rewards', 'dones', 'values')}
        h0 = hidden.clone() if gru else None
        for _ in range(T):
            with torch.no_grad():
                if gru:
                    action, logp, value, new_hidden = agent.act(obs, hidden)
                else:
                    action, logp, _, value = agent.get_action_and_value(obs)
            nobs, rew, te, tr, final_obs, eps = vec.step(action.numpy())
            rew = torch.tensor(rew, dtype=torch.float32)
            timeout = tr & ~te
            if timeout.any():
                with torch.no_grad():
                    fo = torch.tensor(final_obs[timeout])
                    v_final = (agent.value_of(fo, new_hidden[:, torch.tensor(timeout)]) if gru
                               else agent.get_value(fo)).reshape(-1)
                rew[torch.tensor(timeout)] += z['gamma'] * v_final
            for k, v in (('obs', obs), ('actions', action), ('logprobs', logp), ('rewards', rew),
                         ('dones', next_done), ('values', value.reshape(-1))):
                buf[k].append(v)
            result.global_steps += B
            for e in eps:
                result.episode_returns.append(e['ret']); result.episode_end_steps.append(result.global_steps)
            done = torch.tensor(te | tr, dtype=torch.float32)
            if gru:
                hidden = new_hidden * (1.0 - done).view(1, B, 1)       # zero state at episode starts
            obs, next_done = torch.tensor(nobs), done
        with torch.no_grad():
            last_value = (agent.value_of(obs, hidden) if gru else agent.get_value(obs)).reshape(-1)
        st = {k: torch.stack(v) for k, v in buf.items()}
        adv, ret = compute_gae(st['rewards'], st['values'], st['dones'], last_value, next_done,
                               z['gamma'], z['gae_lambda'])
        cfg = PPOConfig(clip_coef=clip, ent_coef=z['ent_coef'], vf_coef=z['vf_coef'],
                        max_grad_norm=z['max_grad_norm'], num_epochs=z['n_epochs'],
                        minibatch_size=z['batch_size'], clip_value_loss=False)
        if gru:
            _gru_update(agent, optimizer, st, h0, adv, ret, cfg)
        else:
            ppo_update(agent, optimizer, {
                'obs': st['obs'].reshape(T * B, -1), 'actions': st['actions'].reshape(-1),
                'logprobs': st['logprobs'].reshape(-1), 'advantages': adv.reshape(-1),
                'returns': ret.reshape(-1), 'values': st['values'].reshape(-1)}, cfg)
    return result
```

The GRU path treats `dones[t] = 1` as "obs t starts a new episode". `h0` is the hidden state at the start of the rollout for each env column. `agent.act` returns `value` with shape `(B,)`. Check `GRUActorCritic.act`/`value_of` handle a batch of B. `step()` unsqueezes to `(B, 1, H)`, which is batch-first with sequence length 1. If they don't, adapt only `benchmarks/train.py`; do not change the testbed module. Report any adaptation.

- [ ] **Step 4: Run the tests**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_bench_train.py -v -m "not slow"`, then the slow CartPole test once: `-m slow`. Record the value and the time.
Expected: 6 fast tests pass. The slow test passes at ≥ 450; the zoo reaches 500 in 100k steps. If it fails, report DONE_WITH_CONCERNS with the number. Do not tune.

- [ ] **Step 5: Commit**

```bash
git add deepracer/benchmarks/train.py tests/test_bench_train.py
git commit -m "feat(bench): PPO trainer for the masked benchmarks (MLP and batched GRU arms)"
```

---

### Task 7: The full-observation gate CLI

**Files:**
- Create: `deepracer/benchmarks/gate.py`
- Test: `tests/test_bench_gate.py`

**Interfaces:**
- Produces:
  - `evaluate_env_gate(per_seed: list[float], threshold: float) -> dict` with keys `mean, threshold, passed`
  - CLI `python deepracer/benchmarks/gate.py [--envs ...] [--workers 5]`. It writes `deepracer/sweeps/rev8/bench_gate/<env>__<variant>__seed<s>.json`, where variant is `zoo` or `rewnorm`, with provenance (env, arm, seed, budget, zoo dict, variant). It also writes `results/benchmark_gate.json` = `{env: {variant_used, per_seed, mean, threshold, passed, dropped, tried: [...]}}`.
  - Per environment: run `zoo` × 5 seeds. If that fails, run `rewnorm` × 5 seeds once. If that also fails, `dropped: true`.
- Lessons carried from Plan 2: cached records are validated against provenance, a mismatch raises SystemExit, and every write is atomic (temp file then `os.replace`).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_bench_gate.py
import json

import pytest

import benchmarks.gate as gate


def test_gate_logic_and_negative_scores():
    assert gate.evaluate_env_gate([460.0, 470.0], 450.0)['passed'] is True
    assert gate.evaluate_env_gate([-85.0, -90.0], -80.8566)['passed'] is False
    assert gate.evaluate_env_gate([-75.0, -79.0], -80.8566)['passed'] is True


def test_fallback_order(monkeypatch, tmp_path):
    calls = []

    def fake_run(job):
        env, variant, seed, _ = job
        calls.append((env, variant))
        return {'final_window_return': 470.0 if variant == 'rewnorm' else 100.0}

    monkeypatch.setattr(gate, '_run', fake_run)
    monkeypatch.setattr(gate, 'RESULTS', tmp_path)
    gate.main(['--envs', 'CartPole-v1', '--workers', '1', '--serial'])
    out = json.loads((tmp_path / 'benchmark_gate.json').read_text())['CartPole-v1']
    assert out['variant_used'] == 'rewnorm' and out['passed'] and not out['dropped']
    assert [v for _, v in calls] == ['zoo'] * 5 + ['rewnorm'] * 5


def test_drop_after_both_variants_fail(monkeypatch, tmp_path):
    monkeypatch.setattr(gate, '_run', lambda job: {'final_window_return': 0.0})
    monkeypatch.setattr(gate, 'RESULTS', tmp_path)
    gate.main(['--envs', 'CartPole-v1', '--workers', '1', '--serial'])
    out = json.loads((tmp_path / 'benchmark_gate.json').read_text())['CartPole-v1']
    assert out['dropped'] and not out['passed'] and len(out['tried']) == 2


def test_cached_record_with_other_provenance_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(gate, 'RAW', tmp_path)
    (tmp_path / 'CartPole-v1__zoo__seed0.json').write_text(json.dumps(
        {'final_window_return': 500.0, 'provenance': {'budget': 1}}))
    with pytest.raises(SystemExit):
        gate._run(('CartPole-v1', 'zoo', 0, None))
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_bench_gate.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `gate.py`**

```python
"""
Revision 8 benchmark gate (spec §5, §0.6): the FULL-observation arm must reach
the zoo score within 10% (seed-mean final-window return over 5 seeds, at the
zoo budget). Declared fallback: one re-run with reward normalisation added;
if that fails too, the environment is dropped. Only the full arm trains
here. Masked arms are outcome runs and wait for prereg-v8.

    python deepracer/benchmarks/gate.py [--envs CartPole-v1 Acrobot-v1 LunarLander-v3]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_REPO = _ROOT.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from benchmarks.envs import ENV_SPECS, gate_threshold  # noqa: E402

SEEDS = tuple(range(5))
VARIANTS = ('zoo', 'rewnorm')
RAW = _ROOT / 'sweeps' / 'rev8' / 'bench_gate'
RESULTS = _REPO / 'results'


def _write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2)); os.replace(tmp, path)


def _provenance(env: str, variant: str, seed: int) -> dict:
    return json.loads(json.dumps(dict(env=env, arm='full', variant=variant, seed=seed,
                                      budget=ENV_SPECS[env]['zoo']['n_timesteps'],
                                      zoo=ENV_SPECS[env]['zoo'])))


def evaluate_env_gate(per_seed: list[float], threshold: float) -> dict:
    mean = sum(per_seed) / len(per_seed)
    return dict(mean=mean, threshold=threshold, passed=bool(mean >= threshold))


def _run(job):
    env, variant, seed, _ = job
    path = RAW / f'{env}__{variant}__seed{seed}.json'
    prov = _provenance(env, variant, seed)
    if path.exists():
        rec = json.loads(path.read_text())
        if rec.get('provenance') != prov:
            raise SystemExit(f'{path}: cached provenance differs from this run; refusing to reuse it')
        return rec
    import torch
    torch.set_num_threads(1)
    from benchmarks.train import final_window_mean_return, train_benchmark
    budget = prov['budget']
    r = train_benchmark(env, 'full', seed, total_timesteps=budget,
                        reward_normalize=True if variant == 'rewnorm' else None)
    rec = dict(final_window_return=final_window_mean_return(r, budget),
               episodes=len(r.episode_returns), provenance=prov)
    _write_json_atomic(path, rec)
    return rec


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--envs', nargs='+', default=list(ENV_SPECS))
    p.add_argument('--workers', type=int, default=5)
    p.add_argument('--serial', action='store_true', help='run in-process (tests)')
    a = p.parse_args(argv)
    out = {}
    for env in a.envs:
        tried, entry = [], None
        for variant in VARIANTS:
            jobs = [(env, variant, s, None) for s in SEEDS]
            if a.serial:
                recs = [_run(j) for j in jobs]
            else:
                with ProcessPoolExecutor(max_workers=a.workers) as pool:
                    recs = list(pool.map(_run, jobs))
            per_seed = [r['final_window_return'] for r in recs]
            verdict = evaluate_env_gate(per_seed, gate_threshold(env))
            tried.append(dict(variant=variant, per_seed=per_seed, **verdict))
            print(f"{env} [{variant}]: mean {verdict['mean']:.2f} vs {verdict['threshold']:.2f} "
                  f"-> {'PASS' if verdict['passed'] else 'FAIL'}")
            if verdict['passed']:
                entry = dict(variant_used=variant, per_seed=per_seed, **verdict, dropped=False, tried=tried)
                break
        if entry is None:
            entry = dict(variant_used=None, per_seed=None, mean=None, threshold=gate_threshold(env),
                         passed=False, dropped=True, tried=tried)
        out[env] = entry
    _write_json_atomic(RESULTS / 'benchmark_gate.json', out)
    return 0 if any(v['passed'] for v in out.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
```

- [ ] **Step 4: Run the tests and the fast suite, then commit**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_bench_gate.py -v`
Expected: 4 passed.

```bash
git add deepracer/benchmarks/gate.py tests/test_bench_gate.py
git commit -m "feat(bench): full-observation gate with the declared one-shot fallback"
```

---

### Task 8: Install Box2D, then run the gate (compute) — needs the user

**Files:** generated `deepracer/sweeps/rev8/bench_gate/*.json` and `results/benchmark_gate.json`

- [ ] **Step 1: Ask the user to approve the package install.** LunarLander-v3 needs Box2D, and `pip install swig "gymnasium[box2d]"` into the `deepracer` env downloads packages. Only after an explicit yes:

```bash
~/miniconda3/envs/deepracer/bin/python -m pip install swig "gymnasium[box2d]==1.1.1"
```

Then verify: `~/miniconda3/envs/deepracer/bin/python -c "import gymnasium as g; g.make('LunarLander-v3').reset(seed=0); print('ok')"`.

If the user declines, run the gate with `--envs CartPole-v1 Acrobot-v1` and record LunarLander as not run.

- [ ] **Step 2: Add a LunarLander mask test now that Box2D is installed** (append to `tests/test_bench_envs.py`)

```python
def test_lunarlander_mask_keeps_position_angle_and_legs():
    import gymnasium as gym
    raw = gym.make('LunarLander-v3'); full_obs, _ = raw.reset(seed=5)
    obs, _ = make_env('LunarLander-v3', 'masked_k1', seed=5).reset(seed=5)
    np.testing.assert_array_equal(obs, full_obs[[0, 1, 4, 6, 7]].astype(np.float32))
```

- [ ] **Step 3: Run the gate in the background**

```bash
~/miniconda3/envs/deepracer/bin/python deepracer/benchmarks/gate.py --workers 5 > deepracer/logs/rev8_bench_gate.log 2>&1
```

- [ ] **Step 4: Commit the outputs and the test**

```bash
git add tests/test_bench_envs.py deepracer/sweeps/rev8/bench_gate results/benchmark_gate.json
git commit -m "results(bench): Revision 8 full-observation benchmark gate"
```

---

### Task 9: The benchmark grid behind the pre-registration guard

**Files:**
- Create: `deepracer/benchmarks/sweep.py`
- Test: `tests/test_bench_sweep.py`

**Interfaces:**
- Consumes: `results/benchmark_gate.json`, `testbed.sweep.assert_preregistered`, `train_benchmark`, `final_window_mean_return`.
- Produces:
  - `build_grid() -> list[tuple[env, arm, seed, variant]]`: every non-dropped environment × all 7 arms × seeds 0–9, using that environment's `variant_used`.
  - CLI `python deepracer/benchmarks/sweep.py [--dry-run] [--workers 8]`. It calls `assert_preregistered()` before any training and writes `deepracer/sweeps/rev8/bench/<env>__<arm>__seed<s>.json` (atomic; provenance-validated cache) containing `final_window_return`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_bench_sweep.py
import json

import pytest

import benchmarks.sweep as bsweep


@pytest.fixture
def gate_file(tmp_path, monkeypatch):
    (tmp_path / 'benchmark_gate.json').write_text(json.dumps({
        'CartPole-v1': {'passed': True, 'dropped': False, 'variant_used': 'zoo'},
        'Acrobot-v1': {'passed': True, 'dropped': False, 'variant_used': 'zoo'},
        'LunarLander-v3': {'passed': False, 'dropped': True, 'variant_used': None},
    }))
    monkeypatch.setattr(bsweep, 'RESULTS', tmp_path)
    return tmp_path


def test_grid_skips_dropped_envs_and_covers_every_arm(gate_file):
    grid = bsweep.build_grid()
    assert len(grid) == 2 * 7 * 10
    assert {g[0] for g in grid} == {'CartPole-v1', 'Acrobot-v1'}
    assert {g[1] for g in grid} == {'full', 'masked_k1', 'masked_k2', 'masked_k4',
                                    'masked_k4_repeated', 'masked_k4_shuffled', 'masked_gru'}


def test_non_dry_run_calls_the_guard_first(gate_file, monkeypatch):
    def refuse():
        raise SystemExit('prereg-v8 missing')
    monkeypatch.setattr(bsweep, 'assert_preregistered', refuse)
    monkeypatch.setattr(bsweep, '_run', lambda job: pytest.fail('trained before the guard'))
    with pytest.raises(SystemExit, match='prereg-v8'):
        bsweep.main(['--workers', '1'])


def test_dry_run_needs_no_guard(gate_file, monkeypatch, capsys):
    monkeypatch.setattr(bsweep, 'assert_preregistered', lambda: pytest.fail('guard on dry run'))
    bsweep.main(['--dry-run'])
    assert '140 runs' in capsys.readouterr().out
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_bench_sweep.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `sweep.py`**

```python
"""
Revision 8 benchmark grid (spec §5): every non-dropped environment x 7 arms x
10 seeds, at the pinned zoo hyperparameters and the gate's variant. It
refuses to train until prereg-v8 exists (shared guard); --dry-run needs no
guard.

    python deepracer/benchmarks/sweep.py [--dry-run] [--workers 8]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_REPO = _ROOT.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from benchmarks.envs import ARMS, ENV_SPECS  # noqa: E402
from testbed.sweep import assert_preregistered  # noqa: E402

SEEDS = tuple(range(10))
RAW = _ROOT / 'sweeps' / 'rev8' / 'bench'
RESULTS = _REPO / 'results'


def build_grid() -> list[tuple[str, str, int, str]]:
    gate = json.loads((RESULTS / 'benchmark_gate.json').read_text())
    return [(env, arm, s, gate[env]['variant_used'])
            for env in ENV_SPECS if env in gate and not gate[env]['dropped']
            for arm in ARMS for s in SEEDS]


def _provenance(env, arm, seed, variant) -> dict:
    return json.loads(json.dumps(dict(env=env, arm=arm, seed=seed, variant=variant,
                                      budget=ENV_SPECS[env]['zoo']['n_timesteps'],
                                      zoo=ENV_SPECS[env]['zoo'])))


def _run(job):
    env, arm, seed, variant = job
    path = RAW / f'{env}__{arm}__seed{seed}.json'
    prov = _provenance(env, arm, seed, variant)
    if path.exists():
        rec = json.loads(path.read_text())
        if rec.get('provenance') != prov:
            raise SystemExit(f'{path}: cached provenance differs; refusing to reuse it')
        return rec
    import torch
    torch.set_num_threads(1)
    from benchmarks.train import final_window_mean_return, train_benchmark
    r = train_benchmark(env, arm, seed, total_timesteps=prov['budget'],
                        reward_normalize=True if variant == 'rewnorm' else None)
    rec = dict(final_window_return=final_window_mean_return(r, prov['budget']),
               episodes=len(r.episode_returns), provenance=prov)
    RAW.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.tmp'); tmp.write_text(json.dumps(rec, indent=2)); os.replace(tmp, path)
    return rec


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args(argv)
    grid = build_grid()
    if a.dry_run:
        print(f'{len(grid)} runs across {len({g[0] for g in grid})} environments')
        return 0
    assert_preregistered()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for rec in pool.map(_run, grid):
            prov = rec['provenance']
            print(f"{prov['env']}/{prov['arm']} seed {prov['seed']}: {rec['final_window_return']:.2f}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
```

- [ ] **Step 4: Run the tests and the fast suite, dry-run against the real gate file, then commit**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_bench_sweep.py -v`, the fast suite, and then `~/miniconda3/envs/deepracer/bin/python deepracer/benchmarks/sweep.py --dry-run`.
Expected: 3 passed, then `<7·10·n_env> runs across <n_env> environments`.

```bash
git add deepracer/benchmarks/sweep.py tests/test_bench_sweep.py
git commit -m "feat(bench): Revision 8 benchmark grid behind the prereg-v8 guard"
```
