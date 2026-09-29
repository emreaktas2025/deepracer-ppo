# Revision 8 · Plan 4: Protocol, statistics, analysis and the freeze

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build everything that turns raw runs into pre-registered verdicts, and freeze the protocol. That means:
- a shared statistics module;
- verdict code for the testbed, the benchmarks and DeepRacer;
- the DeepRacer power statement;
- the geometry-prediction procedure;
- the revision audit;
- the machine-readable `protocol.yaml` assembled from committed gate outputs;
- the one command that regenerates `results/`;
- the `prereg-v8` tag.

**Architecture:**
- `analysis/stats.py` holds the estimators once. The existing `phase2_testbed_results.py` imports them from there.
- One verdict module per tier reads raw run records and the protocol's predictions, and returns plain dicts. `analysis/all.py` writes them to `results/`.
- `protocol/build_protocol.py` assembles `protocol/protocol.yaml` deterministically from committed inputs: the gate outputs, `pace/cells.yaml`, and the hand-written `protocol/predictions.yaml`. Each cell's identity is a hash of its defining fields, and the analysis refuses any run whose fields don't reproduce that hash.
- The freeze is a commit plus a local tag. It happens only after every input exists, and only with the user's go-ahead.

**Tech Stack:** Python 3, NumPy, PyYAML, pytest, and git (read-only, except for the final tag). No new dependencies.

**Spec:** `docs/specs/2026-09-27-observability-study-rev8-design.md`: §3 (protocol machinery), §4.4 and §4.5, §5, §6, and §0.6.

## Global Constraints

- **Statistics** (spec §6):
  - IQM with stratified-bootstrap 95% CIs (10,000 resamples, fixed RNG seed 0).
  - Probability of improvement P(X>Y).
  - Holm correction within each declared family.
  - Equivalence means the 95% CI of the IQM difference lies inside ±margin.
  - Superiority means the CI lower bound is > 0.
- **Testbed.**
  - Endpoint: normalized distance.
  - Equivalence margin: **±0.05**.
  - Families:
    - T2 = {k2−k1 superiority, k3−k2 equivalence, k4−k2 equivalence}
    - T3 = {repeated−k1 equivalence, ordered_k4−k1, sighted−k1, gru−k1 superiority, shuffled strictly between k1 and ordered_k4}
    - T5 = one comparison per inertia.
  - T4 slope ∈ **[0.8, 1.2]** on crash episodes. If the blind crash rate is < 5% in any arm, T4 is **not testable**.
- **Benchmarks.**
  - Endpoint: final-window return, normalized per environment by the full arm's IQM.
  - Margin: **±0.05**.
  - Predictions: k1 < full; k2 ≡ full; k4 ≡ full; repeated ≡ k1; shuffled strictly between k1 and ordered k4.
- **DeepRacer.**
  - 30K-step bins over each episode's `global_step`.
  - Plateau: every bin in [28, 42], and last − first < 5.
  - Escape (primary): two consecutive bins > 50.
  - Escape (secondary): last − first > 15.
  - A cell escapes if ≥ 3 of 5 seeds escape. C reproduces if ≥ 4 of 5 seeds plateau.
  - If C does not reproduce, or P does not escape, the other cells are reported descriptively only.
  - Endpoint: mean episode length over the final 10% of 700,000 steps.
  - Holm family: {A−C, D−C, E−C, B−C, F−C} plus the D−A equivalence test with margin **±10 steps**.
  - The geometry prediction passes if C's IQM endpoint is within **±20%** of the predicted step.
- **Frozen artifacts** (committed before `prereg-v8`):
  - `protocol/protocol.yaml`
  - `protocol/predictions.yaml`
  - `protocol/deviations.yaml` (empty list)
  - `protocol/revision_classification.yaml`
- The **`prereg-v8` tag is created only with the user's explicit OK.** It is never pushed by this plan.
- Fast suite: `~/miniconda3/envs/deepracer/bin/python -m pytest -q -m "not slow" tests`, green before and after every task.
- Never touch `results/` outputs of running jobs, `deepracer/sweeps/`, or running processes. The verdict code only reads them.

## Review Focus

1. **Wrong decision rules.** A superiority test that passes on a CI including 0, or an equivalence test that uses a one-sided bound. Task 2 pins these with hand-built samples at each boundary.
2. **Protocol hash drift.** A run whose defining fields differ from the protocol must be refused. It must never be silently analyzed. Pinned in Task 8.
3. **DeepRacer bins.** Episodes must be binned by the global step at which they ended. A partial final bin must never be counted toward the plateau rule. Pinned in Task 3.
4. **The geometry procedure averaging over the wrong start set.** Training uses random start positions and alternating directions (`CHANGE_START_POSITION`, `ALTERNATE_DRIVING_DIRECTION`). The prediction must average over every start waypoint in both directions. Pinned in Task 5.
5. **Freezing with a missing input.** `build_protocol.py` must refuse to write if any gate output is missing or blocked. Pinned in Task 8.

---

## File Structure

| File | Responsibility |
|---|---|
| `docs/specs/2026-09-27-observability-study-rev8-design.md` (modify) | mark superseded §0.6 rows; add the procedure-registration row |
| `analysis/stats.py` (create) | IQM, bootstrap CIs, P(X>Y), Holm, superiority/equivalence/between decisions, permutation test |
| `analysis/phase2_testbed_results.py` (modify) | import the estimators from `stats.py` (no behaviour change) |
| `analysis/deepracer_verdicts.py` (create) | bins, per-seed criteria, cell verdicts, the comparison family, hypothesis matching |
| `analysis/deepracer_power.py` (create) | minimum detectable IQM difference at n=5 from the archived v1 run |
| `analysis/geometry_prediction.py` (create) | the registered plateau-step procedure from measured probe values |
| `analysis/testbed_v8_verdicts.py` (create) | T2–T5 verdicts |
| `analysis/benchmark_verdicts.py` (create) | benchmark verdicts |
| `analysis/revision_audit.py` (create) | `results/revision_audit.csv` from git plus the classification file |
| `protocol/predictions.yaml`, `protocol/revision_classification.yaml`, `protocol/deviations.yaml` (create) | hand-written frozen inputs |
| `protocol/build_protocol.py` (create) | assembles `protocol/protocol.yaml`; `cell_hash` |
| `analysis/all.py` (create) | regenerates everything in `results/` from raw records, checking hashes |
| `tests/test_stats.py`, `test_deepracer_verdicts.py`, `test_deepracer_power.py`, `test_geometry_prediction.py`, `test_testbed_v8_verdicts.py`, `test_benchmark_verdicts.py`, `test_revision_audit.py`, `test_build_protocol.py`, `test_analysis_all.py` (create) | tests |

---

### Task 1: Spec coherence before the freeze

**Files:**
- Modify: `docs/specs/2026-09-27-observability-study-rev8-design.md`

- [ ] **Step 1: Mark superseded rows.** In the §0.6 table, there are two older rows whose "now" text is contradicted by later rows: the earlier "§5 gate" row (final-window return, "re-run with reward normalisation") and the original §4.2 margin text in row 1 (if any other row still says {0,1,2,3}·σ). For each, prefix the "now" cell with **"Superseded by the row '<later row key>' below."** and keep the original text unchanged after it. Do not delete rows.

- [ ] **Step 2: Append these rows to §0.6**

```markdown
| §6 DeepRacer geometry prediction | a number, restated from measurement before any cell runs | a **registered procedure** (`analysis/geometry_prediction.py`, frozen at `prereg-v8`): the mean over every start waypoint and both driving directions of the steps a top-tier car needs to reach the first waypoint whose radius is below the measured top-tier minimum turning radius, with step distance measured; the number is computed from the ICE probe before any DeepRacer cell runs and recorded in `protocol/deviations.yaml` as "input arrived", not as a deviation | the probe runs on ICE after the freeze; registering the procedure fixes the prediction's form while the input is still unknown |
| §3 protocol inputs | unstated | `protocol.yaml` is generated by `protocol/build_protocol.py` from committed gate outputs, `pace/cells.yaml` and `protocol/predictions.yaml`; it refuses to build if any gate is missing or blocked | the frozen file must be reproducible, not hand-edited |
```

- [ ] **Step 3: Commit**

```bash
git add docs/specs/2026-09-27-observability-study-rev8-design.md
git commit -m "spec: mark superseded §0.6 rows; register the geometry procedure and protocol build"
```

---

### Task 2: `analysis/stats.py`: one home for the estimators and decision rules

**Files:**
- Create: `analysis/stats.py`
- Modify: `analysis/phase2_testbed_results.py` (import instead of define)
- Test: `tests/test_stats.py`

**Interfaces:**
- Produces:
  - `iqm(values) -> float`
  - `bootstrap_ci(fn, *samples, n_boot=10_000, ci=0.95, rng=None) -> (point, lo, hi)`
  - `iqm_ci(x)` and `iqm_diff_ci(x, y)`
  - `probability_of_improvement(x, y)`
  - `holm(pvalues: dict[str, float], alpha=0.05) -> dict[str, bool]`
  - `superior(x, y, rng) -> dict(diff, lo, hi, holds)`
  - `equivalent(x, y, margin, rng) -> dict(diff, lo, hi, holds)`
  - `between(low, mid, high, rng) -> dict(holds, lo_side, hi_side)`
  - `bootstrap_pvalue_greater(x, y, n_boot, rng) -> float`, the one-sided bootstrap p-value for IQM(x) > IQM(y)
- Every CI is 95% and percentile-based, with RNG seed 0 by default.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_stats.py
import numpy as np
import pytest

from analysis import stats


def test_iqm_trims_quartiles():
    assert stats.iqm([0, 1, 2, 3, 4, 5, 6, 100]) == pytest.approx(3.5)
    assert stats.iqm([2.0]) == 2.0


def test_superiority_requires_ci_above_zero():
    rng = np.random.default_rng(0)
    clear = stats.superior([1.0, 1.1, 1.2, 1.05, 1.15], [0.0, 0.1, 0.05, 0.12, 0.08], rng)
    assert clear['holds'] and clear['lo'] > 0
    overlap = stats.superior([0.5, 0.1, 0.9, 0.3, 0.6], [0.4, 0.2, 0.8, 0.35, 0.5], np.random.default_rng(0))
    assert not overlap['holds']


def test_equivalence_requires_the_whole_ci_inside_the_margin():
    same = stats.equivalent([0.50, 0.51, 0.49, 0.50, 0.505], [0.50, 0.495, 0.51, 0.50, 0.49], 0.05,
                            np.random.default_rng(0))
    assert same['holds'] and -0.05 < same['lo'] and same['hi'] < 0.05
    shifted = stats.equivalent([0.56, 0.57, 0.55, 0.56, 0.565], [0.50, 0.495, 0.51, 0.50, 0.49], 0.05,
                               np.random.default_rng(0))
    assert not shifted['holds']


def test_between_needs_both_sides():
    rng = np.random.default_rng(0)
    low, high = [0.1, 0.12, 0.11, 0.09, 0.1], [0.9, 0.92, 0.91, 0.89, 0.9]
    assert stats.between(low, [0.5, 0.52, 0.49, 0.51, 0.5], high, rng)['holds']
    assert not stats.between(low, [0.12, 0.1, 0.11, 0.1, 0.12], high, np.random.default_rng(0))['holds']


def test_holm_step_down():
    got = stats.holm({'a': 0.001, 'b': 0.02, 'c': 0.04}, alpha=0.05)
    # thresholds: 0.05/3, 0.05/2, 0.05/1 -> a passes, b passes (0.02 <= 0.025), c passes (0.04 <= 0.05)
    assert got == {'a': True, 'b': True, 'c': True}
    got = stats.holm({'a': 0.001, 'b': 0.03, 'c': 0.04}, alpha=0.05)
    assert got == {'a': True, 'b': False, 'c': False}           # step-down stops at b


def test_bootstrap_pvalue_is_small_for_a_clear_difference():
    p = stats.bootstrap_pvalue_greater([1.0, 1.1, 1.2, 1.05, 1.15], [0.0, 0.1, 0.05, 0.12, 0.08],
                                       n_boot=2000, rng=np.random.default_rng(0))
    assert p < 0.01


def test_phase2_testbed_results_uses_the_shared_module():
    import analysis.phase2_testbed_results as p2
    assert p2.iqm is stats.iqm and p2.iqm_diff_ci is stats.iqm_diff_ci
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_stats.py -v`
Expected: FAIL with `ImportError: cannot import name 'stats'`.

- [ ] **Step 3: Implement.** Move `iqm`, `bootstrap_ci`, `iqm_ci`, `iqm_diff_ci`, `probability_of_improvement` and `probability_of_improvement_ci` **verbatim** from `analysis/phase2_testbed_results.py` into `analysis/stats.py`, along with their constants `RNG_SEED`, `N_BOOT` and `CI`. In `phase2_testbed_results.py`, replace the definitions with `from analysis.stats import (...)`, re-exporting the same names. Then add:

```python
def superior(x, y, rng=None) -> dict:
    d, lo, hi = iqm_diff_ci(x, y, rng=rng)
    return dict(diff=d, lo=lo, hi=hi, holds=bool(lo > 0))


def equivalent(x, y, margin: float, rng=None) -> dict:
    d, lo, hi = iqm_diff_ci(x, y, rng=rng)
    return dict(diff=d, lo=lo, hi=hi, holds=bool(-margin < lo and hi < margin))


def between(low, mid, high, rng=None) -> dict:
    rng = rng if rng is not None else np.random.default_rng(RNG_SEED)
    a = superior(mid, low, rng)
    b = superior(high, mid, rng)
    return dict(holds=a['holds'] and b['holds'], lo_side=a, hi_side=b)


def bootstrap_pvalue_greater(x, y, n_boot: int = N_BOOT, rng=None) -> float:
    """One-sided: fraction of stratified resamples with IQM(x) - IQM(y) <= 0 (plus-one corrected)."""
    rng = rng if rng is not None else np.random.default_rng(RNG_SEED)
    x, y = np.asarray(x, float), np.asarray(y, float)
    le = sum(iqm(rng.choice(x, x.size)) - iqm(rng.choice(y, y.size)) <= 0 for _ in range(n_boot))
    return (le + 1) / (n_boot + 1)


def holm(pvalues: dict, alpha: float = 0.05) -> dict:
    order = sorted(pvalues, key=pvalues.get)
    m, out, still = len(order), {}, True
    for i, k in enumerate(order):
        still = still and pvalues[k] <= alpha / (m - i)
        out[k] = still
    return out
```

(If the existing `phase2_testbed_results.py` names differ from the list above, move what exists and keep its public names importable from both modules.)

- [ ] **Step 4: Run the tests and the fast suite, then commit**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_stats.py tests/test_phase2_testbed_results.py -v`, then the fast suite.
Expected: all pass, and the existing phase2 tests stay unchanged and green.

```bash
git add analysis/stats.py analysis/phase2_testbed_results.py tests/test_stats.py
git commit -m "analysis: shared statistics module with superiority/equivalence/Holm decision rules"
```

---

### Task 3: DeepRacer verdicts

**Files:**
- Create: `analysis/deepracer_verdicts.py`
- Test: `tests/test_deepracer_verdicts.py`

**Interfaces:**
- Consumes: run dirs `<root>/<cell>_seed<s>/{episodes.csv, manifest.json}` from Plan 1 (`episodes.csv` columns `global_step, update, length, ret, progress, terminated, truncated, is_offtrack`), and `analysis.stats`.
- Produces:
  - `BIN = 30_000` and `BUDGET = 700_000`
  - `bin_means(end_steps, lengths, budget) -> list[float]` (complete bins only)
  - `seed_criteria(end_steps, lengths, budget) -> dict(plateau, escape_primary, escape_secondary, escaped)`
  - `endpoint(end_steps, lengths, budget, fraction=0.1) -> float`
  - `cell_verdicts(runs: dict[cell, list[dict]]) -> dict`, where each run dict is `{end_steps, lengths}`
  - `comparisons(runs, rng) -> dict`: the Holm family and the D−A equivalence
  - `hypothesis_table(verdicts, comps) -> dict[str, dict]`
  - `load_runs(root) -> dict[cell, list[dict]]`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_deepracer_verdicts.py
import numpy as np

from analysis import deepracer_verdicts as dv


def _episodes(length_fn, budget=700_000):
    steps, lengths, t = [], [], 0
    while True:
        L = int(length_fn(t))
        t += L
        if t > budget:
            break
        steps.append(t); lengths.append(L)
    return np.array(steps), np.array(lengths)


def test_bins_are_complete_and_by_end_step():
    s, l = _episodes(lambda t: 34)
    b = dv.bin_means(s, l, 700_000)
    assert len(b) == 700_000 // 30_000 and all(abs(x - 34) < 1e-9 for x in b)


def test_flat_34_is_a_plateau_not_an_escape():
    c = dv.seed_criteria(*_episodes(lambda t: 34), 700_000)
    assert c['plateau'] and not c['escaped']


def test_late_rise_escapes_on_the_primary_rule():
    c = dv.seed_criteria(*_episodes(lambda t: 34 if t < 450_000 else 90), 700_000)
    assert c['escape_primary'] and c['escaped'] and not c['plateau']


def test_endpoint_is_the_final_10pct_window_mean():
    s, l = _episodes(lambda t: 34 if t < 630_000 else 60)
    assert abs(dv.endpoint(s, l, 700_000) - 60) < 2


def _cell(fn, n=5):
    return [dict(zip(('end_steps', 'lengths'), _episodes(fn))) for _ in range(n)]


def test_gates_and_descriptive_only_when_c_fails():
    runs = {'C': _cell(lambda t: 34), 'P': _cell(lambda t: 34 if t < 400_000 else 100),
            'A': _cell(lambda t: 34 if t < 300_000 else 100)}
    v = dv.cell_verdicts(runs)
    assert v['C']['reproduces'] and v['P']['escapes'] and v['gates_pass']
    runs['C'] = _cell(lambda t: 60)
    assert not dv.cell_verdicts(runs)['gates_pass']


def test_h_obs_pattern_is_recognised():
    esc = lambda t: 34 if t < 300_000 else 100
    runs = {'C': _cell(lambda t: 34), 'P': _cell(esc), 'A': _cell(esc), 'D': _cell(esc),
            'E': _cell(lambda t: 34), 'B': _cell(lambda t: 36), 'F': _cell(lambda t: 34)}
    v = dv.cell_verdicts(runs)
    comps = dv.comparisons(runs, np.random.default_rng(0))
    table = dv.hypothesis_table(v, comps)
    assert table['H_obs']['consistent'] and not table['H_reward']['consistent']
    assert not table['H_dones']['consistent']
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_deepracer_verdicts.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement**

```python
"""
DeepRacer confirmation verdicts (Revision 8 spec §6, carried-forward criteria).

Per seed, over 30K-step bins of episode length (episodes binned by the global
step at which they ENDED; only complete bins count):
  plateau           every bin mean in [28, 42] and last - first < 5
  escape_primary    two consecutive bins with mean > 50
  escape_secondary  last - first > 15
Cell: escapes if >= 3/5 seeds escape; C reproduces if >= 4/5 seeds plateau.
If C does not reproduce or P does not escape, every other cell is descriptive only.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from analysis import stats

BIN = 30_000
BUDGET = 700_000
FAMILY = ('A', 'D', 'E', 'B', 'F')     # each vs C, Holm-corrected
EQ_MARGIN_STEPS = 10.0


def bin_means(end_steps, lengths, budget: int = BUDGET) -> list[float]:
    end_steps, lengths = np.asarray(end_steps), np.asarray(lengths, float)
    out = []
    for lo in range(0, budget - BIN + 1, BIN):
        m = (end_steps > lo) & (end_steps <= lo + BIN)
        out.append(float(lengths[m].mean()) if m.any() else float('nan'))
    return out


def seed_criteria(end_steps, lengths, budget: int = BUDGET) -> dict:
    b = [x for x in bin_means(end_steps, lengths, budget) if not np.isnan(x)]
    plateau = bool(b) and all(28 <= x <= 42 for x in b) and (b[-1] - b[0] < 5)
    primary = any(b[i] > 50 and b[i + 1] > 50 for i in range(len(b) - 1))
    secondary = bool(b) and (b[-1] - b[0] > 15)
    return dict(plateau=plateau, escape_primary=primary, escape_secondary=secondary,
                escaped=primary or secondary)


def endpoint(end_steps, lengths, budget: int = BUDGET, fraction: float = 0.1) -> float:
    end_steps, lengths = np.asarray(end_steps), np.asarray(lengths, float)
    m = end_steps >= (1 - fraction) * budget
    return float(lengths[m].mean()) if m.any() else float(lengths[-1])


def cell_verdicts(runs: dict) -> dict:
    out = {}
    for cell, seeds in runs.items():
        crit = [seed_criteria(r['end_steps'], r['lengths']) for r in seeds]
        out[cell] = dict(n=len(seeds), n_escaped=sum(c['escaped'] for c in crit),
                         n_plateau=sum(c['plateau'] for c in crit),
                         escapes=sum(c['escaped'] for c in crit) >= 3,
                         reproduces=sum(c['plateau'] for c in crit) >= 4,
                         endpoints=[endpoint(r['end_steps'], r['lengths']) for r in seeds])
    out['gates_pass'] = bool(out.get('C', {}).get('reproduces') and out.get('P', {}).get('escapes'))
    return out


def comparisons(runs: dict, rng) -> dict:
    ep = {c: [endpoint(r['end_steps'], r['lengths']) for r in s] for c, s in runs.items()}
    fam = {c: stats.superior(ep[c], ep['C'], rng) for c in FAMILY if c in ep and 'C' in ep}
    pvals = {c: stats.bootstrap_pvalue_greater(ep[c], ep['C'], rng=rng) for c in fam}
    holm = stats.holm(pvals) if pvals else {}
    for c in fam:
        fam[c].update(p=pvals[c], holm_significant=holm[c])
    da = stats.equivalent(ep['D'], ep['A'], EQ_MARGIN_STEPS, rng) if 'D' in ep and 'A' in ep else None
    return dict(family=fam, d_equiv_a=da)


def hypothesis_table(v: dict, comps: dict) -> dict:
    esc = lambda c: v.get(c, {}).get('escapes', False)
    d_eq_a = bool(comps['d_equiv_a'] and comps['d_equiv_a']['holds'])
    return {
        'H_obs': dict(consistent=v['gates_pass'] and esc('A') and esc('D') and d_eq_a
                      and not esc('E') and not esc('F'),
                      predicted='C plateaus; A,D escape and are equivalent; E, F do not escape; B at most small'),
        'H_reward': dict(consistent=v['gates_pass'] and esc('B') and not esc('A'),
                         predicted='B escapes; A does not'),
        'H_capacity': dict(consistent=v['gates_pass'] and esc('E') and esc('A'),
                           predicted='E escapes with A; D between C and A'),
        'H_dones': dict(consistent=v['gates_pass'] and esc('F'), predicted='F escapes'),
        'none': dict(consistent=v['gates_pass'] and not any(esc(c) for c in 'ADEBF'),
                     predicted='no cell other than P escapes'),
    }


def load_runs(root) -> dict:
    runs: dict = {}
    for d in sorted(Path(root).glob('*_seed*')):
        cell = d.name.split('_seed')[0]
        with open(d / 'episodes.csv', newline='') as f:
            rows = list(csv.DictReader(f))
        runs.setdefault(cell, []).append(dict(
            end_steps=np.array([int(r['global_step']) for r in rows]),
            lengths=np.array([int(r['length']) for r in rows]),
            manifest=json.loads((d / 'manifest.json').read_text())))
    return runs
```

- [ ] **Step 4: Run the tests and the fast suite, then commit**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_deepracer_verdicts.py -v`
Expected: 6 passed.

```bash
git add analysis/deepracer_verdicts.py tests/test_deepracer_verdicts.py
git commit -m "analysis: DeepRacer bins, per-seed criteria, cell gates and hypothesis table"
```

---

### Task 4: DeepRacer power statement

**Files:**
- Create: `analysis/deepracer_power.py`
- Test: `tests/test_deepracer_power.py`

**Interfaces:**
- Produces:
  - `min_detectable_difference(seed_sd, n=5, power=0.8, rng=None, sims=400, grid=None) -> float`: the smallest mean shift δ such that `stats.superior` detects it in at least `power` of simulated n-vs-n experiments, with seed endpoints drawn as Normal(μ, seed_sd).
  - `archived_window_sd(lengths_final_window, n_boot=2000, rng=None) -> float`: the bootstrap SD of the window mean. This is the within-seed noise floor.
  - CLI: writes `results/deepracer_power.json` with the MDE for seed-SD inflation factors {1, 3, 10} × the archived window SD. It states that between-seed variance is not identifiable from one archived seed, so the three factors bracket it.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_deepracer_power.py
import numpy as np
import pytest

from analysis.deepracer_power import archived_window_sd, min_detectable_difference


def test_window_sd_shrinks_with_more_episodes():
    rng = np.random.default_rng(0)
    small = archived_window_sd(rng.normal(34, 8, 50), rng=np.random.default_rng(1))
    large = archived_window_sd(rng.normal(34, 8, 2000), rng=np.random.default_rng(1))
    assert large < small
    assert large == pytest.approx(8 / np.sqrt(2000), rel=0.2)


def test_mde_scales_with_seed_sd():
    a = min_detectable_difference(1.0, sims=150, rng=np.random.default_rng(0))
    b = min_detectable_difference(2.0, sims=150, rng=np.random.default_rng(0))
    assert 0 < a < b and b == pytest.approx(2 * a, rel=0.35)
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_deepracer_power.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement**

```python
"""
DeepRacer power statement (Revision 8 spec §6): the smallest IQM endpoint
difference that 5-vs-5 seeds detect with 80% power under the study's own
superiority rule (bootstrap CI of the IQM difference above 0).

Between-seed variance cannot be estimated from the single archived v1 seed,
so the seed SD is bracketed at 1x, 3x and 10x the within-seed noise of the
archived run's final-window mean. A non-significant comparison is read
against these numbers.

    python analysis/deepracer_power.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from analysis import stats

REPO = Path(__file__).resolve().parents[1]
V1_RUN = 'deepracer-v0__time_trial_wide__42__1776824375'


def archived_window_sd(lengths, n_boot: int = 2000, rng=None) -> float:
    rng = rng if rng is not None else np.random.default_rng(0)
    x = np.asarray(lengths, float)
    return float(np.std([rng.choice(x, x.size).mean() for _ in range(n_boot)], ddof=1))


def min_detectable_difference(seed_sd: float, n: int = 5, power: float = 0.8, rng=None,
                              sims: int = 400, grid=None) -> float:
    rng = rng if rng is not None else np.random.default_rng(0)
    grid = grid if grid is not None else np.linspace(0.25, 6.0, 24) * seed_sd
    for delta in grid:
        hits = 0
        for _ in range(sims):
            x = rng.normal(delta, seed_sd, n); y = rng.normal(0.0, seed_sd, n)
            lo = stats.iqm_diff_ci(x, y, n_boot=500, rng=rng)[1]
            hits += lo > 0
        if hits / sims >= power:
            return float(delta)
    return float('inf')


def main() -> None:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea = EventAccumulator(str(REPO / 'deepracer' / 'runs' / V1_RUN), size_guidance={'scalars': 0})
    ea.Reload()
    ev = ea.Scalars('charts/episodic_length')
    steps = np.array([e.step for e in ev]); lengths = np.array([e.value for e in ev])
    window = lengths[steps >= 0.9 * steps.max()]
    sd0 = archived_window_sd(window)
    out = dict(source=V1_RUN, window_episodes=int(window.size), window_mean=float(window.mean()),
               within_seed_sd_of_window_mean=sd0,
               mde_steps={f'x{k}': min_detectable_difference(k * sd0) for k in (1, 3, 10)},
               note='between-seed variance is not identifiable from one archived seed; bracketed at 1x/3x/10x')
    (REPO / 'results').mkdir(exist_ok=True)
    (REPO / 'results' / 'deepracer_power.json').write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == '__main__':
    main()
```

- [ ] **Step 4: Run the tests, run the CLI, then commit**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_deepracer_power.py -v`, then `~/miniconda3/envs/deepracer/bin/python analysis/deepracer_power.py`. It uses about 1 CPU for a few minutes, which is fine alongside the search.
Expected: 2 passed, then a printed dict. The archived run directory exists locally (`deepracer/runs/`).

```bash
git add analysis/deepracer_power.py tests/test_deepracer_power.py results/deepracer_power.json
git commit -m "analysis: DeepRacer minimum detectable difference at n=5, bracketed seed SD"
```

---

### Task 5: The registered geometry-prediction procedure

**Files:**
- Create: `analysis/geometry_prediction.py`
- Test: `tests/test_geometry_prediction.py`

**Interfaces:**
- Consumes:
  - the reInvent2019_wide centre-line waypoints from `deepracer/configs/racing_lines/reInvent2019_wide.json` (check its keys; `analysis/phase2a_geometry_check.py` already loads them — reuse its loader and `waypoint_curvatures`);
  - the probe summary (Plan 1, `analysis/probe_geometry.py`): the minimum turning radius for the top speed tier (the smaller of `radius_m` and `radius_hr_m` over the top-tier steering actions) and the top tier's `step_dist_m`.
- Produces:
  - `mean_steps_to_limit(radius, seg, min_radius, step_dist) -> float`, the core, testable on explicit arrays.
  - `predicted_plateau_steps(waypoints, min_radius_m, step_dist_m) -> float`: the mean over every start waypoint and both directions of `distance-along-track to the first waypoint with radius < min_radius_m` / `step_dist_m`. A start that is already inside a limiting waypoint contributes 0 steps. If no waypoint limits, return `inf`.
  - `passes(predicted, observed_c_iqm, tol=0.20) -> bool`
  - CLI: `python analysis/geometry_prediction.py <probe_summary.json>` writes `results/geometry_prediction.json`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_geometry_prediction.py
import math

import numpy as np
import pytest

from analysis.geometry_prediction import mean_steps_to_limit, passes, predicted_plateau_steps


def _circle(n=400, r=5.0):
    return [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n)) for i in range(n)]


def test_closed_track_without_a_tight_corner_gives_inf():
    assert predicted_plateau_steps(_circle(), min_radius_m=2.0, step_dist_m=0.08) == math.inf


def test_closed_track_tighter_than_the_limit_everywhere_gives_zero():
    assert predicted_plateau_steps(_circle(r=1.0), min_radius_m=2.0, step_dist_m=0.08) == pytest.approx(0.0)


def test_core_averages_over_every_start_and_both_directions():
    radius = np.full(200, 10.0); radius[50:55] = 0.5
    seg = np.full(200, 0.1)
    got = mean_steps_to_limit(radius, seg, min_radius=2.0, step_dist=0.1)
    d_fwd = [0 if 50 <= i < 55 else (50 - i) % 200 for i in range(200)]
    d_rev = [0 if 50 <= i < 55 else (i - 54) % 200 for i in range(200)]
    assert got == pytest.approx(np.mean(d_fwd + d_rev))


def test_pass_rule_is_twenty_percent():
    assert passes(34.0, 30.0) and passes(34.0, 40.0)
    assert not passes(34.0, 26.0) and not passes(34.0, 42.0)
    assert not passes(math.inf, 34.0)
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_geometry_prediction.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement**

```python
"""
The registered DeepRacer plateau prediction (Revision 8 spec §0.6, §6),
frozen at prereg-v8 as a PROCEDURE. Its inputs (the minimum turning radius
and step distance of the top speed tier) come from the ICE geometry probe,
measured, not assumed.

Training starts from random positions in alternating directions
(environment_params: CHANGE_START_POSITION, ALTERNATE_DRIVING_DIRECTION),
so the predicted plateau is the mean over every start waypoint and both
directions of the steps a top-tier car needs to reach the first waypoint
whose radius is below that minimum turning radius. It passes if cell C's
IQM endpoint lies within +-20% of it.

    python analysis/geometry_prediction.py <probe_geometry_summary.json>
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from analysis.phase2a_geometry_check import waypoint_curvatures

REPO = Path(__file__).resolve().parents[1]


def _steps_to_first_limit(radius: np.ndarray, seg: np.ndarray, start: int, direction: int,
                          min_radius: float, step_dist: float) -> float:
    n = radius.size
    dist, i = 0.0, start
    for _ in range(n):
        if radius[i] < min_radius:
            return dist / step_dist
        nxt = (i + direction) % n
        dist += seg[i] if direction == 1 else seg[nxt]
        i = nxt
    return math.inf


def mean_steps_to_limit(radius: np.ndarray, seg: np.ndarray, min_radius: float, step_dist: float) -> float:
    """Mean over every start index and both directions; seg[i] is the distance i -> i+1 (closed loop)."""
    if not np.any(radius < min_radius):
        return math.inf
    steps = [_steps_to_first_limit(radius, seg, s, d, min_radius, step_dist)
             for s in range(radius.size) for d in (1, -1)]
    return float(np.mean(steps))


def predicted_plateau_steps(waypoints, min_radius_m: float, step_dist_m: float) -> float:
    pts = np.asarray(waypoints, float)
    curv = waypoint_curvatures([tuple(p) for p in pts])
    radius = np.where(curv > 0, 1.0 / np.maximum(curv, 1e-12), np.inf)
    seg = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)     # seg[i]: i -> i+1
    return mean_steps_to_limit(radius, seg, min_radius_m, step_dist_m)


def passes(predicted: float, observed_c_iqm: float, tol: float = 0.20) -> bool:
    return math.isfinite(predicted) and abs(observed_c_iqm - predicted) <= tol * predicted


def main(argv) -> None:
    summary = json.loads(Path(argv[1]).read_text())
    wp = json.loads((REPO / 'deepracer' / 'configs' / 'racing_lines' / 'reInvent2019_wide.json').read_text())
    waypoints = wp['center_line'] if isinstance(wp, dict) and 'center_line' in wp else wp
    top = max(r['speed_cmd'] for r in summary)
    radii = [x for r in summary if r['speed_cmd'] == top and r['steer_cmd'] != 0
             for x in (r.get('radius_m'), r.get('radius_hr_m')) if x]
    step = [r['step_dist_m'] for r in summary if r['speed_cmd'] == top and r['step_dist_m']]
    out = dict(min_radius_m=min(radii), step_dist_m=float(np.median(step)),
               predicted_steps=predicted_plateau_steps(waypoints, min(radii), float(np.median(step))),
               tolerance=0.20)
    (REPO / 'results').mkdir(exist_ok=True)
    (REPO / 'results' / 'geometry_prediction.json').write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == '__main__':
    main(sys.argv)
```

Adapt the waypoint-loading lines to the actual structure of `reInvent2019_wide.json`, reusing `phase2a_geometry_check`'s loader if it has one. The tests use synthetic waypoints and don't depend on that structure.

- [ ] **Step 4: Run the tests and the fast suite, then commit**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_geometry_prediction.py -v`
Expected: 4 passed.

```bash
git add analysis/geometry_prediction.py tests/test_geometry_prediction.py
git commit -m "analysis: registered geometry-prediction procedure (mean over starts and directions)"
```

---

### Task 6: Testbed T2–T5 verdicts

**Files:**
- Create: `analysis/testbed_v8_verdicts.py`
- Test: `tests/test_testbed_v8_verdicts.py`

**Interfaces:**
- Consumes: run records `deepracer/sweeps/<T*v8>/<cell>__seed<s>.json`, each with `normalized_distance`. T4 needs per-episode crash positions; if a record has no per-crash data, T4 uses `mean_crash_position_final_window` and `crash_rate_final_window`. It also consumes `results/ceiling_gate_adopted.json` (`t5_predictions`) and `analysis.stats`.
- Produces:
  - `t2(records, rng)`, `t3(records, rng)`, `t4(records, rng)`, `t5(records, t5_predictions, rng)`, each returning a dict with per-comparison results and `prediction_holds`.
  - `load_experiment(sweep_dir) -> dict[cell, list[dict]]`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_testbed_v8_verdicts.py
import numpy as np

from analysis import testbed_v8_verdicts as tv


def _cells(spec):
    return {c: [dict(normalized_distance=v + 0.002 * i) for i in range(10)] for c, v in spec.items()}


def test_t2_step_at_k2():
    r = tv.t2(_cells({'k1': 0.60, 'k2': 0.95, 'k3': 0.955, 'k4': 0.95}), np.random.default_rng(0))
    assert r['prediction_holds']
    r = tv.t2(_cells({'k1': 0.60, 'k2': 0.75, 'k3': 0.85, 'k4': 0.95}), np.random.default_rng(0))
    assert not r['prediction_holds']          # smooth in k, not a step


def test_t3_capacity_control():
    good = _cells({'k1': 0.6, 'repeated_k4': 0.6, 'ordered_k4': 0.95, 'sighted_k1': 0.96,
                   'gru_k1': 0.9, 'shuffled_k4': 0.8})
    assert tv.t3(good, np.random.default_rng(0))['prediction_holds']
    bad = dict(good, repeated_k4=_cells({'x': 0.9})['x'])
    assert not tv.t3(bad, np.random.default_rng(0))['prediction_holds']


def test_t5_follows_the_ceiling_predictions():
    recs = _cells({'inertia0.0_k1': 0.95, 'inertia0.0_k4': 0.95, 'inertia0.75_k1': 0.8,
                   'inertia0.75_k4': 0.85, 'inertia0.96_k1': 0.6, 'inertia0.96_k4': 0.95})
    preds = {'0.0': 'absent', '0.75': 'descriptive', '0.96': 'present'}
    r = tv.t5(recs, preds, np.random.default_rng(0))
    assert r['prediction_holds'] and r['by_inertia']['0.75']['descriptive']


def test_t4_not_testable_below_five_percent_crashes():
    recs = {f'severe{c}': [dict(crash_rate_final_window=0.01, mean_crash_position_final_window=None)
                           for _ in range(10)] for c in (100, 150, 200)}
    assert tv.t4(recs, np.random.default_rng(0))['status'] == 'not testable'


def test_t4_slope_near_one():
    recs = {f'severe{c}': [dict(crash_rate_final_window=0.3, mean_crash_position_final_window=c + i % 3)
                           for i in range(10)] for c in (100, 150, 200)}
    r = tv.t4(recs, np.random.default_rng(0))
    assert r['status'] == 'tested' and r['prediction_holds'] and 0.8 <= r['slope'] <= 1.2
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_testbed_v8_verdicts.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement**

```python
"""
Revision 8 testbed verdicts (spec §4.4, §6, §0.6). Endpoint: normalized
distance. Equivalence margin 0.05. Holm within each experiment's
superiority family.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis import stats

MARGIN = 0.05
REPO = Path(__file__).resolve().parents[1]


def _nd(records, cell):
    return [r['normalized_distance'] for r in records[cell]]


def t2(records, rng) -> dict:
    sup = stats.superior(_nd(records, 'k2'), _nd(records, 'k1'), rng)
    eq3 = stats.equivalent(_nd(records, 'k3'), _nd(records, 'k2'), MARGIN, rng)
    eq4 = stats.equivalent(_nd(records, 'k4'), _nd(records, 'k2'), MARGIN, rng)
    return dict(k2_vs_k1=sup, k3_vs_k2=eq3, k4_vs_k2=eq4,
                prediction_holds=sup['holds'] and eq3['holds'] and eq4['holds'])


def t3(records, rng) -> dict:
    k1 = _nd(records, 'k1') if 'k1' in records else None
    rep = stats.equivalent(_nd(records, 'repeated_k4'), k1, MARGIN, rng)
    sups = {c: stats.superior(_nd(records, c), k1, rng) for c in ('ordered_k4', 'sighted_k1', 'gru_k1')}
    pv = {c: stats.bootstrap_pvalue_greater(_nd(records, c), k1, rng=rng) for c in sups}
    holm = stats.holm(pv)
    btw = stats.between(k1, _nd(records, 'shuffled_k4'), _nd(records, 'ordered_k4'), rng)
    return dict(repeated_equiv_k1=rep, superiority={c: dict(sups[c], p=pv[c], holm=holm[c]) for c in sups},
                shuffled_between=btw,
                prediction_holds=rep['holds'] and all(holm.values()) and btw['holds'])


def t4(records, rng) -> dict:
    rates = [r['crash_rate_final_window'] for recs in records.values() for r in recs]
    if min(np.mean([r['crash_rate_final_window'] for r in recs]) for recs in records.values()) < 0.05:
        return dict(status='not testable', min_arm_crash_rate=float(min(rates)))
    xs, ys = [], []
    for cell, recs in records.items():
        c = float(cell.replace('severe', ''))
        for r in recs:
            if r['mean_crash_position_final_window'] is not None:
                xs.append(c); ys.append(r['mean_crash_position_final_window'])
    xs, ys = np.asarray(xs), np.asarray(ys)
    slope = float(np.polyfit(xs, ys, 1)[0])
    boots = []
    for _ in range(2000):
        i = rng.integers(0, xs.size, xs.size)
        if np.unique(xs[i]).size > 1:
            boots.append(np.polyfit(xs[i], ys[i], 1)[0])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return dict(status='tested', slope=slope, lo=float(lo), hi=float(hi),
                prediction_holds=bool(0.8 <= slope <= 1.2))


def t5(records, t5_predictions: dict, rng) -> dict:
    by, ok = {}, True
    for inertia, pred in t5_predictions.items():
        k1 = _nd(records, f'inertia{float(inertia)}_k1'); k4 = _nd(records, f'inertia{float(inertia)}_k4')
        if pred == 'present':
            r = stats.superior(k4, k1, rng); r['holds_prediction'] = r['holds']
        elif pred == 'absent':
            r = stats.equivalent(k4, k1, MARGIN, rng); r['holds_prediction'] = r['holds']
        else:
            r = dict(stats.superior(k4, k1, rng), descriptive=True, holds_prediction=True)
        ok = ok and r['holds_prediction']
        by[str(inertia)] = r
    return dict(by_inertia=by, prediction_holds=ok)


def load_experiment(sweep_dir) -> dict:
    out: dict = {}
    for p in sorted(Path(sweep_dir).glob('*__seed*.json')):
        rec = json.loads(p.read_text())
        out.setdefault(rec['cell_id'], []).append(rec)
    return out
```

- [ ] **Step 4: Run the tests and the fast suite, then commit**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_testbed_v8_verdicts.py -v`
Expected: 5 passed.

```bash
git add analysis/testbed_v8_verdicts.py tests/test_testbed_v8_verdicts.py
git commit -m "analysis: Revision 8 testbed verdicts T2-T5"
```

---

### Task 7: Benchmark verdicts and the revision audit

**Files:**
- Create: `analysis/benchmark_verdicts.py`, `analysis/revision_audit.py`, `protocol/revision_classification.yaml`
- Test: `tests/test_benchmark_verdicts.py`, `tests/test_revision_audit.py`

**Interfaces:**
- Produces:
  - `benchmark_verdicts.env_verdict(records: dict[arm, list[float]], rng) -> dict`. Returns are normalized by the full arm's IQM. `prediction_holds` is true when all of these hold:
    - k1 < full (superior(full, k1))
    - k2 ≡ full and k4 ≡ full (±0.05)
    - repeated ≡ k1 (±0.05)
    - shuffled strictly between k1 and ordered k4
  - `revision_audit.build(spec_paths, classification) -> list[dict]`, whose rows are `revision, date, commit, what_changed, outcome_data_seen, changed_threshold_or_instrument`. The CLI writes `results/revision_audit.csv`.

- [ ] **Step 1: Write `protocol/revision_classification.yaml`** from the spec §0 history. It must have exactly these eight entries. Fill each `commit` with `git log --format=%h -S"Revision N" -- docs/specs/` or leave it `null`; the audit script fills it from git.

```yaml
# One row per spec revision (Revision 8 spec §3). outcome_data_seen: had any
# OUTCOME data (a study arm's result) been seen when the revision was written?
- {revision: 1, summary: "original testbed design", outcome_data_seen: false, kind: instrument}
- {revision: 2, summary: "redesign so the testbed instantiates its pathology (C1-C3)", outcome_data_seen: false, kind: instrument}
- {revision: 3, summary: "corrected braking invariant; testbed endpoint = finish rate", outcome_data_seen: false, kind: instrument+endpoint}
- {revision: 4, summary: "pre-register sweep budget; restate T1-T5 on finish rate", outcome_data_seen: false, kind: endpoint}
- {revision: 5, summary: "budget measured at 2M; flag that may refute H_obs", outcome_data_seen: false, kind: instrument}
- {revision: 6, summary: "grid tested the instrument, not the hypothesis; cap 400; trained-agent gate", outcome_data_seen: true, kind: instrument+threshold}
- {revision: 7, summary: "retract Revision 6's crash-rate gate; control-contrast gate", outcome_data_seen: true, kind: threshold}
- {revision: 8, summary: "ceiling-gated testbed, benchmarks, 700K DeepRacer cells with P and F; pre-freeze amendments in §0.6", outcome_data_seen: true, kind: instrument+threshold}
```

- [ ] **Step 2: Write the failing tests**

```python
# tests/test_benchmark_verdicts.py
import numpy as np

from analysis.benchmark_verdicts import env_verdict


def _r(v):
    return [v + 0.5 * i for i in range(10)]


def test_predicted_pattern_holds():
    recs = {'full': _r(500), 'masked_k1': _r(100), 'masked_k2': _r(498), 'masked_k4': _r(500),
            'masked_k4_repeated': _r(101), 'masked_k4_shuffled': _r(300), 'masked_gru': _r(450)}
    v = env_verdict(recs, np.random.default_rng(0))
    assert v['prediction_holds'] and abs(v['normalized']['full'] - 1.0) < 0.02


def test_capacity_leak_breaks_it():
    recs = {'full': _r(500), 'masked_k1': _r(100), 'masked_k2': _r(498), 'masked_k4': _r(500),
            'masked_k4_repeated': _r(400), 'masked_k4_shuffled': _r(300), 'masked_gru': _r(450)}
    assert not env_verdict(recs, np.random.default_rng(0))['prediction_holds']
```

```python
# tests/test_revision_audit.py
from pathlib import Path

import yaml

from analysis.revision_audit import build

ROOT = Path(__file__).resolve().parents[1]


def test_audit_has_eight_rows_with_required_fields():
    cls = yaml.safe_load((ROOT / 'protocol/revision_classification.yaml').read_text())
    rows = build([ROOT / 'docs/specs/2026-09-08-observability-plateau-study-design.md',
                  ROOT / 'docs/specs/2026-09-27-observability-study-rev8-design.md'], cls)
    assert [r['revision'] for r in rows] == list(range(1, 9))
    for r in rows:
        assert set(r) >= {'revision', 'date', 'commit', 'what_changed', 'outcome_data_seen', 'kind'}
    assert rows[5]['outcome_data_seen'] is True and rows[0]['outcome_data_seen'] is False
```

- [ ] **Step 3: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_benchmark_verdicts.py tests/test_revision_audit.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 4: Implement**

```python
# analysis/benchmark_verdicts.py
"""Revision 8 benchmark verdicts (spec §5, §0.6): returns normalized by the full arm's IQM, margin 0.05."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis import stats

MARGIN = 0.05


def env_verdict(records: dict, rng) -> dict:
    scale = stats.iqm(records['full'])
    n = {a: [x / scale for x in v] for a, v in records.items()}
    k1_below = stats.superior(n['full'], n['masked_k1'], rng)
    k2_eq = stats.equivalent(n['masked_k2'], n['full'], MARGIN, rng)
    k4_eq = stats.equivalent(n['masked_k4'], n['full'], MARGIN, rng)
    rep_eq = stats.equivalent(n['masked_k4_repeated'], n['masked_k1'], MARGIN, rng)
    shuf = stats.between(n['masked_k1'], n['masked_k4_shuffled'], n['masked_k4'], rng)
    return dict(normalized={a: stats.iqm(v) for a, v in n.items()}, k1_below_full=k1_below,
                k2_equiv_full=k2_eq, k4_equiv_full=k4_eq, repeated_equiv_k1=rep_eq, shuffled_between=shuf,
                prediction_holds=all(x['holds'] for x in (k1_below, k2_eq, k4_eq, rep_eq, shuf)))


def load(raw_dir) -> dict:
    out: dict = {}
    for p in sorted(Path(raw_dir).glob('*__*__seed*.json')):
        rec = json.loads(p.read_text())
        prov = rec['provenance']
        out.setdefault(prov['env'], {}).setdefault(prov['arm'], []).append(rec['final_window_return'])
    return out
```

```python
# analysis/revision_audit.py
"""The revision audit as data (Revision 8 spec §3): one row per spec revision, from git plus a hand classification."""
from __future__ import annotations

import csv
import re
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def _git(*args) -> str:
    return subprocess.run(['git', *args], capture_output=True, text=True, cwd=REPO).stdout.strip()


def build(spec_paths, classification) -> list[dict]:
    rows = []
    for c in classification:
        n = c['revision']
        log = _git('log', '--reverse', '--format=%h %ad', '--date=short', '-S', f'Revision {n}',
                   '--', *[str(p) for p in spec_paths])
        first = log.splitlines()[0].split() if log else [None, None]
        rows.append(dict(revision=n, date=first[1], commit=c.get('commit') or first[0],
                         what_changed=c['summary'], outcome_data_seen=bool(c['outcome_data_seen']),
                         kind=c['kind']))
    return rows


def main() -> None:
    cls = yaml.safe_load((REPO / 'protocol' / 'revision_classification.yaml').read_text())
    rows = build([REPO / 'docs/specs/2026-09-08-observability-plateau-study-design.md',
                  REPO / 'docs/specs/2026-09-27-observability-study-rev8-design.md'], cls)
    (REPO / 'results').mkdir(exist_ok=True)
    with open(REPO / 'results' / 'revision_audit.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'{len(rows)} revisions')


if __name__ == '__main__':
    main()
```

- [ ] **Step 5: Run the tests and the fast suite, then commit**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_benchmark_verdicts.py tests/test_revision_audit.py -v`
Expected: 3 passed.

```bash
git add analysis/benchmark_verdicts.py analysis/revision_audit.py protocol/revision_classification.yaml tests/test_benchmark_verdicts.py tests/test_revision_audit.py
git commit -m "analysis: benchmark verdicts and the revision audit"
```

---

### Task 8: `protocol.yaml` builder, predictions, deviations, cell hashes

**Files:**
- Create: `protocol/predictions.yaml`, `protocol/deviations.yaml`, `protocol/build_protocol.py`
- Test: `tests/test_build_protocol.py`

**Interfaces:**
- Consumes:
  - `results/ceiling_gate_adopted.json`
  - `results/learnability_gate.json`
  - `results/testbed_power.json`
  - `results/benchmark_gate.json`
  - `results/deepracer_power.json`
  - `pace/cells.yaml`
  - `protocol/predictions.yaml`
- Produces:
  - `cell_hash(fields: dict) -> str`, which is `src.run_record.config_hash`, so the hash matches the DeepRacer manifest convention.
  - `build(results_dir, repo) -> dict`. It raises `SystemExit` if any input is missing, if the ceiling or learnability gate is blocked, or if every benchmark environment is dropped.
  - CLI `python protocol/build_protocol.py [--check]`. It writes `protocol/protocol.yaml`, keys sorted, deterministic. `--check` rebuilds and compares against the committed file, exiting 1 on any difference.
  - The `protocol.yaml` sections:
    - `testbed`: overrides, budget, seeds, grids (the cell ids and their hashes over the defining overrides), margin, thresholds.
    - `benchmarks`: the passing envs with `variant_used`, arms, seeds, margin.
    - `deepracer`: cells with their fields and hashes, budget, seeds, criteria, family, equivalence margin, `geometry_procedure: analysis/geometry_prediction.py`, and `power: <deepracer_power.json contents>`.
    - `statistics`: n_boot, ci, rng seed.
    - `predictions`: copied from `predictions.yaml`.

- [ ] **Step 1: Write `protocol/predictions.yaml`**, verbatim from spec §4.4, §5 and §6

```yaml
testbed:
  T2: "k=2 > k=1 (superiority); k=3 and k=4 equivalent to k=2 within ±0.05"
  T3: "repeated equivalent to k=1 within ±0.05; ordered k=4, sighted and GRU each > k=1; shuffled between k=1 and ordered k=4"
  T4: "on crash episodes, regressing mean crash distance on corner position gives a slope in [0.8, 1.2]; not testable if blind crash rate < 5% in any arm"
  T5: "the (k=4 − k=1) effect is present where the ceiling gap ≥ 0.10, equivalent to 0 within ±0.05 where the gap < 0.03, descriptive otherwise"
benchmarks: "k=1 < full; k=2 and k=4 equivalent to full within ±0.05 normalised; repeated equivalent to k=1 within ±0.05; shuffled strictly between k=1 and ordered k=4"
deepracer:
  H_obs: "C plateaus; A and D escape and are equivalent; E does not escape; B shows at most a small effect; F does not escape"
  H_reward: "B escapes; A does not"
  H_capacity: "E escapes with A; D falls between C and A"
  H_dones: "F escapes"
  none: "no cell other than P escapes"
  geometry: "cell C's IQM endpoint within ±20% of the registered procedure's predicted step"
```

- [ ] **Step 2: Write `protocol/deviations.yaml`**

```yaml
# Changes after prereg-v8: date, what, reason, outcome_data_seen. Empty at the freeze.
[]
```

- [ ] **Step 3: Write the failing tests**

```python
# tests/test_build_protocol.py
import json
import shutil
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def results(tmp_path):
    (tmp_path / 'ceiling_gate_adopted.json').write_text(json.dumps(
        {'overrides': {'speed_noise_sigma': 0.04, 'mean_corner_spacing': 40.0, 'num_rays': 52},
         't5_predictions': {'0.0': 'absent', '0.75': 'descriptive', '0.96': 'present'}}))
    (tmp_path / 'learnability_gate.json').write_text(json.dumps({'passed': True, 'budget': 2_000_000}))
    (tmp_path / 'testbed_power.json').write_text(json.dumps({'n': 12}))
    (tmp_path / 'benchmark_gate.json').write_text(json.dumps({
        'CartPole-v1': {'passed': True, 'dropped': False, 'variant_used': 'zoo'},
        'Acrobot-v1': {'passed': True, 'dropped': False, 'variant_used': 'zoo'},
        'LunarLander-v3': {'passed': False, 'dropped': True, 'variant_used': None}}))
    (tmp_path / 'deepracer_power.json').write_text(json.dumps({'mde_steps': {'x1': 1.0}}))
    return tmp_path


def _build(results):
    import protocol.build_protocol as bp
    return bp.build(results, ROOT)


def test_builds_every_section_deterministically(results):
    a, b = _build(results), _build(results)
    assert a == b
    assert set(a) >= {'testbed', 'benchmarks', 'deepracer', 'statistics', 'predictions'}
    assert a['testbed']['budget'] == 2_000_000 and a['testbed']['seeds'] == list(range(12))
    assert set(a['benchmarks']['envs']) == {'CartPole-v1', 'Acrobot-v1'}
    assert set(a['deepracer']['cells']) == {'C', 'P', 'A', 'D', 'E', 'B', 'F'}
    assert all(len(c['hash']) == 16 for c in a['deepracer']['cells'].values())


def test_refuses_blocked_or_missing_inputs(results):
    (results / 'learnability_gate.json').write_text(json.dumps({'passed': False}))
    with pytest.raises(SystemExit):
        _build(results)
    (results / 'learnability_gate.json').unlink()
    with pytest.raises(SystemExit):
        _build(results)


def test_cell_hash_matches_the_run_record_convention():
    import protocol.build_protocol as bp
    from src.run_record import config_hash
    f = {'reward': 'v1', 'num_frames': 1, 'stack_mode': 'ordered', 'fix_dones': False}
    assert bp.cell_hash(f) == config_hash(f)
```

- [ ] **Step 4: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_build_protocol.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'protocol'`. Create `protocol/__init__.py`, empty, so the package imports.

- [ ] **Step 5: Implement `protocol/build_protocol.py`**

```python
"""
Assemble protocol/protocol.yaml from committed inputs (Revision 8 spec §3, §0.6).
It refuses to build when any input is missing or blocked. `--check` verifies
that the committed file is exactly what the inputs produce.

    python protocol/build_protocol.py [--check]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / 'deepracer'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from src.run_record import config_hash  # noqa: E402


def cell_hash(fields: dict) -> str:
    return config_hash(fields)


def _load(results: Path, name: str) -> dict:
    p = results / name
    if not p.exists():
        raise SystemExit(f'protocol build refused: {p} is missing')
    return json.loads(p.read_text())


def build(results, repo=REPO) -> dict:
    results, repo = Path(results), Path(repo)
    adopted = _load(results, 'ceiling_gate_adopted.json')
    learn = _load(results, 'learnability_gate.json')
    if not learn.get('passed'):
        raise SystemExit('protocol build refused: learnability gate did not pass')
    power = _load(results, 'testbed_power.json')
    bench = _load(results, 'benchmark_gate.json')
    envs = {e: v['variant_used'] for e, v in bench.items() if not v.get('dropped')}
    if not envs:
        raise SystemExit('protocol build refused: every benchmark environment was dropped')
    dr_power = _load(results, 'deepracer_power.json')
    cells = yaml.safe_load((repo / 'pace' / 'cells.yaml').read_text())
    preds = yaml.safe_load((repo / 'protocol' / 'predictions.yaml').read_text())
    seeds = list(range(int(power['n'])))
    grids = {
        'T2v8': [f'k{k}' for k in (1, 2, 3, 4)],
        'T3v8': ['sighted_k1', 'gru_k1', 'ordered_k4', 'repeated_k4', 'shuffled_k4'],
        'T4v8': [f'severe{c}' for c in (100, 150, 200)],
        'T5v8': [f'inertia{i}_k{k}' for i in (0.0, 0.75, 0.96) for k in (1, 4)],
    }
    return {
        'testbed': dict(overrides=adopted['overrides'], budget=int(learn['budget']), seeds=seeds,
                        grids=grids, margin=0.05, t5_predictions=adopted.get('t5_predictions'),
                        overrides_hash=cell_hash(adopted['overrides'])),
        'benchmarks': dict(envs=envs, seeds=list(range(10)), margin=0.05,
                           arms=['full', 'masked_k1', 'masked_k2', 'masked_k4', 'masked_k4_repeated',
                                 'masked_k4_shuffled', 'masked_gru']),
        'deepracer': dict(budget=int(cells['budget']), seeds=cells['seeds'], world=cells['world'],
                          cells={c: dict(f, hash=cell_hash(f)) for c, f in cells['cells'].items()},
                          bin_steps=30_000, plateau_band=[28, 42], escape_primary_mean=50,
                          escape_secondary_rise=15, cell_escape_min=3, c_reproduce_min=4,
                          family=['A', 'D', 'E', 'B', 'F'], d_equiv_a_margin_steps=10.0,
                          geometry_procedure='analysis/geometry_prediction.py', geometry_tolerance=0.20,
                          power=dr_power),
        'statistics': dict(n_boot=10_000, ci=0.95, rng_seed=0, equivalence='CI inside ±margin',
                           superiority='CI lower bound > 0', multiplicity='Holm within declared families'),
        'predictions': preds,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true')
    a = p.parse_args(argv)
    text = yaml.safe_dump(build(REPO / 'results'), sort_keys=True, allow_unicode=True)
    target = REPO / 'protocol' / 'protocol.yaml'
    if a.check:
        ok = target.exists() and target.read_text() == text
        print('protocol.yaml matches its inputs' if ok else 'protocol.yaml DIFFERS from its inputs')
        return 0 if ok else 1
    target.write_text(text)
    print(f'wrote {target}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
```

- [ ] **Step 6: Run the tests and the fast suite, then commit** (the real `protocol.yaml` is built in Task 10)

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_build_protocol.py -v`
Expected: 3 passed.

```bash
git add protocol/__init__.py protocol/predictions.yaml protocol/deviations.yaml protocol/build_protocol.py tests/test_build_protocol.py
git commit -m "protocol: deterministic protocol.yaml builder, predictions and deviations log"
```

---

### Task 9: `analysis/all.py`, the one command with hash enforcement

**Files:**
- Create: `analysis/all.py`
- Test: `tests/test_analysis_all.py`

**Interfaces:**
- Consumes: `protocol/protocol.yaml` and the tier verdict modules.
- Produces: `python -m analysis.all [--results DIR]`. It writes:
  - `results/revision_audit.csv`
  - `results/testbed_verdicts.json` (if T*v8 records exist)
  - `results/benchmark_verdicts.json` (if bench records exist)
  - `results/deepracer_verdicts.json` (if DeepRacer run dirs exist)
  - `results/summary.md`, a table of every prediction with confirmed / refuted / not testable / not yet run

  Before analyzing any DeepRacer run, it recomputes the cell hash from the run manifest's `config` fields (`reward`, `num_frames`, `stack_mode`, `fix_dones`), compares it to `protocol.yaml`, and raises `SystemExit` naming the run on a mismatch.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_analysis_all.py
import json

import pytest
import yaml

import analysis.all as aa


def test_refuses_a_run_whose_cell_fields_do_not_match_the_protocol(tmp_path):
    protocol = {'deepracer': {'cells': {'C': {'reward': 'v1', 'num_frames': 1, 'stack_mode': 'ordered',
                                              'fix_dones': False, 'hash': 'abc'}}}}
    manifest = {'config': {'reward': 'v2', 'num_frames': 1, 'stack_mode': 'ordered', 'fix_dones': False}}
    with pytest.raises(SystemExit, match='C_seed0'):
        aa.check_deepracer_run('C', 0, manifest, protocol)


def test_accepts_a_matching_run():
    from protocol.build_protocol import cell_hash
    f = {'reward': 'v1', 'num_frames': 1, 'stack_mode': 'ordered', 'fix_dones': False}
    protocol = {'deepracer': {'cells': {'C': dict(f, hash=cell_hash(f))}}}
    aa.check_deepracer_run('C', 0, {'config': dict(f, seed=0)}, protocol)


def test_summary_lists_not_yet_run_when_there_is_no_data(tmp_path):
    out = aa.run(results=tmp_path, protocol={'predictions': {'testbed': {'T2': 'x'}, 'benchmarks': 'y',
                                                             'deepracer': {'H_obs': 'z'}}},
                 testbed_root=tmp_path / 'none', bench_root=tmp_path / 'none', deepracer_root=tmp_path / 'none')
    text = (tmp_path / 'summary.md').read_text()
    assert 'not yet run' in text and out['summary_rows'] >= 3
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_analysis_all.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `analysis/all.py`**

```python
"""
One command regenerates every result (Revision 8 spec §3):

    python -m analysis.all [--results results]

It reads only raw run records plus protocol/protocol.yaml. DeepRacer runs
whose cell-defining fields don't reproduce the protocol hash are refused.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / 'deepracer'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from protocol.build_protocol import cell_hash  # noqa: E402

CELL_FIELDS = ('reward', 'num_frames', 'stack_mode', 'fix_dones')


def check_deepracer_run(cell: str, seed: int, manifest: dict, protocol: dict) -> None:
    expected = protocol['deepracer']['cells'][cell]
    fields = {k: manifest['config'].get(k) for k in CELL_FIELDS}
    if cell_hash(fields) != cell_hash({k: expected[k] for k in CELL_FIELDS}):
        raise SystemExit(f'{cell}_seed{seed}: cell fields {fields} do not match protocol.yaml; refusing to analyze')


def _write(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=float))


def run(results, protocol, testbed_root, bench_root, deepracer_root) -> dict:
    results = Path(results); results.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    preds = protocol.get('predictions', {})
    # testbed
    tb = {}
    for exp in ('T2v8', 'T3v8', 'T4v8', 'T5v8'):
        d = Path(testbed_root) / exp
        if d.exists() and any(d.glob('*.json')):
            from analysis import testbed_v8_verdicts as tv
            recs = tv.load_experiment(d)
            fn = {'T2v8': tv.t2, 'T3v8': tv.t3, 'T4v8': tv.t4}.get(exp)
            tb[exp] = fn(recs, rng) if fn else tv.t5(recs, protocol['testbed']['t5_predictions'], rng)
    if tb:
        _write(results / 'testbed_verdicts.json', tb)
    for k in (preds.get('testbed') or {}):
        v = tb.get(f'{k}v8')
        rows.append((f'testbed {k}', 'not yet run' if v is None else
                     ('not testable' if v.get('status') == 'not testable' else
                      'confirmed' if v.get('prediction_holds') else 'refuted')))
    # benchmarks
    bv = {}
    if Path(bench_root).exists() and any(Path(bench_root).glob('*.json')):
        from analysis import benchmark_verdicts as bvm
        bv = {env: bvm.env_verdict(recs, rng) for env, recs in bvm.load(bench_root).items()}
        _write(results / 'benchmark_verdicts.json', bv)
    rows.append(('benchmarks', 'not yet run' if not bv else
                 ', '.join(f"{e}: {'confirmed' if v['prediction_holds'] else 'refuted'}" for e, v in bv.items())))
    # deepracer
    dv_out = {}
    if Path(deepracer_root).exists() and any(Path(deepracer_root).glob('*_seed*')):
        from analysis import deepracer_verdicts as dv
        runs = dv.load_runs(deepracer_root)
        for cell, seeds in runs.items():
            for i, r in enumerate(seeds):
                check_deepracer_run(cell, i, r['manifest'], protocol)
        v = dv.cell_verdicts(runs); comps = dv.comparisons(runs, rng)
        dv_out = dict(verdicts=v, comparisons=comps, hypotheses=dv.hypothesis_table(v, comps))
        _write(results / 'deepracer_verdicts.json', dv_out)
    for h in (preds.get('deepracer') or {}):
        hv = dv_out.get('hypotheses', {}).get(h)
        rows.append((f'deepracer {h}', 'not yet run' if hv is None else
                     ('consistent' if hv['consistent'] else 'inconsistent')))
    lines = ['| prediction | status |', '|---|---|'] + [f'| {a} | {b} |' for a, b in rows]
    (results / 'summary.md').write_text('\n'.join(lines) + '\n')
    return dict(summary_rows=len(rows))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', default=str(REPO / 'results'))
    a = p.parse_args(argv)
    protocol = yaml.safe_load((REPO / 'protocol' / 'protocol.yaml').read_text())
    from analysis import revision_audit
    revision_audit.main()
    run(a.results, protocol, REPO / 'deepracer' / 'sweeps', REPO / 'deepracer' / 'sweeps' / 'rev8' / 'bench',
        REPO / 'deepracer' / 'sweeps' / 'rev8' / 'deepracer')   # copy ICE run dirs here
    return 0


if __name__ == '__main__':
    sys.exit(main())
```

- [ ] **Step 4: Run the tests and the fast suite, then commit**

Run: `~/miniconda3/envs/deepracer/bin/python -m pytest tests/test_analysis_all.py -v`, then the fast suite.
Expected: 3 passed.

```bash
git add analysis/all.py tests/test_analysis_all.py
git commit -m "analysis: one command regenerates results/, refusing runs that don't match the protocol"
```

---

### Task 10: The freeze (needs every gate output and the user's OK)

**Files:** generated `protocol/protocol.yaml`; then the git tag `prereg-v8`.

- [ ] **Step 1: Check the inputs.** All five must exist:
  - `results/ceiling_gate_adopted.json`, from Plan 2 Task 10. If the search ended BLOCKED, **stop**: there is no testbed to freeze. Report this to the user with `results/ceiling_search.csv`.
  - `results/learnability_gate.json` with `passed: true`, from Plan 2 Task 11.
  - `results/testbed_power.json`, from Plan 2 Task 12.
  - `results/benchmark_gate.json`, from Plan 3 Task 8.
  - `results/deepracer_power.json`, from Task 4.

- [ ] **Step 2: Build and self-check**

```bash
~/miniconda3/envs/deepracer/bin/python protocol/build_protocol.py && ~/miniconda3/envs/deepracer/bin/python protocol/build_protocol.py --check
```

- [ ] **Step 3: Run the dry-runs against the frozen inputs**

```bash
~/miniconda3/envs/deepracer/bin/python deepracer/testbed/sweep.py --experiment T2v8 --dry-run && ~/miniconda3/envs/deepracer/bin/python deepracer/benchmarks/sweep.py --dry-run && ~/miniconda3/envs/deepracer/bin/python -m analysis.all
```

Expected: the run counts print, and `results/summary.md` lists every prediction as "not yet run".

- [ ] **Step 4: Commit the frozen protocol**

```bash
git add protocol/protocol.yaml results/revision_audit.csv results/summary.md
git commit -m "protocol: freeze Revision 8 (prereg-v8)"
```

- [ ] **Step 5: Ask the user, then tag.** Show the user the `protocol.yaml` summary: the testbed configuration, budget and seeds; the benchmark environments; the DeepRacer cells. Only on an explicit yes:

```bash
git tag -a prereg-v8 -m "Revision 8 pre-registration: protocol.yaml frozen before any outcome run"
```

Do not push the tag. Pushing publishes it, and that is the user's call.
