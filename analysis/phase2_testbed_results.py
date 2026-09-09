"""
Phase 2 -- Testbed verdict (T1-T5), against the pre-declared criteria of
`docs/specs/2026-09-08-observability-plateau-study-design.md` §5.1 and §6.

Written after the grid (`deepracer/testbed/sweep.py`) but the statistics
and the pre-declared predictions it checks against are fixed by the spec, not
chosen after seeing results. No `rliable` dependency -- IQM, the stratified
bootstrap, probability of improvement and the permutation test are all
implemented directly below (they are short), per the task's own instruction.

Primary endpoint (spec §0 Revision 4): finish rate over the final 10% of
training steps. Mean episodic length and crash rate are reported alongside
as descriptive statistics only, per Revision 3/4 -- they do not decide
anything here.

Run as: python analysis/phase2_testbed_results.py
"""
from __future__ import annotations

import glob
import json
import math
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SWEEP_DIR = REPO_ROOT / 'deepracer' / 'sweeps'

RNG_SEED = 0            # fixed so the bootstrap/permutation CIs and p-values are reproducible
N_BOOT = 10_000
N_PERM = 20_000
CI = 0.95


# --------------------------------------------------------------------------
# Estimators (Agarwal et al., "Deep RL at the Edge of the Statistical
# Precipice", NeurIPS 2021). Implemented directly rather than importing
# `rliable` so this script has no dependency beyond numpy.
# --------------------------------------------------------------------------

def iqm(values) -> float:
    """
    Interquartile mean: the mean of the middle 50% of `values` (bottom and
    top 25% trimmed). Same trimming rule as `scipy.stats.trim_mean(values,
    0.25)` and what `rliable.aggregate.aggregate_IQM` calls under the hood --
    reproduced here rather than imported so this module has no scipy/rliable
    dependency. With n=10 (T1-T4) this keeps the middle 6 seeds; with n=5
    (T5) the middle 3.
    """
    arr = np.sort(np.asarray(values, dtype=float))
    n = arr.shape[0]
    if n == 0:
        return float('nan')
    lowercut = int(0.25 * n)
    uppercut = n - lowercut
    if uppercut <= lowercut:
        # n < 4: trimming would remove everything: fall back to the plain
        # mean rather than dividing by zero or returning nan on a small cell.
        return float(arr.mean())
    return float(arr[lowercut:uppercut].mean())


def bootstrap_ci(statistic_fn, *samples, n_boot: int = N_BOOT, ci: float = CI,
                  rng: np.random.Generator | None = None) -> tuple[float, float, float]:
    """
    Stratified bootstrap: each of `samples` (one array per seed-level group,
    e.g. one per cell being compared) is resampled with replacement
    independently ("stratified" by group) `n_boot` times; `statistic_fn` is
    applied to each resampled draw. Returns (point estimate on the original
    data, CI low, CI high) using the percentile method.
    """
    rng = rng if rng is not None else np.random.default_rng(RNG_SEED)
    arrays = [np.asarray(s, dtype=float) for s in samples]
    point = statistic_fn(*arrays)
    boot_stats = np.empty(n_boot)
    for b in range(n_boot):
        draws = [rng.choice(a, size=a.shape[0], replace=True) for a in arrays]
        boot_stats[b] = statistic_fn(*draws)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boot_stats, [alpha, 1.0 - alpha])
    return float(point), float(lo), float(hi)


def iqm_ci(values, n_boot: int = N_BOOT, ci: float = CI,
           rng: np.random.Generator | None = None) -> tuple[float, float, float]:
    return bootstrap_ci(lambda v: iqm(v), values, n_boot=n_boot, ci=ci, rng=rng)


def iqm_diff_ci(x, y, n_boot: int = N_BOOT, ci: float = CI,
                 rng: np.random.Generator | None = None) -> tuple[float, float, float]:
    """IQM(x) - IQM(y) with a stratified-bootstrap CI (x and y resampled independently)."""
    return bootstrap_ci(lambda a, b: iqm(a) - iqm(b), x, y, n_boot=n_boot, ci=ci, rng=rng)


def probability_of_improvement(x, y) -> float:
    """
    P(X > Y): the nonparametric probability-of-superiority estimator (ties
    count as half a win), computed directly over all pairs -- the same
    definition rliable's `probability_of_improvement` reports. O(len(x)*len(y)),
    fine at the seed counts here (n <= 10).
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    wins = (x[:, None] > y[None, :]).sum() + 0.5 * (x[:, None] == y[None, :]).sum()
    return float(wins / (x.shape[0] * y.shape[0]))


def probability_of_improvement_ci(x, y, n_boot: int = N_BOOT, ci: float = CI,
                                    rng: np.random.Generator | None = None) -> tuple[float, float, float]:
    return bootstrap_ci(probability_of_improvement, x, y, n_boot=n_boot, ci=ci, rng=rng)


def permutation_test_interaction(ratio_k1, ratio_k4, absolute_k1, absolute_k4,
                                  n_perm: int = N_PERM,
                                  rng: np.random.Generator | None = None) -> tuple[float, float]:
    """
    T1's pre-declared interaction test (spec §6): a permutation test on the
    interaction contrast of the reward x observability 2x2,

        contrast = (mean(absolute_k4) - mean(absolute_k1))
                 - (mean(ratio_k4)    - mean(ratio_k1))

    Null: no interaction (main effects of reward and observability may still
    be nonzero). The permutation preserves each reward stratum's marginal
    distribution -- it independently reshuffles which seeds are labeled k1
    vs. k4 *within* the ratio stratum and, separately, within the absolute
    stratum -- rather than pooling and reshuffling all 40 values together
    (which would test the stronger, uninteresting null that all four cells
    are identically distributed). Two-sided p-value: the fraction of
    permuted |contrast| at least as extreme as the observed one.
    """
    rng = rng if rng is not None else np.random.default_rng(RNG_SEED)
    ratio_k1, ratio_k4 = np.asarray(ratio_k1, dtype=float), np.asarray(ratio_k4, dtype=float)
    absolute_k1, absolute_k4 = np.asarray(absolute_k1, dtype=float), np.asarray(absolute_k4, dtype=float)

    def contrast(rk1, rk4, ak1, ak4):
        return (ak4.mean() - ak1.mean()) - (rk4.mean() - rk1.mean())

    observed = contrast(ratio_k1, ratio_k4, absolute_k1, absolute_k4)

    ratio_pool = np.concatenate([ratio_k1, ratio_k4])
    n_ratio_k1 = ratio_k1.shape[0]
    absolute_pool = np.concatenate([absolute_k1, absolute_k4])
    n_absolute_k1 = absolute_k1.shape[0]

    null = np.empty(n_perm)
    for p in range(n_perm):
        r = rng.permutation(ratio_pool)
        a = rng.permutation(absolute_pool)
        null[p] = contrast(r[:n_ratio_k1], r[n_ratio_k1:], a[:n_absolute_k1], a[n_absolute_k1:])

    p_value = float(np.mean(np.abs(null) >= abs(observed)))
    return float(observed), p_value


def stratified_bootstrap_slope(x_to_ys: dict[float, list[float]], n_boot: int = N_BOOT,
                                 ci: float = CI,
                                 rng: np.random.Generator | None = None) -> tuple[float, float, float]:
    """
    OLS slope of y on x, with a stratified-bootstrap CI: each x-stratum's y
    values are resampled with replacement independently, then pooled with
    the (fixed) x values and refit, `n_boot` times. Used for T4's regression
    of mean crash position on `first_corner_at`.
    """
    rng = rng if rng is not None else np.random.default_rng(RNG_SEED)
    xs = np.array(sorted(x_to_ys))
    ys_by_x = {x: np.asarray(x_to_ys[x], dtype=float) for x in xs}

    def fit_slope(ys_by_x_local):
        all_x, all_y = [], []
        for x in xs:
            ys = ys_by_x_local[x]
            all_x.extend([x] * len(ys))
            all_y.extend(ys)
        all_x, all_y = np.asarray(all_x, dtype=float), np.asarray(all_y, dtype=float)
        slope, _intercept = np.polyfit(all_x, all_y, deg=1)
        return float(slope)

    point = fit_slope(ys_by_x)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        resampled = {x: rng.choice(ys, size=ys.shape[0], replace=True) for x, ys in ys_by_x.items()}
        boot[b] = fit_slope(resampled)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boot, [alpha, 1.0 - alpha])
    return point, float(lo), float(hi)


# --------------------------------------------------------------------------
# Loading sweep results
# --------------------------------------------------------------------------

def load_experiment(sweep_dir: str) -> dict[str, list[dict]]:
    """
    cell_id -> list of per-seed result records, sorted by seed. `sweep_dir`
    is the directory under deepracer/sweeps/ -- normally the experiment
    name, but the T1 budget-robustness check (spec §0 Revision 5) writes its
    500k-step run to a differently-named directory (`T1_budget500k`) so it
    cannot collide with the production `T1` (2,000,000-step) directory.
    """
    pattern = str(SWEEP_DIR / sweep_dir / '*.json')
    by_cell: dict[str, list[dict]] = {}
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            record = json.load(f)
        by_cell.setdefault(record['cell_id'], []).append(record)
    for cell_id in by_cell:
        by_cell[cell_id].sort(key=lambda r: r['seed'])
    return by_cell


def finish_rates(records: list[dict]) -> list[float]:
    return [r['finish_rate'] for r in records]


def fmt_ci(point: float, lo: float, hi: float) -> str:
    return f'{point:+.3f} [{lo:+.3f}, {hi:+.3f}]'


def print_cell_summary(cell_id: str, records: list[dict]) -> None:
    fr = finish_rates(records)
    seeds = [r['seed'] for r in records]
    p, lo, hi = iqm_ci(fr)
    mean_len = np.mean([r['mean_length_final_window'] for r in records])
    crash_r = np.mean([r['crash_rate_final_window'] for r in records])
    print(f'    {cell_id:24s} n={len(fr):2d}  IQM finish_rate={p:.3f} '
          f'[{lo:.3f}, {hi:.3f}]   mean_len={mean_len:6.1f}  crash_rate={crash_r:.2f}')
    print(f'      per-seed finish_rate (seed:value): '
          + ', '.join(f'{s}:{v:.2f}' for s, v in zip(seeds, fr)))


# --------------------------------------------------------------------------
# T1
# --------------------------------------------------------------------------

def compute_t1_verdict(by_cell: dict[str, list[dict]], rng: np.random.Generator) -> dict:
    """
    The T1 statistics and verdict classification, factored out of the report
    so the pre-registered budget-robustness check (spec §0 Revision 5) can
    run it twice -- at 2,000,000 and 500,000 steps -- and compare the
    classification, not just eyeball two printouts.
    """
    ratio_k1, ratio_k4 = finish_rates(by_cell['ratio_k1']), finish_rates(by_cell['ratio_k4'])
    absolute_k1, absolute_k4 = finish_rates(by_cell['absolute_k1']), finish_rates(by_cell['absolute_k4'])

    obs_effect = iqm_diff_ci(ratio_k4 + absolute_k4, ratio_k1 + absolute_k1, rng=rng)
    reward_effect = iqm_diff_ci(absolute_k1 + absolute_k4, ratio_k1 + ratio_k4, rng=rng)
    contrast, p_interaction = permutation_test_interaction(
        ratio_k1, ratio_k4, absolute_k1, absolute_k4, rng=rng,
    )

    obs_detectable = not (obs_effect[1] <= 0 <= obs_effect[2])
    reward_detectable = not (reward_effect[1] <= 0 <= reward_effect[2])
    obs_large = obs_detectable and abs(obs_effect[0]) > abs(reward_effect[0])
    interaction_present = p_interaction < 0.05

    if obs_large and not reward_detectable and not interaction_present:
        label = 'MATCHES'
    elif reward_detectable and abs(reward_effect[0]) >= abs(obs_effect[0]):
        label = 'CONTRADICTS_H_OBS_FRAMING'
    elif interaction_present:
        label = 'CONTRADICTS_NO_INTERACTION'
    else:
        label = 'PARTIAL'

    return {
        'obs_effect': obs_effect, 'reward_effect': reward_effect,
        'contrast': contrast, 'p_interaction': p_interaction,
        'obs_detectable': obs_detectable, 'reward_detectable': reward_detectable,
        'interaction_present': interaction_present, 'label': label,
    }


def print_t1_verdict(v: dict) -> None:
    print(f'\n  Observability main effect (k4 - k1, pooled over reward): {fmt_ci(*v["obs_effect"])}')
    print(f'  Reward main effect (absolute - ratio, pooled over k):    {fmt_ci(*v["reward_effect"])}')
    print(f'  Interaction contrast: {v["contrast"]:+.3f}   permutation p = {v["p_interaction"]:.4f} '
          f'({N_PERM} permutations)')
    print('\n  VERDICT vs. pre-declared prediction:')
    print(f'    observability main effect: {"DETECTED" if v["obs_detectable"] else "not detected"} '
          f'(CI {"excludes" if v["obs_detectable"] else "includes"} 0)')
    print(f'    reward main effect:        {"DETECTED" if v["reward_detectable"] else "not detected"} '
          f'(CI {"excludes" if v["reward_detectable"] else "includes"} 0)')
    print(f'    interaction:               {"PRESENT" if v["interaction_present"] else "absent"} '
          f'(p {"<" if v["interaction_present"] else ">="} 0.05)')
    if v['label'] == 'MATCHES':
        print('    -> MATCHES prediction: large observability effect, small/no reward effect, no interaction.')
    elif v['label'] == 'CONTRADICTS_H_OBS_FRAMING':
        print('    -> CONTRADICTS H_obs\'s framing: reward main effect is comparable to or larger than '
              'observability. Report this plainly -- it is a pre-declared possible outcome.')
    elif v['label'] == 'CONTRADICTS_NO_INTERACTION':
        print('    -> CONTRADICTS the "no interaction" prediction: reward and observability interact. '
              'Report this plainly.')
    else:
        print('    -> PARTIAL match; see the effect sizes above rather than a single label.')


def report_t1(rng: np.random.Generator, sweep_dir: str = 'T1', label: str = 'T1 (2,000,000 steps)') -> dict | None:
    print('\n' + '=' * 78)
    print(f'{label} -- reward {{ratio, absolute}} x observability {{k=1, k=4}}')
    print('Pre-declared prediction: large observability main effect, small reward')
    print('main effect, no interaction.')
    print('=' * 78)
    by_cell = load_experiment(sweep_dir)
    expected = {'ratio_k1', 'ratio_k4', 'absolute_k1', 'absolute_k4'}
    if set(by_cell) != expected:
        print(f'  INCOMPLETE: found cells {sorted(by_cell)}, expected {sorted(expected)}')
        return None
    for cell_id in ('ratio_k1', 'ratio_k4', 'absolute_k1', 'absolute_k4'):
        print_cell_summary(cell_id, by_cell[cell_id])

    verdict = compute_t1_verdict(by_cell, rng)
    print_t1_verdict(verdict)
    return verdict


def report_t1_budget_robustness(rng_2m: np.random.Generator, rng_500k: np.random.Generator) -> None:
    """
    Spec §0 Revision 5's pre-registered check: T1 run at both 2,000,000 and
    500,000 steps. Conclusions must not depend on the budget -- if the two
    verdicts differ, that divergence is reported as the finding, not
    resolved by preferring one budget's result.
    """
    print('\n' + '=' * 78)
    print('T1 BUDGET-ROBUSTNESS CHECK (spec §0 Revision 5): 2,000,000 vs. 500,000 steps')
    print('=' * 78)
    v2m = report_t1(rng_2m, sweep_dir='T1', label='T1 @ 2,000,000 steps (production)')
    v500k = report_t1(rng_500k, sweep_dir='T1_budget500k', label='T1 @ 500,000 steps (robustness check)')

    print('\n' + '-' * 78)
    if v2m is None or v500k is None:
        print('  INCOMPLETE: cannot compare budgets until both T1 runs have finished.')
        return
    if v2m['label'] == v500k['label']:
        print(f'  BUDGET-ROBUST: both budgets give the same verdict ({v2m["label"]}).')
    else:
        print(f'  BUDGET-DEPENDENT RESULT: 2M gives {v2m["label"]}, 500k gives {v500k["label"]}.')
        print('  Per spec §0 Revision 5, this divergence IS the finding -- reported as such, not')
        print('  resolved by preferring either budget\'s verdict.')
    print('-' * 78)


# --------------------------------------------------------------------------
# T2
# --------------------------------------------------------------------------

def report_t2(rng: np.random.Generator) -> None:
    print('\n' + '=' * 78)
    print('T2 -- k in {1,2,3,4}, v1 (ratio) reward held')
    print('Pre-declared prediction: a step at k=1->2 (information); a smooth curve')
    print('in k would indicate capacity and refute H_obs as stated.')
    print('=' * 78)
    by_cell = load_experiment('T2')
    expected = {'k1', 'k2', 'k3', 'k4'}
    if set(by_cell) != expected:
        print(f'  INCOMPLETE: found cells {sorted(by_cell)}, expected {sorted(expected)}')
        return
    for cell_id in ('k1', 'k2', 'k3', 'k4'):
        print_cell_summary(cell_id, by_cell[cell_id])

    fr = {k: finish_rates(by_cell[k]) for k in ('k1', 'k2', 'k3', 'k4')}
    d12 = iqm_diff_ci(fr['k2'], fr['k1'], rng=rng)
    d23 = iqm_diff_ci(fr['k3'], fr['k2'], rng=rng)
    d34 = iqm_diff_ci(fr['k4'], fr['k3'], rng=rng)

    print(f'\n  IQM diff k2-k1: {fmt_ci(*d12)}')
    print(f'  IQM diff k3-k2: {fmt_ci(*d23)}')
    print(f'  IQM diff k4-k3: {fmt_ci(*d34)}')

    jump_12 = abs(d12[0])
    later = abs(d23[0]) + abs(d34[0])
    step_12_significant = not (d12[1] <= 0 <= d12[2])
    later_significant = not (d23[1] <= 0 <= d23[2]) or not (d34[1] <= 0 <= d34[2])

    print('\n  VERDICT:')
    if step_12_significant and jump_12 > later and not later_significant:
        print('    -> STEP at k=1->2: the jump from k=1 to k=2 dominates and k=2->3->4 are flat.')
        print('       Consistent with H_obs as stated (one finite difference recovers velocity).')
    elif not step_12_significant and later_significant:
        print('    -> SMOOTH in k, with the *later* transitions doing the work, not k=1->2.')
        print('       This REFUTES H_obs as stated -- report it plainly.')
    elif jump_12 > 0 and later > 0 and abs(jump_12 - later) / max(jump_12, later, 1e-9) < 0.25:
        print('    -> SMOOTH/GRADUAL in k: no single dominant step. This REFUTES H_obs as stated.')
    else:
        print('    -> Mixed pattern -- see the per-transition CIs above rather than a single label.')


# --------------------------------------------------------------------------
# T3
# --------------------------------------------------------------------------

def report_t3(rng: np.random.Generator, t1_by_cell: dict[str, list[dict]] | None) -> None:
    print('\n' + '=' * 78)
    print('T3 -- k=1+explicit velocity . k=4 shuffled . GRU at k=1')
    print('Pre-declared prediction: explicit velocity and GRU escape; shuffled')
    print('stacking (the capacity control) does not.')
    print('=' * 78)
    by_cell = load_experiment('T3')
    expected = {'explicit_velocity_k1', 'shuffled_k4', 'gru_k1'}
    if set(by_cell) != expected:
        print(f'  INCOMPLETE: found cells {sorted(by_cell)}, expected {sorted(expected)}')
        return
    for cell_id in ('explicit_velocity_k1', 'shuffled_k4', 'gru_k1'):
        print_cell_summary(cell_id, by_cell[cell_id])

    if t1_by_cell is None or 'absolute_k1' not in t1_by_cell:
        print('\n  Cannot form a baseline: T3\'s arms hold reward at the TestbedConfig default '
              '(\'absolute\'), which is not itself a T3 cell -- the matching blind baseline is '
              'T1\'s absolute_k1 cell. Run T1 to get a verdict here.')
        return
    baseline = finish_rates(t1_by_cell['absolute_k1'])
    print(f'\n  Blind baseline (T1 absolute_k1, blind/k=1/MLP, same reward form): n={len(baseline)}, '
          f'IQM finish_rate={iqm(baseline):.3f}')

    print('\n  VERDICT (escape = IQM diff CI excludes 0 and is positive vs. the baseline above):')
    escapes = {}
    for cell_id in ('explicit_velocity_k1', 'shuffled_k4', 'gru_k1'):
        arm = finish_rates(by_cell[cell_id])
        diff = iqm_diff_ci(arm, baseline, rng=rng)
        poi = probability_of_improvement(arm, baseline)
        escaped = diff[1] > 0
        escapes[cell_id] = escaped
        print(f'    {cell_id:24s} diff vs baseline = {fmt_ci(*diff)}   P(arm > baseline)={poi:.2f}'
              f'   -> {"ESCAPES" if escaped else "does not escape"}')

    ev_ok = escapes['explicit_velocity_k1']
    gru_ok = escapes['gru_k1']
    shuffled_ok = escapes['shuffled_k4']
    if ev_ok and gru_ok and not shuffled_ok:
        print('\n    -> MATCHES prediction: both direct routes to velocity escape; shuffled '
              'stacking (capacity control) does not. H_capacity excluded.')
    elif shuffled_ok:
        print('\n    -> CONTRADICTS the capacity-control prediction: shuffled stacking escapes too. '
              'H_capacity is NOT excluded by this arm. Report this plainly.')
    elif not ev_ok:
        print('\n    -> CONTRADICTS prediction: even explicit velocity does not escape. This points at '
              'an instrument problem (explicit velocity is the least ambiguous route) more than a '
              'result -- inspect the learning gate before trusting the other T3 arms.')
    elif not gru_ok:
        print('\n    -> Explicit velocity escapes but the GRU route does not. Report plainly; see the '
              'design note in deepracer/testbed/recurrent_policy.py on the recurrent trainer\'s '
              'segment-based (not fully truncated) BPTT before concluding this is about memory per se.')


# --------------------------------------------------------------------------
# T4
# --------------------------------------------------------------------------

def report_t4(rng: np.random.Generator) -> None:
    print('\n' + '=' * 78)
    print('T4 -- first_corner_at in {100, 150, 200}, k=1 (blind)')
    print('Pre-declared prediction: mean crash position tracks first_corner_at, slope ~= 1.')
    print('=' * 78)
    by_cell = load_experiment('T4')
    expected = {'corner100', 'corner150', 'corner200'}
    if set(by_cell) != expected:
        print(f'  INCOMPLETE: found cells {sorted(by_cell)}, expected {sorted(expected)}')
        return

    x_to_ys: dict[float, list[float]] = {}
    for cell_id, corner in (('corner100', 100.0), ('corner150', 150.0), ('corner200', 200.0)):
        records = by_cell[cell_id]
        positions = [r['mean_crash_position_final_window'] for r in records]
        n_missing = sum(1 for p in positions if p is None)
        positions = [p for p in positions if p is not None]
        fr = finish_rates(records)
        p, lo, hi = iqm_ci(fr)
        print(f'    {cell_id:12s} first_corner_at={corner:.0f}  n={len(records)} '
              f'({n_missing} with no crash in the final window)')
        print(f'      IQM finish_rate={p:.3f} [{lo:.3f},{hi:.3f}]   '
              f'mean_crash_position per seed: {[f"{v:.1f}" for v in positions]}')
        if positions:
            x_to_ys[corner] = positions

    if len(x_to_ys) < 2:
        print('\n  Not enough corners with any crash data to fit a regression '
              '(need at least 2 distinct first_corner_at values with >=1 crash).')
        return

    slope, lo, hi = stratified_bootstrap_slope(x_to_ys, rng=rng)
    print(f'\n  Regression: mean_crash_position ~ first_corner_at, slope = {slope:.3f} '
          f'[{lo:.3f}, {hi:.3f}]  (predicted ~= 1)')
    if lo <= 1.0 <= hi:
        print('    -> MATCHES prediction: slope\'s CI is consistent with 1 (crash position tracks the corner).')
    elif slope > 0 and hi < 1.0:
        print('    -> PARTIAL: crash position moves with the corner (slope > 0) but the CI excludes 1 -- '
              'sub-unit tracking. Report plainly.')
    elif lo > 1.0:
        print('    -> PARTIAL: slope exceeds 1 with the CI excluding it -- crash position over-tracks the '
              'corner. Report plainly.')
    else:
        print('    -> CONTRADICTS prediction: slope\'s CI does not include 1 and is <= 0 or otherwise '
              'inconsistent with tracking. Report plainly -- check whether this is a crash-rate/sample-size '
              'problem (see the missing-crash counts above) before treating it as a clean refutation.')


# --------------------------------------------------------------------------
# T5
# --------------------------------------------------------------------------

def report_t5(rng: np.random.Generator) -> None:
    print('\n' + '=' * 78)
    print('T5 -- inertia in {0, 0.75, 0.96} x k in {1,4} (margin dose-response)')
    print('Pre-declared prediction: the observability effect (k4 - k1) must be absent')
    print('at inertia 0 and 0.75, present only at 0.96.')
    print('=' * 78)
    by_cell = load_experiment('T5')
    inertias = (0.0, 0.75, 0.96)
    expected = {f'inertia{i}_k{k}' for i in inertias for k in (1, 4)}
    if set(by_cell) != expected:
        print(f'  INCOMPLETE: found cells {sorted(by_cell)}, expected {sorted(expected)}')
        return

    print()
    verdicts = {}
    for inertia in inertias:
        k1_id, k4_id = f'inertia{inertia}_k1', f'inertia{inertia}_k4'
        print_cell_summary(k1_id, by_cell[k1_id])
        print_cell_summary(k4_id, by_cell[k4_id])
        k1, k4 = finish_rates(by_cell[k1_id]), finish_rates(by_cell[k4_id])
        diff = iqm_diff_ci(k4, k1, rng=rng)
        present = diff[1] > 0   # CI excludes 0 and is positive
        verdicts[inertia] = present
        print(f'      observability effect (k4-k1) at inertia={inertia}: {fmt_ci(*diff)} '
              f'-> {"PRESENT" if present else "absent"}\n')

    print('  VERDICT:')
    absent_at_low = not verdicts[0.0] and not verdicts[0.75]
    present_at_high = verdicts[0.96]
    if absent_at_low and present_at_high:
        print('    -> MATCHES prediction: absent at inertia 0 and 0.75, present at 0.96.')
    elif verdicts[0.0] or verdicts[0.75]:
        print('    -> CONTRADICTS the falsification condition: an effect appeared at inertia 0 and/or '
              '0.75, where the theory demands it be absent. Report this plainly -- per the spec, this '
              'means "the environment is rigged or the effect is an artifact."')
    elif not present_at_high:
        print('    -> No effect anywhere, including inertia 0.96 -- H_obs is not supported by this arm.')
    else:
        print('    -> Mixed pattern; see the per-inertia effects above.')


# --------------------------------------------------------------------------

# spec §0 Revision 7 retracts Revision 6's crash-rate gate: a blind policy
# that avoids crashing by driving slowly is exhibiting the pathology under
# study (it cannot go fast safely without observing its own speed), not
# escaping it -- computed returns at this config make dawdling (89.0) the
# *correct* play against crashing (11.3), so requiring a materially
# non-zero blind crash rate demanded a competent agent behave incompetently.
# The corrected precondition instead checks that the CONTROL CONTRAST itself
# discriminates: a blind policy must fail to finish (this is where the
# pathology actually shows up -- as a failure to finish, not a crash) and a
# sighted policy, otherwise identical, must succeed. These are the same
# thresholds testbed/validity_gate_trained.py's standalone gate uses and for
# the same reason (see that module's docstring for the full retraction).
BLIND_FINISH_THRESHOLD = 0.15    # blind arms' mean finish rate must be <= this
SIGHTED_FINISH_THRESHOLD = 0.70  # sighted arms' mean finish rate must be >= this


def _cells_matching(loaded: dict[str, dict[str, list[dict]]], **cfg_filter) -> list[dict]:
    """All per-seed records across every loaded experiment whose config matches
    every key/value in cfg_filter (num_frames=1, policy='mlp' unless overridden)."""
    filt = {'num_frames': 1, 'policy': 'mlp', **cfg_filter}
    out = []
    for by_cell in loaded.values():
        for records in by_cell.values():
            for r in records:
                cfg = r.get('config', {})
                if all(cfg.get(k) == v for k, v in filt.items()):
                    out.append(r)
    return out


def check_control_contrast_precondition(loaded: dict[str, dict[str, list[dict]]]) -> bool:
    """
    Spec §0 Revision 7's corrected instrument-validity precondition: instead
    of gating on crash rate (retracted -- see the module-level comment
    above), checks that the grid's own blind vs. sighted cells reproduce the
    control contrast the whole instrument depends on -- blind fails to
    finish (mean finish rate <= BLIND_FINISH_THRESHOLD), sighted succeeds
    (mean finish rate >= SIGHTED_FINISH_THRESHOLD). Prints a prominent
    banner either way. Returns True iff both hold; callers still print every
    arm verdict regardless (they are genuine descriptions of what
    happened), but a False return means those verdicts must not be read as
    evidence about H_obs -- the banner says so explicitly.
    """
    blind = _cells_matching(loaded, include_velocity=False)
    sighted = _cells_matching(loaded, include_velocity=True)

    print('\n' + '#' * 78)
    print('# INSTRUMENT-VALIDITY PRECONDITION (spec §0 Revision 7: control contrast)')
    print('#' * 78)
    if not blind or not sighted:
        print(f'  blind (include_velocity=False, k=1, mlp) cells found: {len(blind)} runs.')
        print(f'  sighted (include_velocity=True, k=1, mlp) cells found: {len(sighted)} runs.')
        print('  Cannot check the precondition without both conditions present.')
        print('#' * 78)
        return False

    blind_mean = float(np.mean([r['finish_rate'] for r in blind]))
    sighted_mean = float(np.mean([r['finish_rate'] for r in sighted]))
    blind_pass = blind_mean <= BLIND_FINISH_THRESHOLD
    sighted_pass = sighted_mean >= SIGHTED_FINISH_THRESHOLD

    print(f'  blind:   {len(blind)} runs, mean finish_rate = {blind_mean:.4f} '
          f'(must be <= {BLIND_FINISH_THRESHOLD}) -> {"PASS" if blind_pass else "FAIL"}')
    print(f'  sighted: {len(sighted)} runs, mean finish_rate = {sighted_mean:.4f} '
          f'(must be >= {SIGHTED_FINISH_THRESHOLD}) -> {"PASS" if sighted_pass else "FAIL"}')

    if blind_pass and sighted_pass:
        print('  PASSES: the control contrast discriminates. Arm verdicts below may be')
        print('  read as evidence about H_obs.')
        print('#' * 78)
        return True

    print()
    print('  >>> NONE OF THE ARM VERDICTS BELOW MAY BE READ AS EVIDENCE ABOUT H_obs. <<<')
    print('  The control contrast this instrument depends on did not discriminate at')
    print('  production scale. See docs/specs/2026-09-08-observability-plateau-study-')
    print('  design.md §0 Revision 7 before citing any arm verdict below.')
    print('#' * 78)
    return False


def main() -> None:
    print(__doc__)
    all_loaded = {
        sweep_dir: load_experiment(sweep_dir)
        for sweep_dir in ('T1', 'T1_budget500k', 'T2', 'T3', 'T4', 'T5')
    }
    check_control_contrast_precondition(all_loaded)

    t1_by_cell = all_loaded['T1']
    report_t1_budget_robustness(np.random.default_rng(RNG_SEED), np.random.default_rng(RNG_SEED))
    report_t2(np.random.default_rng(RNG_SEED))
    report_t3(np.random.default_rng(RNG_SEED), t1_by_cell if t1_by_cell else None)
    report_t4(np.random.default_rng(RNG_SEED))
    report_t5(np.random.default_rng(RNG_SEED))
    print('\n' + '=' * 78)
    print('End of verdict. Every aggregate above is printed with its per-seed values; ')
    print('raw records are under deepracer/sweeps/<experiment>/*.json.')
    print('=' * 78)


if __name__ == '__main__':
    main()
