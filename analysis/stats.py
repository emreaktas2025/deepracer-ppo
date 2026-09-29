"""
Shared statistics module: the estimators (moved verbatim from
`analysis/phase2_testbed_results.py`, where they were first written for the
Phase 2 testbed verdicts -- see that module's docstring for why they are
implemented directly rather than via `rliable`/`scipy`) plus the decision
rules (`superior`, `equivalent`, `between`, `bootstrap_pvalue_greater`,
`holm`) used to turn a confidence interval or p-value into a holds/doesn't
verdict.

Every CI here is 95% and percentile-based, with RNG seed 0 by default.
"""
from __future__ import annotations

import numpy as np

RNG_SEED = 0            # fixed so the bootstrap/permutation CIs and p-values are reproducible
N_BOOT = 10_000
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


# --------------------------------------------------------------------------
# Decision rules
# --------------------------------------------------------------------------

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
