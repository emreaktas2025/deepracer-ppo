"""
Shared statistics module: the estimators (moved verbatim from
`analysis/phase2_testbed_results.py`, where they were first written for the
Phase 2 testbed verdicts -- see that module's docstring for why they are
implemented directly rather than via `rliable`/`scipy`) plus the decision
rules that turn a bootstrap interval into a clause label.

Labels are three-way (registered before the freeze, final-review ruling I1):

  superiority   confirmed if the lower bound > 0, refuted if the upper
                bound <= 0, otherwise inconclusive
  equivalence   confirmed if the CI lies inside (-m, m), refuted if it does
                not intersect [-m, m], otherwise inconclusive (an
                underpowered equivalence test is inconclusive, not refuted)
  prediction    refuted if any clause is refuted, confirmed if every clause
                is confirmed, not testable if no clause is testable,
                otherwise inconclusive (`combine`)

Intervals: a single comparison (`superior`, `equivalent`) uses the
registered 95% two-sided percentile CI. Within a declared Holm family
(`holm_family`, ruling I2) the Holm step-down on one-sided bootstrap p-values
IS the decision, and the reported bounds are the step-matched one-sided
bounds: the member at Holm step i of m reports the alpha/(m-i) and
1 - alpha/(m-i) quantiles of the same bootstrap draws its p-value came from.
`between` consumes a side that was already decided (e.g. by its family)
instead of recomputing it. Every bootstrap is percentile-based, stratified,
with RNG seed 0 by default.
"""
from __future__ import annotations

import numpy as np

RNG_SEED = 0            # fixed so the bootstrap/permutation CIs and p-values are reproducible
N_BOOT = 10_000
CI = 0.95

CONFIRMED, REFUTED, INCONCLUSIVE = 'confirmed', 'refuted', 'inconclusive'
NOT_TESTABLE, DESCRIPTIVE = 'not testable', 'descriptive'

# The labelling and multiplicity rules as registered text; protocol.yaml
# records these (imported, never retyped).
LABEL_RULES: dict = dict(
    superiority='confirmed if the lower bound > 0; refuted if the upper bound <= 0; else inconclusive',
    equivalence='confirmed if the CI lies inside (-m, m); refuted if the CI does not intersect [-m, m]; '
                'else inconclusive',
    prediction='refuted if any clause is refuted; confirmed if every clause is confirmed; not testable '
               'if no clause is testable; else inconclusive',
    single_comparison='95% two-sided stratified-bootstrap percentile CI',
    holm_family='Holm step-down over one-sided bootstrap p-values is the decision; the member at Holm '
                'step i of m reports the one-sided bounds at level 1 - alpha/(m - i)',
    other_predictions='intersection-union: every other prediction is the conjunction of individually '
                      'tested clauses, each at its own registered level, with no multiplicity adjustment',
)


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

def superiority_label(lo: float, hi: float) -> str:
    return CONFIRMED if lo > 0 else REFUTED if hi <= 0 else INCONCLUSIVE


def equivalence_label(lo: float, hi: float, margin: float) -> str:
    if -margin < lo and hi < margin:
        return CONFIRMED
    if hi < -margin or lo > margin:
        return REFUTED
    return INCONCLUSIVE


def combine(labels) -> str:
    """A prediction's label from its clauses' labels (descriptive clauses do not count)."""
    labels = [lab for lab in labels if lab != DESCRIPTIVE]
    if REFUTED in labels:
        return REFUTED
    if not any(lab != NOT_TESTABLE for lab in labels):
        return NOT_TESTABLE
    return CONFIRMED if all(lab == CONFIRMED for lab in labels) else INCONCLUSIVE


def not_testable(reason: str) -> dict:
    return dict(label=NOT_TESTABLE, holds=False, reason=reason)


def superior(x, y, rng=None) -> dict:
    d, lo, hi = iqm_diff_ci(x, y, rng=rng)
    label = superiority_label(lo, hi)
    return dict(test='superiority', diff=d, lo=lo, hi=hi, ci=CI, label=label, holds=label == CONFIRMED)


def equivalent(x, y, margin: float, rng=None) -> dict:
    d, lo, hi = iqm_diff_ci(x, y, rng=rng)
    label = equivalence_label(lo, hi, margin)
    return dict(test='equivalence', diff=d, lo=lo, hi=hi, ci=CI, margin=margin, label=label,
                holds=label == CONFIRMED)


def between(low, mid, high, rng=None, lo_side: dict | None = None, hi_side: dict | None = None) -> dict:
    """mid > low and high > mid. A side already decided elsewhere (e.g. mid vs
    low as a Holm-family member) is passed in and used as is, not recomputed."""
    rng = rng if rng is not None else np.random.default_rng(RNG_SEED)
    a = lo_side if lo_side is not None else superior(mid, low, rng)
    b = hi_side if hi_side is not None else superior(high, mid, rng)
    label = combine([a['label'], b['label']])
    return dict(test='between', label=label, holds=label == CONFIRMED, lo_side=a, hi_side=b)


def _boot_diffs(x, y, n_boot: int, rng) -> np.ndarray:
    x, y = np.asarray(x, float), np.asarray(y, float)
    return np.array([iqm(rng.choice(x, x.size)) - iqm(rng.choice(y, y.size)) for _ in range(n_boot)])


def holm_family(pairs: dict, alpha: float, rng=None, n_boot: int = N_BOOT, untestable=()) -> dict:
    """
    Holm-corrected one-sided superiority, IQM(x) > IQM(y), for every member
    of a declared family: `pairs` maps member -> (x, y). One stratified
    bootstrap per member gives both its p-value (plus-one corrected share of
    draws <= 0) and its bounds. Members are ordered by p; the member at step
    i of m is tested at alpha/(m - i), and the step-down result IS `holds`.
    Its reported bounds are the alpha/(m - i) and 1 - alpha/(m - i) quantiles
    of its draws (`level` = 1 - alpha/(m - i)). Label: confirmed if Holm
    rejects, refuted if the step-matched upper bound <= 0, else inconclusive.
    `untestable` members (e.g. a cell with a recorded run failure) stay in
    the family size m with p = 1, so they never loosen the others' thresholds.
    """
    rng = rng if rng is not None else np.random.default_rng(RNG_SEED)
    m = len(pairs)
    boots, pvals, points = {}, {}, {}
    for k, (x, y) in pairs.items():
        if k in untestable:
            pvals[k] = 1.0
            continue
        boots[k] = _boot_diffs(x, y, n_boot, rng)
        points[k] = iqm(x) - iqm(y)
        pvals[k] = float((np.sum(boots[k] <= 0) + 1) / (n_boot + 1))
    order = sorted(pairs, key=lambda k: (k in untestable, pvals[k]))
    out, still = {}, True
    for i, k in enumerate(order):
        a_i = alpha / (m - i)
        still = still and k not in untestable and pvals[k] <= a_i
        if k in untestable:
            out[k] = dict(not_testable('a member cell has a recorded run failure'), test='superiority',
                          step=i, level=1 - a_i, p=None, holm=False)
            continue
        lo, hi = np.quantile(boots[k], [a_i, 1 - a_i])
        label = CONFIRMED if still else REFUTED if hi <= 0 else INCONCLUSIVE
        out[k] = dict(test='superiority', diff=float(points[k]), lo=float(lo), hi=float(hi), step=i,
                      level=1 - a_i, one_sided_alpha=alpha, p=pvals[k], holm=still, holds=still,
                      label=label)
    return {k: out[k] for k in pairs}


def equivalence_power(sd: float, n: int, margin: float, sims: int = 400, n_boot: int = 500,
                      ci: float = CI, rng=None) -> float:
    """P(declare equivalent | true difference 0): two n-seed normal samples
    with SD `sd`, the registered CI and margin, `sims` simulations."""
    rng = rng if rng is not None else np.random.default_rng(RNG_SEED)
    hits = 0
    for _ in range(sims):
        x, y = rng.normal(0.0, sd, n), rng.normal(0.0, sd, n)
        _, lo, hi = iqm_diff_ci(x, y, n_boot=n_boot, ci=ci, rng=rng)
        hits += equivalence_label(lo, hi, margin) == CONFIRMED
    return hits / sims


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
