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
T4_SLOPE_BAND = (0.8, 1.2)        # t4: prediction holds iff the crash-position slope falls in this band
T4_MIN_CRASH_RATE = 0.05          # t4: not testable if any arm's blind crash rate falls below this
REPO = Path(__file__).resolve().parents[1]


def _nd(records, cell):
    return [r['normalized_distance'] for r in records[cell]]


def t2(records, rng) -> dict:
    sup = stats.superior(_nd(records, 'k2'), _nd(records, 'k1'), rng)
    eq3 = stats.equivalent(_nd(records, 'k3'), _nd(records, 'k2'), MARGIN, rng)
    eq4 = stats.equivalent(_nd(records, 'k4'), _nd(records, 'k2'), MARGIN, rng)
    return dict(k2_vs_k1=sup, k3_vs_k2=eq3, k4_vs_k2=eq4,
                prediction_holds=sup['holds'] and eq3['holds'] and eq4['holds'])


def t3(records, rng, k1_records=None) -> dict:
    if 'k1' in records:
        k1 = _nd(records, 'k1')
    elif k1_records is not None:
        k1 = [r['normalized_distance'] for r in k1_records]
    else:
        raise ValueError("T3 needs the blind k=1 baseline (T2v8's k1 cell)")
    rep = stats.equivalent(_nd(records, 'repeated_k4'), k1, MARGIN, rng)
    sups = {c: stats.superior(_nd(records, c), k1, rng) for c in ('ordered_k4', 'sighted_k1', 'gru_k1')}
    pv = {c: stats.bootstrap_pvalue_greater(_nd(records, c), k1, rng=rng) for c in sups}
    holm = stats.holm(pv)
    btw = stats.between(k1, _nd(records, 'shuffled_k4'), _nd(records, 'ordered_k4'), rng)
    return dict(repeated_equiv_k1=rep, superiority={c: dict(sups[c], p=pv[c], holm=holm[c]) for c in sups},
                shuffled_between=btw,
                prediction_holds=rep['holds'] and all(holm.values()) and btw['holds'])


def t4(records, rng) -> dict:
    arm_means = {cell: float(np.mean([r['crash_rate_final_window'] for r in recs]))
                 for cell, recs in records.items()}
    if min(arm_means.values()) < T4_MIN_CRASH_RATE:
        return dict(status='not testable', min_arm_crash_rate=min(arm_means.values()))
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
                prediction_holds=bool(T4_SLOPE_BAND[0] <= slope <= T4_SLOPE_BAND[1]))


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
