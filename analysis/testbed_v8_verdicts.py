"""
Revision 8 testbed verdicts (spec §4.4, §6, §0.6). Endpoint: normalized
distance. Equivalence margin 0.05.

Every verdict emits its clauses, each with a three-way label
(analysis.stats), and the prediction label is their conjunction
(stats.combine). The only multiplicity family is T3's
{ordered_k4, sighted_k1, gru_k1} vs k=1 (Holm, one-sided alpha 0.025, the
registered 95% convention and the power calculation's): the Holm step-down is
the decision and each member reports its step-matched one-sided bounds. Every
other clause is a single comparison with the registered 95% two-sided CI.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis import stats

MARGIN = 0.05
T3_FAMILY = ('ordered_k4', 'sighted_k1', 'gru_k1')     # each vs k=1, Holm-corrected
T3_FAMILY_ALPHA = 0.025                                # one-sided family alpha
T3_BASELINE = 'T2v8/k1'                                # T3's blind k=1 baseline cell
T4_SLOPE_BAND = (0.8, 1.2)        # t4: prediction holds iff the crash-position slope falls in this band
T4_MIN_CRASH_RATE = 0.05          # t4: not testable if any arm's blind crash rate falls below this
T4_N_BOOT = 2000                  # t4: descriptive bootstrap of the slope (records -> resampled pairs)
T4_CI_QUANTILES = (0.025, 0.975)  # t4: the slope's reported percentile interval
REPO = Path(__file__).resolve().parents[1]


def _nd(records, cell):
    return [r['normalized_distance'] for r in records[cell]]


def _verdict(clauses: dict, **extra) -> dict:
    label = stats.combine(c['label'] for c in clauses.values())
    return dict(extra, clauses=clauses, label=label, prediction_holds=label == stats.CONFIRMED)


def t2(records, rng) -> dict:
    return _verdict({
        'k2 > k1': stats.superior(_nd(records, 'k2'), _nd(records, 'k1'), rng),
        'k3 equivalent to k2': stats.equivalent(_nd(records, 'k3'), _nd(records, 'k2'), MARGIN, rng),
        'k4 equivalent to k2': stats.equivalent(_nd(records, 'k4'), _nd(records, 'k2'), MARGIN, rng),
    })


def t3(records, rng, k1_records=None) -> dict:
    if 'k1' in records:
        k1 = _nd(records, 'k1')
    elif k1_records is not None:
        k1 = [r['normalized_distance'] for r in k1_records]
    else:
        raise ValueError("T3 needs the blind k=1 baseline (T2v8's k1 cell)")
    clauses = {'repeated equivalent to k1': stats.equivalent(_nd(records, 'repeated_k4'), k1, MARGIN, rng)}
    fam = stats.holm_family({c: (_nd(records, c), k1) for c in T3_FAMILY}, T3_FAMILY_ALPHA, rng)
    clauses.update({f'{c} > k1': fam[c] for c in T3_FAMILY})
    clauses['shuffled between k1 and ordered k4'] = stats.between(
        k1, _nd(records, 'shuffled_k4'), _nd(records, 'ordered_k4'), rng)
    return _verdict(clauses)


def t4(records, rng) -> dict:
    arm_means = {cell: float(np.mean([r['crash_rate_final_window'] for r in recs]))
                 for cell, recs in records.items()}
    if min(arm_means.values()) < T4_MIN_CRASH_RATE:
        return dict(status='not testable', label=stats.NOT_TESTABLE, prediction_holds=False, clauses={},
                    min_arm_crash_rate=min(arm_means.values()))
    xs, ys = [], []
    for cell, recs in records.items():
        c = float(cell.replace('severe', ''))
        for r in recs:
            if r['mean_crash_position_final_window'] is not None:
                xs.append(c); ys.append(r['mean_crash_position_final_window'])
    xs, ys = np.asarray(xs), np.asarray(ys)
    slope = float(np.polyfit(xs, ys, 1)[0])
    boots = []
    for _ in range(T4_N_BOOT):
        i = rng.integers(0, xs.size, xs.size)
        if np.unique(xs[i]).size > 1:
            boots.append(np.polyfit(xs[i], ys[i], 1)[0])
    lo, hi = np.quantile(boots, list(T4_CI_QUANTILES))
    # The registered clause is on the point estimate; the interval is reported.
    inside = bool(T4_SLOPE_BAND[0] <= slope <= T4_SLOPE_BAND[1])
    clause = dict(test='rule', slope=slope, lo=float(lo), hi=float(hi),
                  label=stats.CONFIRMED if inside else stats.REFUTED, holds=inside)
    return _verdict({f'slope in [{T4_SLOPE_BAND[0]}, {T4_SLOPE_BAND[1]}]': clause},
                    status='tested', slope=slope, lo=float(lo), hi=float(hi))


def t5(records, t5_predictions: dict, rng) -> dict:
    clauses = {}
    for inertia, pred in t5_predictions.items():
        k1 = _nd(records, f'inertia{float(inertia)}_k1'); k4 = _nd(records, f'inertia{float(inertia)}_k4')
        if pred == 'present':
            clauses[f'inertia {inertia}: k4 > k1'] = stats.superior(k4, k1, rng)
        elif pred == 'absent':
            clauses[f'inertia {inertia}: k4 equivalent to k1'] = stats.equivalent(k4, k1, MARGIN, rng)
        else:
            clauses[f'inertia {inertia}: descriptive'] = dict(stats.superior(k4, k1, rng),
                                                              label=stats.DESCRIPTIVE, holds=False)
    if all(c['label'] == stats.DESCRIPTIVE for c in clauses.values()):
        # No inertia has a present/absent prediction: nothing is tested (ruling I6).
        return dict(status='not testable', label=stats.NOT_TESTABLE, prediction_holds=False, clauses=clauses)
    return _verdict(clauses, status='tested')


def load_experiment(sweep_dir) -> dict:
    out: dict = {}
    for p in sorted(Path(sweep_dir).glob('*__seed*.json')):
        rec = json.loads(p.read_text())
        out.setdefault(rec['cell_id'], []).append(rec)
    return out
