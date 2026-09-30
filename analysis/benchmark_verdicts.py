"""
Revision 8 benchmark verdicts (spec §5, §0.6): returns normalized by the
magnitude of the full arm's IQM, margin 0.05.

Normalisation divides by |IQM(full)| (final-review ruling C1): Acrobot's
returns are negative, and dividing by a negative IQM would flip every
direction (k=1 would sit "above" full). It refuses when |IQM(full)| is below
MIN_SCALE, where the normalised values would be meaningless.

Every clause is a single comparison (95% two-sided CI, three-way label); the
prediction is their intersection-union conjunction (stats.combine).
"""
from __future__ import annotations

import json
from pathlib import Path

from analysis import stats

MARGIN = 0.05
MIN_SCALE = 1e-9            # refuse to normalise by an |IQM(full)| below this


def env_verdict(records: dict, rng) -> dict:
    iqm_full = stats.iqm(records['full'])
    scale = abs(iqm_full)
    if not scale >= MIN_SCALE:
        raise ValueError(f'|IQM(full)| = {scale!r} is below {MIN_SCALE}; the returns cannot be normalised')
    n = {a: [x / scale for x in v] for a, v in records.items()}
    clauses = {
        'k1 < full': stats.superior(n['full'], n['masked_k1'], rng),
        'k2 equivalent to full': stats.equivalent(n['masked_k2'], n['full'], MARGIN, rng),
        'k4 equivalent to full': stats.equivalent(n['masked_k4'], n['full'], MARGIN, rng),
        'repeated equivalent to k1': stats.equivalent(n['masked_k4_repeated'], n['masked_k1'], MARGIN, rng),
        'shuffled between k1 and ordered k4': stats.between(n['masked_k1'], n['masked_k4_shuffled'],
                                                            n['masked_k4'], rng),
    }
    label = stats.combine(c['label'] for c in clauses.values())
    return dict(iqm_full=iqm_full, scale=scale, normalized={a: stats.iqm(v) for a, v in n.items()},
                clauses=clauses, label=label, prediction_holds=label == stats.CONFIRMED)


def load(raw_dir) -> dict:
    out: dict = {}
    for p in sorted(Path(raw_dir).glob('*__*__seed*.json')):
        rec = json.loads(p.read_text())
        prov = rec['provenance']
        out.setdefault(prov['env'], {}).setdefault(prov['arm'], []).append(rec['final_window_return'])
    return out
