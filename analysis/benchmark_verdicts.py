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
