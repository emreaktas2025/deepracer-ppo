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
