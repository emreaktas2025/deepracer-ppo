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
MIN_FINAL_STEP = 690_000               # spec §6: no early stopping
REQUIRED_SEEDS = 5
PLATEAU_BAND = (28, 42)                # seed_criteria: every bin mean must fall in this band
PLATEAU_MAX_RISE = 5                   # seed_criteria: plateau also needs last - first < this
ESCAPE_PRIMARY_MEAN = 50               # seed_criteria: two consecutive bins with mean > this
ESCAPE_SECONDARY_RISE = 15             # seed_criteria: last - first > this
CELL_ESCAPE_MIN = 3                    # cell_verdicts: a cell escapes if >= this many of 5 seeds escape
C_REPRODUCE_MIN = 4                    # cell_verdicts: C reproduces if >= this many of 5 seeds plateau
ENDPOINT_FRACTION = 0.1                # endpoint: mean over the final this-fraction of steps


def bin_means(end_steps, lengths, budget: int = BUDGET) -> list[float]:
    end_steps, lengths = np.asarray(end_steps), np.asarray(lengths, float)
    out = []
    for lo in range(0, budget - BIN + 1, BIN):
        m = (end_steps > lo) & (end_steps <= lo + BIN)
        out.append(float(lengths[m].mean()) if m.any() else float('nan'))
    return out


def seed_criteria(end_steps, lengths, budget: int = BUDGET) -> dict:
    # Keep NaN (empty) bins in place rather than dropping them: every comparison
    # below is False against NaN, so an empty bin correctly fails plateau/secondary
    # and -- crucially -- cannot bridge two otherwise-nonadjacent bins into a false
    # "two consecutive bins" escape_primary reading.
    b = bin_means(end_steps, lengths, budget)
    plateau = (bool(b) and all(PLATEAU_BAND[0] <= x <= PLATEAU_BAND[1] for x in b)
               and (b[-1] - b[0] < PLATEAU_MAX_RISE))
    primary = any(b[i] > ESCAPE_PRIMARY_MEAN and b[i + 1] > ESCAPE_PRIMARY_MEAN for i in range(len(b) - 1))
    secondary = bool(b) and (b[-1] - b[0] > ESCAPE_SECONDARY_RISE)
    return dict(plateau=plateau, escape_primary=primary, escape_secondary=secondary,
                escaped=primary or secondary)


def endpoint(end_steps, lengths, budget: int = BUDGET, fraction: float = ENDPOINT_FRACTION) -> float:
    end_steps, lengths = np.asarray(end_steps), np.asarray(lengths, float)
    m = end_steps >= (1 - fraction) * budget
    return float(lengths[m].mean()) if m.any() else float(lengths[-1])


def _check_runs_complete(runs: dict) -> None:
    """
    Spec §6: no early stopping. A run that stopped short, or a cell missing a
    seed, is a protocol deviation (recorded in `protocol/deviations.yaml`), not
    a silently-analysed data point -- refuse instead of computing a verdict on it.
    """
    bad_runs, bad_cells = [], []
    for cell, seeds in runs.items():
        if len(seeds) != REQUIRED_SEEDS:
            bad_cells.append(f'{cell} (n={len(seeds)})')
        for i, r in enumerate(seeds):
            end_steps = np.asarray(r['end_steps'])
            last = int(end_steps[-1]) if end_steps.size else 0
            if last < MIN_FINAL_STEP:
                bad_runs.append(f'{cell}_seed{i} (last global_step={last})')
    if bad_runs or bad_cells:
        parts = []
        if bad_runs:
            parts.append('incomplete runs (last global_step < %d): %s' % (MIN_FINAL_STEP, ', '.join(bad_runs)))
        if bad_cells:
            parts.append('cells without %d seeds: %s' % (REQUIRED_SEEDS, ', '.join(bad_cells)))
        raise ValueError('; '.join(parts))


def cell_verdicts(runs: dict) -> dict:
    _check_runs_complete(runs)
    out = {}
    for cell, seeds in runs.items():
        crit = [seed_criteria(r['end_steps'], r['lengths']) for r in seeds]
        out[cell] = dict(n=len(seeds), n_escaped=sum(c['escaped'] for c in crit),
                         n_plateau=sum(c['plateau'] for c in crit),
                         escapes=sum(c['escaped'] for c in crit) >= CELL_ESCAPE_MIN,
                         reproduces=sum(c['plateau'] for c in crit) >= C_REPRODUCE_MIN,
                         endpoints=[endpoint(r['end_steps'], r['lengths']) for r in seeds])
    out['gates_pass'] = bool(out.get('C', {}).get('reproduces') and out.get('P', {}).get('escapes'))
    return out


def comparisons(runs: dict, rng) -> dict:
    missing = [c for c in FAMILY + ('C',) if c not in runs]
    if missing:
        raise ValueError(f"comparisons: missing cell(s) required for the Holm family: {', '.join(missing)}")
    ep = {c: [endpoint(r['end_steps'], r['lengths']) for r in s] for c, s in runs.items()}
    fam = {c: stats.superior(ep[c], ep['C'], rng) for c in FAMILY}
    pvals = {c: stats.bootstrap_pvalue_greater(ep[c], ep['C'], rng=rng) for c in fam}
    holm = stats.holm(pvals) if pvals else {}
    for c in fam:
        fam[c].update(p=pvals[c], holm_significant=holm[c])
    da = stats.equivalent(ep['D'], ep['A'], EQ_MARGIN_STEPS, rng)
    return dict(family=fam, d_equiv_a=da)


def hypothesis_table(v: dict, comps: dict, rng) -> dict:
    esc = lambda c: v.get(c, {}).get('escapes', False)
    d_eq_a = bool(comps['d_equiv_a'] and comps['d_equiv_a']['holds'])
    # H_capacity's "D between C and A" = D's endpoint IQM strictly between C's and
    # A's: superior(D, C) holds AND superior(A, D) holds (each its own bootstrap CI).
    d_between = bool('C' in v and 'D' in v and 'A' in v and
                      stats.between(v['C']['endpoints'], v['D']['endpoints'], v['A']['endpoints'], rng)['holds'])
    return {
        'H_obs': dict(consistent=v['gates_pass'] and esc('A') and esc('D') and d_eq_a
                      and not esc('E') and not esc('F') and not esc('B'),
                      predicted='C plateaus; A,D escape and are equivalent; E, F, B do not escape'),
        'H_reward': dict(consistent=v['gates_pass'] and esc('B') and not esc('A'),
                         predicted='B escapes; A does not'),
        'H_capacity': dict(consistent=v['gates_pass'] and esc('E') and esc('A') and d_between,
                           predicted='E escapes with A; D between C and A'),
        'H_dones': dict(consistent=v['gates_pass'] and esc('F'), predicted='F escapes'),
        'none': dict(consistent=v['gates_pass'] and not any(esc(c) for c in 'ADEBF'),
                     predicted='no cell other than P escapes'),
    }


def load_runs(root) -> dict:
    runs: dict = {}
    for d in sorted(Path(root).glob('*_seed*')):
        if not d.is_dir():             # e.g. an archive named like a run
            continue
        cell = d.name.split('_seed')[0]
        with open(d / 'episodes.csv', newline='') as f:
            rows = list(csv.DictReader(f))
        runs.setdefault(cell, []).append(dict(
            end_steps=np.array([int(r['global_step']) for r in rows]),
            lengths=np.array([int(r['length']) for r in rows]),
            manifest=json.loads((d / 'manifest.json').read_text())))
    return runs
