"""
DeepRacer confirmation verdicts (Revision 8 spec §6, carried-forward criteria).

Per seed, over 30K-step bins of episode length (episodes binned by the global
step at which they ENDED; only complete bins count):
  plateau           every bin mean in [28, 42] and last - first < 5
  escape_primary    two consecutive bins with mean > 50
  escape_secondary  last - first > 15
Cell: escapes if >= 3/5 seeds escape; C reproduces if >= 4/5 seeds plateau.
If C does not reproduce or P does not escape, every other cell is descriptive only.

Decisions (final-review rulings I1, I2, I4):
  - {A,D,E,B,F} vs C is the one Holm family (one-sided alpha FAMILY_ALPHA):
    the step-down is the decision, each member reports its step-matched
    one-sided bounds (stats.holm_family).
  - D-A equivalence and A > D (the upper side of "D between C and A") are
    single comparisons with the registered 95% two-sided CI; the lower side
    of "between" is D's family result, consumed rather than recomputed.
  - Every hypothesis is the conjunction of its clauses (stats.combine), each
    clause labelled confirmed / refuted / inconclusive / not testable.
  - A cell with a run recorded as failed in protocol/deviations.yaml is
    analysed on its remaining seeds as descriptive only, and every clause
    that depends on it is "not testable".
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
FAMILY_ALPHA = 0.05                    # one-sided family alpha (spec §0.6, ruling 24)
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


def _check_runs_complete(runs: dict, failed: dict) -> None:
    """
    Spec §6: no early stopping. A run that stopped short, or a cell missing a
    seed, is refused -- unless protocol/deviations.yaml records that run as
    failed (`failed`: {cell: [seed, ...]}, the failed runs already removed
    from `runs`), in which case the cell must hold exactly the remaining seeds.
    """
    bad_runs, bad_cells = [], []
    for cell, seeds in runs.items():
        required = REQUIRED_SEEDS - len(failed.get(cell, ()))
        if len(seeds) != required:
            bad_cells.append(f'{cell} (n={len(seeds)}, expected {required})')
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
            parts.append('cells without %d seeds less their recorded run failures: %s'
                         % (REQUIRED_SEEDS, ', '.join(bad_cells)))
        raise ValueError('; '.join(parts))


def cell_verdicts(runs: dict, failed: dict | None = None) -> dict:
    failed = {c: sorted(s) for c, s in (failed or {}).items() if s}
    _check_runs_complete(runs, failed)
    out = {}
    for cell, seeds in runs.items():
        crit = [seed_criteria(r['end_steps'], r['lengths']) for r in seeds]
        n_esc, n_plat = sum(c['escaped'] for c in crit), sum(c['plateau'] for c in crit)
        out[cell] = dict(n=len(seeds), n_escaped=n_esc, n_plateau=n_plat,
                         escapes=n_esc >= CELL_ESCAPE_MIN, reproduces=n_plat >= C_REPRODUCE_MIN,
                         endpoints=[endpoint(r['end_steps'], r['lengths']) for r in seeds])
        if cell in failed:
            # The escape/reproduce rules are registered for 5 seeds: descriptive only.
            out[cell].update(descriptive=True, failed_seeds=failed[cell], escapes=None, reproduces=None)
    out['gates_pass'] = bool(out.get('C', {}).get('reproduces') and out.get('P', {}).get('escapes'))
    return out


def comparisons(runs: dict, rng, descriptive=()) -> dict:
    missing = [c for c in FAMILY + ('C',) if c not in runs]
    if missing:
        raise ValueError(f"comparisons: missing cell(s) required for the Holm family: {', '.join(missing)}")
    ep = {c: [endpoint(r['end_steps'], r['lengths']) for r in s] for c, s in runs.items()}
    untestable = [c for c in FAMILY if c in descriptive or 'C' in descriptive]
    fam = stats.holm_family({c: (ep[c], ep['C']) for c in FAMILY}, FAMILY_ALPHA, rng, untestable=untestable)
    for c in fam:
        fam[c]['holm_significant'] = fam[c]['holds']
    failed = lambda *cells: [c for c in cells if c in descriptive]  # noqa: E731
    if failed('D', 'A'):
        da = stats.not_testable(f"cell(s) {', '.join(failed('D', 'A'))} have a recorded run failure")
    else:
        da = stats.equivalent(ep['D'], ep['A'], EQ_MARGIN_STEPS, rng)
    # "D between C and A": D > C is D's family result (consumed, not recomputed);
    # A > D is a single comparison.
    if failed('C', 'D', 'A'):
        btw = stats.not_testable(f"cell(s) {', '.join(failed('C', 'D', 'A'))} have a recorded run failure")
    else:
        btw = stats.between(ep['C'], ep['D'], ep['A'], rng, lo_side=fam['D'])
    return dict(family=fam, d_equiv_a=da, d_between_c_a=btw)


def _escape_clause(v: dict, cell: str, escapes: bool) -> dict:
    c = v.get(cell)
    if c is None:
        return stats.not_testable(f'cell {cell} has not run')
    if c.get('descriptive'):
        return stats.not_testable(f'cell {cell} has a recorded run failure')
    ok = bool(c['escapes']) == escapes
    return dict(test='rule', n_escaped=c['n_escaped'], n=c['n'], holds=ok,
                label=stats.CONFIRMED if ok else stats.REFUTED)


HYPOTHESES = {
    'H_obs': 'C plateaus; A,D escape and are equivalent; E, F, B do not escape',
    'H_reward': 'B escapes; A does not',
    'H_capacity': 'E escapes with A; D between C and A',
    'H_dones': 'F escapes',
    'none': 'no cell other than P escapes',
}


def hypothesis_table(v: dict, comps: dict) -> dict:
    esc = lambda c: (f'{c} escapes', _escape_clause(v, c, True))              # noqa: E731
    stay = lambda c: (f'{c} does not escape', _escape_clause(v, c, False))    # noqa: E731
    clauses = {
        'H_obs': dict([esc('A'), esc('D'), ('D equivalent to A', comps['d_equiv_a']),
                       stay('E'), stay('B'), stay('F')]),
        'H_reward': dict([esc('B'), stay('A')]),
        # H_capacity's "D between C and A" = D's endpoint IQM strictly between C's and A's.
        'H_capacity': dict([esc('E'), esc('A'), ('D between C and A', comps['d_between_c_a'])]),
        'H_dones': dict([esc('F')]),
        'none': dict(stay(c) for c in 'ADEBF'),
    }
    out = {}
    for h, cl in clauses.items():
        # Spec §6: C must reproduce and P escape, or every other cell is descriptive only --
        # each clause keeps its estimate but its label becomes "descriptive", not the
        # confirmed/refuted/inconclusive it would carry as a live decision.
        if not v['gates_pass']:
            cl = {name: dict(c, label=stats.DESCRIPTIVE) for name, c in cl.items()}
        label = stats.combine(c['label'] for c in cl.values()) if v['gates_pass'] else stats.NOT_TESTABLE
        out[h] = dict(clauses=cl, label=label, consistent=label == stats.CONFIRMED, predicted=HYPOTHESES[h])
    return out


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
