"""
EXPLORATORY (post-hoc) follow-up: why fixing `dones` dominates.

The declared plan is docs/exploratory/2026-10-02-dones-mechanism.md,
committed before any of the runs here existed. Nothing in this module changes
or re-labels a confirmatory verdict, and it applies no significance or
confirmed/refuted labels. Every output file and figure says EXPLORATORY
(post-hoc).

    python -m analysis.exploratory_dones e1
    python -m analysis.exploratory_dones e2
    python -m analysis.exploratory_dones e3-run [--workers N]
    python -m analysis.exploratory_dones e3-analyse

E1  DeepRacer descriptives from deepracer/sweeps/rev8/deepracer/*/episodes.csv
    (no new compute). Per cell, seed and 30K-step bin (episodes binned by the
    step at which they ended, complete bins only, as in
    analysis.deepracer_verdicts): the fraction of episodes ending off-track,
    the fraction ending by lap completion (not off-track, progress >= 100) or
    truncation, the remainder, and mean lap progress. Time to escape: the
    first bin whose mean episode length exceeds 50.
E2  The mechanism, computed through src.ppo_core.compute_gae (float64): the
    terminal advantage with and without the bug as a function of
    V(s_0') - V(s_T) and r_T, the crash-versus-continue preference, the I3
    fixture, and the derived condition.
E3  The testbed replication: {k=1 blind, k=4 ordered} x {archived dones bug,
    fixed} x seeds 0-9 = 40 runs at the adopted Revision 8 configuration and
    the registered 1M-step budget, into deepracer/sweeps/exploratory/dones/
    in the testbed sweep's record schema plus `archived_dones_bug`. The fixed
    arms are the confirmatory T2v8 k1/k4 configurations, re-run here. These
    runs are exploratory: they do not use the pre-registration guard. The
    analysis reports IQM per arm and the declared differences with 95%
    stratified-bootstrap percentile CIs (analysis.stats, a fresh generator at
    seed 0 for every interval), and nothing else.

Outputs go to results/exploratory/dones/ (CSV, TeX, PDF + PNG). Tables are
byte-identical across re-runs, as are the PDFs (CreationDate suppressed).
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / 'deepracer'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

from analysis import deepracer_verdicts as dv  # noqa: E402
from analysis import stats  # noqa: E402

LABEL = 'EXPLORATORY (post-hoc)'
PLAN = 'docs/exploratory/2026-10-02-dones-mechanism.md'
EXPERIMENT = 'exploratory_dones'
OUT_DIR = REPO / 'results' / 'exploratory' / 'dones'
DEEPRACER_ROOT = REPO / 'deepracer' / 'sweeps' / 'rev8' / 'deepracer'
E3_DIR = REPO / 'deepracer' / 'sweeps' / 'exploratory' / 'dones'

# E1
DR_CELLS = ('C', 'A', 'D', 'E', 'B', 'P', 'F')     # analysis.figures order
ESCAPE_LENGTH = dv.ESCAPE_PRIMARY_MEAN             # 50: "binned mean episode length exceeds 50"
LAP_PROGRESS = 100.0

# E2 (the study's PPO constants, as in testbed.train / src.run)
GAMMA, LAMBDA = 0.99, 0.95
I3_REWARDS = (1., 1., -1., 1., 1., 1.)            # tests/test_run_config.py, finding I3
I3_VALUES = (5., 5., 5., 5., 5., 5.)
I3_TERMINAL, I3_LAST_VALUE = 2, 5.0
E2_V_T = 5.0
E2_TERMINAL_R = (-1.0, 0.0, 1.0)
E2_TERMINAL_DV = (-4.0, -2.0, 0.0, 2.0, 4.0)
E2_R_CRASH, E2_R_CONTINUE = -1.0, 1.0
E2_V_NEXT = (1.0, 3.0, 5.0)
E2_V_0 = (1.0, 3.0, 5.0, 7.0)

# E3
E3_ARMS = (('k1_fixed', 1, False), ('k1_bug', 1, True), ('k4_fixed', 4, False), ('k4_bug', 4, True))
E3_SEEDS = tuple(range(10))
DEFAULT_WORKERS = 8
CONTRASTS = (
    # (name, declared expectation, expected direction, arms, statistic)
    ('bug - fixed, k=1', '(a)', '< 0', ('k1_bug', 'k1_fixed'),
     lambda b, f: stats.iqm(b) - stats.iqm(f)),
    ('bug - fixed, k=4', '(a)', '< 0', ('k4_bug', 'k4_fixed'),
     lambda b, f: stats.iqm(b) - stats.iqm(f)),
    ('observability gain (k=4 - k=1, fixed)', '(b) reference', '', ('k4_fixed', 'k1_fixed'),
     lambda f4, f1: stats.iqm(f4) - stats.iqm(f1)),
    ('bug cost at k=1 - observability gain', '(b)', '>= 0', ('k1_fixed', 'k1_bug', 'k4_fixed'),
     lambda f1, b1, f4: (stats.iqm(f1) - stats.iqm(b1)) - (stats.iqm(f4) - stats.iqm(f1))),
    ('bug cost at k=4 - observability gain', '(b)', '>= 0', ('k4_fixed', 'k4_bug', 'k1_fixed'),
     lambda f4, b4, f1: (stats.iqm(f4) - stats.iqm(b4)) - (stats.iqm(f4) - stats.iqm(f1))),
)
CONTRAST_NAMES = tuple(c[0] for c in CONTRASTS)


def _rng() -> np.random.Generator:
    return np.random.default_rng(stats.RNG_SEED)


# ================================================================== writers

def _fmt(x, sig: int = 10) -> str:
    from analysis.figures import _fmt as f
    if isinstance(x, float) and np.isnan(x):
        return ''
    return f(x, sig)


def _write_table(name: str, header: list, rows: list, tex_rows: list, caption: str, align: str,
                 out: Path) -> list[Path]:
    from analysis.figures import _tex
    out.mkdir(parents=True, exist_ok=True)
    csv_path, tex_path = out / f'{name}.csv', out / f'{name}.tex'
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        f.write(f'# {LABEL}: {caption}\n')
        w = csv.writer(f, lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)
    lines = [f'% {LABEL} -- generated by analysis/exploratory_dones.py ({PLAN}); do not edit by hand.',
             r'\begin{table}[t]', r'\centering', r'\small',
             rf'\caption{{{_tex(LABEL + ". " + caption)}}}', rf'\label{{tab:exploratory_{name}}}',
             rf'\begin{{tabular}}{{{align}}}', r'\toprule',
             ' & '.join(_tex(h) for h in header) + r' \\', r'\midrule']
    lines += [' & '.join(_tex(c) for c in r) + r' \\' for r in tex_rows]
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    tex_path.write_text('\n'.join(lines), encoding='utf-8')
    return [csv_path, tex_path]


def _figure_context():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from analysis import figures as F
    return plt, F


# ================================================================== E1

def load_deepracer(root: Path) -> dict:
    """{cell: [run, ...]} in seed order; each run holds per-episode arrays."""
    runs: dict = {}
    dirs = [d for d in Path(root).glob('*_seed*') if d.is_dir()]
    for d in sorted(dirs, key=lambda d: (d.name.split('_seed')[0], int(d.name.split('_seed')[1]))):
        cell, seed = d.name.split('_seed')[0], int(d.name.split('_seed')[1])
        with open(d / 'episodes.csv', newline='') as f:
            rows = list(csv.DictReader(f))
        manifest = json.loads((d / 'manifest.json').read_text())
        truthy = lambda s: s.strip().lower() == 'true'   # noqa: E731
        runs.setdefault(cell, []).append(dict(
            seed=seed, fix_dones=bool(manifest['config']['fix_dones']),
            end_steps=np.array([int(r['global_step']) for r in rows]),
            lengths=np.array([int(r['length']) for r in rows], dtype=float),
            progress=np.array([float(r['progress']) for r in rows]),
            offtrack=np.array([truthy(r['is_offtrack']) for r in rows]),
            truncated=np.array([truthy(r['truncated']) for r in rows])))
    return runs


def _episode_classes(run: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    off = run['offtrack']
    lap_or_trunc = ~off & ((run['progress'] >= LAP_PROGRESS) | run['truncated'])
    return off, lap_or_trunc, ~off & ~lap_or_trunc


def _fractions(run: dict, mask: np.ndarray) -> dict:
    off, lt, other = _episode_classes(run)
    n = int(mask.sum())
    if n == 0:
        return dict(n=0, offtrack=np.nan, lap_or_trunc=np.nan, other=np.nan, progress=np.nan, length=np.nan)
    return dict(n=n, offtrack=float(off[mask].mean()), lap_or_trunc=float(lt[mask].mean()),
                other=float(other[mask].mean()), progress=float(run['progress'][mask].mean()),
                length=float(run['lengths'][mask].mean()))


def e1_compute(root: Path = DEEPRACER_ROOT, budget: int = dv.BUDGET) -> dict:
    runs = load_deepracer(root)
    edges = [(lo, lo + dv.BIN) for lo in range(0, budget - dv.BIN + 1, dv.BIN)]
    cells = [c for c in DR_CELLS if c in runs] + sorted(c for c in runs if c not in DR_CELLS)
    out = {}
    for cell in cells:
        seeds = []
        for r in runs[cell]:
            bins = [_fractions(r, (r['end_steps'] > lo) & (r['end_steps'] <= hi)) for lo, hi in edges]
            means = dv.bin_means(r['end_steps'], r['lengths'], budget)
            assert np.allclose([b['length'] for b in bins], means, equal_nan=True)
            first = next((i for i, m in enumerate(means) if m > ESCAPE_LENGTH), None)
            seeds.append(dict(seed=r['seed'], fix_dones=r['fix_dones'], bins=bins,
                              whole=_fractions(r, np.ones_like(r['offtrack'])),
                              escape_bin=first, escape_step=None if first is None else edges[first][1]))
        fix = {s['fix_dones'] for s in seeds}
        assert len(fix) == 1, f'cell {cell} mixes fix_dones values'
        out[cell] = dict(seeds=seeds, fix_dones=fix.pop())
    return dict(cells=out, edges=edges, budget=budget)


def _mean(xs) -> float:
    xs = [x for x in xs if not np.isnan(x)]
    return float(np.mean(xs)) if xs else float('nan')


def _cell_summary(c: dict) -> dict:
    s = c['seeds']
    off = [x['whole']['offtrack'] for x in s]
    return dict(n=len(s), episodes=sum(x['whole']['n'] for x in s), offtrack=_mean(off),
                offtrack_min=float(np.min(off)), offtrack_max=float(np.max(off)),
                lap_or_trunc=_mean([x['whole']['lap_or_trunc'] for x in s]),
                other=_mean([x['whole']['other'] for x in s]),
                progress=_mean([x['whole']['progress'] for x in s]),
                offtrack_first=_mean([x['bins'][0]['offtrack'] for x in s]),
                offtrack_last=_mean([x['bins'][-1]['offtrack'] for x in s]),
                n_escaped=sum(x['escape_step'] is not None for x in s),
                escape_steps=[x['escape_step'] for x in s])


def _dones_text(fix: bool) -> str:
    return 'fixed' if fix else 'archived (bug)'


def _k(step) -> str:
    return 'never' if step is None else f'{step // 1000}k'


def e1(root: Path = DEEPRACER_ROOT, out: Path = OUT_DIR, budget: int = dv.BUDGET,
       figures: bool = True) -> list[Path]:
    res = e1_compute(root, budget)
    out = Path(out)
    written: list[Path] = []

    header = ['cell', 'seed', 'dones', 'bin_start', 'bin_end', 'n_episodes', 'offtrack_frac',
              'lap_or_truncation_frac', 'other_frac', 'mean_progress', 'mean_length']
    rows = []
    for cell, c in res['cells'].items():
        for s in c['seeds']:
            for (lo, hi), b in zip(res['edges'], s['bins']):
                rows.append([cell, s['seed'], _dones_text(c['fix_dones']), lo, hi, b['n'], _fmt(b['offtrack']),
                             _fmt(b['lap_or_trunc']), _fmt(b['other']), _fmt(b['progress']), _fmt(b['length'])])
    written.append(_write_csv(out / 'e1_bins.csv', header, rows,
                              f'E1 DeepRacer episode-end classes per cell, seed and {dv.BIN // 1000}K-step bin '
                              '(episodes binned by end step; complete bins only). lap_or_truncation = not '
                              f'off-track and (progress >= {LAP_PROGRESS:g} or truncated); other = the rest.'))

    header = ['cell', 'seed', 'dones', 'escaped', 'escape_bin', 'escape_step']
    rows = [[cell, s['seed'], _dones_text(c['fix_dones']), _fmt(s['escape_step'] is not None),
             '' if s['escape_bin'] is None else s['escape_bin'],
             '' if s['escape_step'] is None else s['escape_step']]
            for cell, c in res['cells'].items() for s in c['seeds']]
    written.append(_write_csv(out / 'e1_escape.csv', header, rows,
                              f'E1 time to escape: the end step of the first {dv.BIN // 1000}K-step bin whose '
                              f'mean episode length exceeds {ESCAPE_LENGTH} (empty = never within '
                              f'{budget:,} steps).'))

    header = ['cell', 'dones', 'n_seeds', 'n_episodes', 'offtrack_frac', 'offtrack_min', 'offtrack_max',
              'lap_or_truncation_frac', 'other_frac', 'mean_progress', 'offtrack_frac_first_bin',
              'offtrack_frac_final_bin', 'n_escaped', 'escape_steps']
    tex_header = ['cell', 'dones', 'n', 'episodes', 'off-track %', 'range %', 'lap/trunc. %', 'other %',
                  'progress %', 'off-track % first bin', 'off-track % final bin', 'escaped', 'time to escape']
    rows, tex_rows = [], []
    for cell, c in res['cells'].items():
        m = _cell_summary(c)
        rows.append([cell, _dones_text(c['fix_dones']), m['n'], m['episodes'], _fmt(m['offtrack']),
                     _fmt(m['offtrack_min']), _fmt(m['offtrack_max']), _fmt(m['lap_or_trunc']), _fmt(m['other']),
                     _fmt(m['progress']), _fmt(m['offtrack_first']), _fmt(m['offtrack_last']), m['n_escaped'],
                     ';'.join('' if x is None else str(x) for x in m['escape_steps'])])
        pct = lambda x: f'{100 * x:.1f}'   # noqa: E731
        tex_rows.append([cell, _dones_text(c['fix_dones']), m['n'], m['episodes'], pct(m['offtrack']),
                         f"{pct(m['offtrack_min'])}–{pct(m['offtrack_max'])}", pct(m['lap_or_trunc']),
                         pct(m['other']), f"{m['progress']:.1f}", pct(m['offtrack_first']), pct(m['offtrack_last']),
                         f"{m['n_escaped']}/{m['n']}", ', '.join(_k(x) for x in m['escape_steps'])])
    caption = (f'E1 DeepRacer descriptives per cell over {budget:,} steps. Fractions and progress are per-seed '
               'values averaged over seeds (range: min-max over seeds). Time to escape per seed, in seed order: '
               f'end of the first {dv.BIN // 1000}K-step bin with mean episode length > {ESCAPE_LENGTH}.')
    written += _write_table('e1_cells', header, rows, tex_rows, caption, 'llrrrrrrrrrrl', out)
    # tex_header replaces the CSV header in the TeX file
    tex_path = out / 'e1_cells.tex'
    from analysis.figures import _tex
    t = tex_path.read_text().splitlines()
    t[t.index(r'\midrule') - 1] = ' & '.join(_tex(h) for h in tex_header) + r' \\'
    tex_path.write_text('\n'.join(t) + '\n', encoding='utf-8')

    if figures:
        written += _fig_e1(res, out)
    return written


def _write_csv(path: Path, header: list, rows: list, caption: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        f.write(f'# {LABEL}: {caption}\n')
        w = csv.writer(f, lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)
    return path


def _fig_e1(res: dict, out: Path) -> list[Path]:
    plt, F = _figure_context()
    from matplotlib.lines import Line2D
    cells = res['cells']
    x = np.array([(lo + hi) / 2 for lo, hi in res['edges']]) / 1000.0
    budget_k = res['budget'] / 1000.0
    color = lambda c: F.SERIES[0] if cells[c]['fix_dones'] else F.MUTED   # noqa: E731
    with plt.rc_context(F.RC):
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
        fig.subplots_adjust(left=0.075, right=0.985, top=0.74, bottom=0.25, wspace=0.34)
        for ax, key, ylabel, scale, title in (
                (axes[0], 'offtrack', 'episodes ending off-track (%)', 100.0, 'Off-track episode ends'),
                (axes[1], 'progress', 'mean lap progress (%)', 1.0, 'Lap progress')):
            order = [c for c in cells if not cells[c]['fix_dones']] + [c for c in cells if cells[c]['fix_dones']]
            curves = {}
            for c in order:
                per_seed = np.array([[b[key] for b in s['bins']] for s in cells[c]['seeds']], dtype=float)
                with np.errstate(all='ignore'):
                    curves[c] = np.array([_mean(per_seed[:, j]) for j in range(per_seed.shape[1])]) * scale
            ends = {c: y[np.flatnonzero(~np.isnan(y))[-1]] for c, y in curves.items() if (~np.isnan(y)).any()}
            bug_mid = np.median([v for c, v in ends.items() if not cells[c]['fix_dones']] or [np.nan])
            for c in order:
                y, fixed = curves[c], cells[c]['fix_dones']
                ax.plot(x, y, color=color(c), lw=F.IQM_LW if fixed else F.SEED_LW + 0.3, zorder=3 if fixed else 2)
                # Selective direct labels: F, and any bugged cell ending > 5 points from the bugged median.
                if c in ends and (fixed or abs(ends[c] - bug_mid) > 5.0):
                    last = np.flatnonzero(~np.isnan(y))[-1]
                    ax.text(x[last] + budget_k * 0.015, y[last], c, color=F.INK if fixed else F.INK2,
                            fontsize=6.5, va='center', ha='left')
            ax.set_ylim(0, 102)
            ax.set_xlim(0, budget_k * 1.06)
            ax.set_xlabel('training step (thousands)')
            ax.set_ylabel(ylabel)
            ax.set_title(title)

        ax = axes[2]
        names = list(cells)
        never_y = budget_k * 1.12
        for i, c in enumerate(names):
            steps = [s['escape_step'] for s in cells[c]['seeds']]
            ys = [never_y if st is None else st / 1000.0 for st in steps]
            F._dots(ax, i + F._offsets(len(ys), 0.18), ys, color(c), alpha=0.9)
        ax.axhline(budget_k, color=F.AXIS, lw=0.6, zorder=1)
        ax.set_xticks(range(len(names)), names)
        ax.set_xlim(-0.6, len(names) - 0.4)
        ticks = [t for t in (0, 200, 400, 600) if t <= budget_k]
        ax.set_yticks(ticks + [never_y], [str(t) for t in ticks] + ['never'])
        ax.set_ylim(0, budget_k * 1.2)
        ax.set_xlabel('cell')
        ax.set_ylabel('time to escape (thousand steps)')
        ax.set_title(f'First bin with mean length > {ESCAPE_LENGTH}')

        handles = [Line2D([], [], color=F.SERIES[0], lw=F.IQM_LW, label='dones fixed (F)'),
                   Line2D([], [], color=F.MUTED, lw=F.SEED_LW + 0.3,
                          label='archived dones bug (' + ', '.join(c for c in names if not cells[c]['fix_dones'])
                          + ')')]
        fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.01, 0.875), ncol=2, handlelength=2.2)
        F._header(fig, f'{LABEL}  E1: DeepRacer episode ends by dones handling',
                  f'Mean over seeds per {dv.BIN // 1000}K-step bin (episodes binned by end step); right: one dot '
                  'per seed.')
        F._footnote(fig, f'{LABEL}. Plan: {PLAN}. Source: deepracer/sweeps/rev8/deepracer/*/episodes.csv. '
                         'Descriptive only; no test is applied.')
        return F._save(fig, 'e1_descriptives', out)


# ================================================================== E2

def _gae(rewards, values, dones, last_value, last_done):
    import torch
    from src.ppo_core import compute_gae
    t = lambda v: torch.tensor(v, dtype=torch.float64)   # noqa: E731
    adv, _ = compute_gae(t(rewards), t(values), t(dones), t(last_value), t(last_done), GAMMA, LAMBDA)
    return [float(a) for a in adv]


def _terminal_then_reset(r_t, v_t, v_0, fix_dones: bool) -> list[float]:
    """Rollout [terminal step T, first step 0' of the next episode]. Step 0'
    has zero TD error (r_0' = (1 - gamma) V(s_0'), V(s_1') = V(s_0')), so no
    later advantage chains into A_T and the bug's effect is isolated."""
    from src.run_config import done_after_reset
    return _gae([r_t, (1 - GAMMA) * v_0], [v_t, v_0], [0.0, done_after_reset(fix_dones)],
                last_value=v_0, last_done=0.0)


def _continue(r_k, v_t, v_next) -> list[float]:
    """Rollout [step T, step T+1 of the same episode], step T+1 with zero TD error."""
    return _gae([r_k, (1 - GAMMA) * v_next], [v_t, v_next], [0.0, 0.0], last_value=v_next, last_done=0.0)


CONDITION = (
    "With the archived dones (bug), a terminal step's TD target is r_T + gamma*V(s_0') instead of r_T, so "
    "(with zero subsequent TD errors) crashing at step T has a larger advantage than continuing iff "
    "gamma*[V(s_0') - V(s_T+1)] > r_continue - r_crash, whereas with correct dones crashing wins only iff "
    "r_crash > r_continue + gamma*V(s_T+1): the bug makes an earlier crash preferable whenever the critic values "
    "a fresh start more than the state the agent would continue into by more than the one-step reward gap "
    "divided by gamma. The terminal advantage itself changes sign (negative to positive) iff "
    "r_T < V(s_T) < r_T + gamma*V(s_0'). With lambda > 0, GAE also adds gamma*lambda*A(s_0') and the rest "
    "of the next episode's chained advantages to the crash; this term is zero in expectation under an accurate "
    "critic but not per sample (I3 fixture: the shift +7.4741 is gamma*V(s_0') = 4.95 plus 2.5241 chained)."
)


def e2_compute() -> dict:
    from src.run_config import done_after_reset
    # I3 fixture: flat critic V=5, rewards 1, 1, -1 (terminal at t=2), new episode 1, 1, 1.
    i3 = {}
    for fix in (True, False):
        dones = [0.0] * len(I3_REWARDS)
        dones[I3_TERMINAL + 1] = done_after_reset(fix)
        i3[fix] = _gae(I3_REWARDS, I3_VALUES, dones, I3_LAST_VALUE, 0.0)
    v0 = I3_VALUES[I3_TERMINAL + 1]
    i3_row = dict(adv_fixed=i3[True][I3_TERMINAL], adv_bug=i3[False][I3_TERMINAL], V_T=I3_VALUES[I3_TERMINAL],
                  V_0=v0, r_T=I3_REWARDS[I3_TERMINAL], gamma_v0=GAMMA * v0,
                  chained=GAMMA * LAMBDA * i3[False][I3_TERMINAL + 1])

    terminal = []
    for r_t in E2_TERMINAL_R:
        for dvv in E2_TERMINAL_DV:
            v0 = E2_V_T + dvv
            fixed = _terminal_then_reset(r_t, E2_V_T, v0, True)[0]
            bug = _terminal_then_reset(r_t, E2_V_T, v0, False)[0]
            terminal.append(dict(r_T=r_t, V_T=E2_V_T, V_0=v0, dV=dvv, adv_fixed=fixed, adv_bug=bug,
                                 shift=bug - fixed, sign_flip=bool(fixed < 0 < bug)))

    crash = []
    for v_next in E2_V_NEXT:
        for v0 in E2_V_0:
            a_cont = _continue(E2_R_CONTINUE, E2_V_T, v_next)[0]
            a_fix = _terminal_then_reset(E2_R_CRASH, E2_V_T, v0, True)[0]
            a_bug = _terminal_then_reset(E2_R_CRASH, E2_V_T, v0, False)[0]
            crash.append(dict(r_crash=E2_R_CRASH, r_continue=E2_R_CONTINUE, V_T=E2_V_T, V_next=v_next, V_0=v0,
                              adv_continue=a_cont, adv_crash_fixed=a_fix, adv_crash_bug=a_bug,
                              pref_fixed=a_fix - a_cont, pref_bug=a_bug - a_cont,
                              crash_preferred_fixed=bool(a_fix > a_cont), crash_preferred_bug=bool(a_bug > a_cont)))
    return dict(i3=i3_row, terminal=terminal, crash_vs_continue=crash, condition=CONDITION)


def e2(out: Path = OUT_DIR) -> list[Path]:
    res = e2_compute()
    out = Path(out)
    i3 = res['i3']
    header = ['example', 'r_T', 'V(s_T)', "V(s_0')", "V(s_0') - V(s_T)", 'A_T fixed', 'A_T bug', 'bug shift',
              "of which gamma*V(s_0')", "of which chained gamma*lambda*A(s_0')", 'sign flip']
    rows = [['I3 fixture', i3['r_T'], i3['V_T'], i3['V_0'], i3['V_0'] - i3['V_T'], i3['adv_fixed'], i3['adv_bug'],
             i3['adv_bug'] - i3['adv_fixed'], i3['gamma_v0'], i3['chained'], i3['adv_fixed'] < 0 < i3['adv_bug']]]
    for r in res['terminal']:
        rows.append(['grid', r['r_T'], r['V_T'], r['V_0'], r['dV'], r['adv_fixed'], r['adv_bug'], r['shift'],
                     GAMMA * r['V_0'], r['shift'] - GAMMA * r['V_0'], r['sign_flip']])
    csv_rows = [[_fmt(x, 10) if isinstance(x, float) else _fmt(x) for x in r] for r in rows]
    tex_rows = [[_fmt(x, 4) if isinstance(x, float) else _fmt(x) for x in r] for r in rows]
    caption = (f'E2 terminal advantage A_T through compute_gae (float64, gamma={GAMMA}, lambda={LAMBDA}), with '
               'correct dones (fixed) and the archived dones (bug). I3 fixture: flat critic V=5, rewards 1, 1, -1 '
               "(terminal), then 1, 1, 1. Grid: the next episode's first step has zero TD error, so the shift is "
               "exactly gamma*V(s_0') (chained part zero up to rounding).")
    written = _write_table('e2_terminal', header, csv_rows, tex_rows, caption, 'lrrrrrrrrrl', out)

    header = ['r_crash', 'r_continue', 'V(s_T)', 'V(s_T+1)', "V(s_0')", "gamma*(V(s_0') - V(s_T+1))",
              'r_continue - r_crash', 'A continue', 'A crash fixed', 'A crash bug', 'crash - continue fixed',
              'crash - continue bug', 'crash preferred fixed', 'crash preferred bug']
    rows = [[r['r_crash'], r['r_continue'], r['V_T'], r['V_next'], r['V_0'], GAMMA * (r['V_0'] - r['V_next']),
             r['r_continue'] - r['r_crash'], r['adv_continue'], r['adv_crash_fixed'], r['adv_crash_bug'],
             r['pref_fixed'], r['pref_bug'], r['crash_preferred_fixed'], r['crash_preferred_bug']]
            for r in res['crash_vs_continue']]
    csv_rows = [[_fmt(x, 10) if isinstance(x, float) else _fmt(x) for x in r] for r in rows]
    tex_rows = [[_fmt(x, 4) if isinstance(x, float) else _fmt(x) for x in r] for r in rows]
    caption = ('E2 crash versus continue from the same state s_T, each branch through compute_gae with zero '
               'subsequent TD errors: crash = terminal step then reset to s_0\'; continue = one more step to '
               's_T+1. The bug prefers the crash iff gamma*(V(s_0\') - V(s_T+1)) > r_continue - r_crash.')
    written += _write_table('e2_crash_vs_continue', header, csv_rows, tex_rows, caption, 'rrrrrrrrrrrrll', out)

    cond = out / 'e2_condition.txt'
    cond.write_text(f'{LABEL}\nE2 derived condition ({PLAN})\n\n{res["condition"]}\n', encoding='utf-8')
    written.append(cond)
    return written


# ================================================================== E3 runs

@dataclasses.dataclass(frozen=True)
class E3Job:
    out_dir: str
    cell_id: str
    cfg: dict
    seed: int
    budget: int
    archived_dones_bug: bool


def result_path(out_dir, cell_id: str, seed: int) -> Path:
    return Path(out_dir) / f'{cell_id}__seed{seed}.json'


def registered_inputs() -> tuple[dict, int]:
    """The adopted overrides and the registered budget, read and cross-checked
    exactly as the v8 sweep reads them (testbed.sweep.v8_inputs). This is
    provenance only: the pre-registration guard (assert_preregistered) is
    deliberately not applied, because these runs are exploratory."""
    from testbed import sweep
    overrides, budget, _ = sweep.v8_inputs()
    return overrides, budget


def e3_jobs(out_dir, budget: int) -> list[E3Job]:
    """The 40 declared runs, seed-major so a partial sweep covers every arm."""
    from testbed.gates import v8_config
    overrides, _ = registered_inputs()
    jobs = []
    for seed in E3_SEEDS:
        for cell_id, k, bug in E3_ARMS:
            cfg = dataclasses.asdict(v8_config(**overrides, num_frames=k))
            jobs.append(E3Job(str(out_dir), cell_id, cfg, seed, int(budget), bug))
    return jobs


def cached_ok(job: E3Job) -> bool:
    """True if the job's record exists and records the job's own config,
    budget and flag; False if absent. Anything else is never reused or
    overwritten: SystemExit naming the file."""
    path = result_path(job.out_dir, job.cell_id, job.seed)
    if not path.exists():
        return False
    rec = json.loads(path.read_text())
    if (rec.get('config') != json.loads(json.dumps(job.cfg)) or rec.get('budget') != job.budget
            or rec.get('archived_dones_bug') != job.archived_dones_bug):
        raise SystemExit(f"Cached run file '{path}' records a different config, budget "
                         f"({rec.get('budget')!r} vs {job.budget!r}) or archived_dones_bug "
                         f"({rec.get('archived_dones_bug')!r} vs {job.archived_dones_bug!r}) than this job; "
                         'refusing to reuse or overwrite it.')
    return True


def run_one(job: E3Job) -> tuple[str, str]:
    """One run, recorded in testbed.sweep._run_one's schema plus
    `archived_dones_bug` and the exploratory status; written atomically."""
    path = result_path(job.out_dir, job.cell_id, job.seed)
    if cached_ok(job):
        return str(path), 'skipped'
    import torch
    torch.set_num_threads(1)     # as testbed.sweep: reproducible reductions per process
    from testbed.endpoint import final_window_normalized_distance
    from testbed.env import TestbedConfig
    from testbed.sweep import WINDOW_FRACTION
    from testbed.train import crash_rate, final_window_indices, finish_rate, mean_crash_position, train

    cfg = TestbedConfig(**job.cfg)
    t0 = time.time()
    result = train(cfg=cfg, total_timesteps=job.budget, seed=job.seed, archived_dones_bug=job.archived_dones_bug)
    wall = time.time() - t0
    idx = final_window_indices(result, fraction=WINDOW_FRACTION, total_timesteps=job.budget)
    finished_w = [result.episode_finished[i] for i in idx]
    lengths_w = [result.episode_lengths[i] for i in idx]
    terminated_w = [result.episode_terminated[i] for i in idx]
    positions_w = [result.episode_end_positions[i] for i in idx]
    out_dir = Path(job.out_dir)
    record = {
        'experiment': EXPERIMENT,
        'sweep_dir': (str(out_dir.resolve().relative_to(REPO / 'deepracer' / 'sweeps'))
                      if out_dir.resolve().is_relative_to(REPO / 'deepracer' / 'sweeps') else str(out_dir)),
        'cell_id': job.cell_id,
        'seed': job.seed,
        'config': job.cfg,
        'archived_dones_bug': job.archived_dones_bug,
        'status': LABEL,
        'plan': PLAN,
        'budget': job.budget,
        'window_fraction': WINDOW_FRACTION,
        'finish_rate': finish_rate(finished_w),
        'mean_length_final_window': float(sum(lengths_w) / len(lengths_w)) if lengths_w else 0.0,
        'crash_rate_final_window': crash_rate(terminated_w),
        'mean_crash_position_final_window': mean_crash_position(positions_w, terminated_w),
        'total_episodes': len(result.episode_lengths),
        'global_steps': result.global_steps,
        'wall_clock_seconds': wall,
        'normalized_distance': final_window_normalized_distance(result, cfg, job.budget, WINDOW_FRACTION),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(record, indent=2))
    os.replace(tmp, path)        # a killed worker never leaves a partial record
    return str(path), 'done'


def _execute(jobs: list[E3Job], workers: int) -> None:
    t_start = time.time()
    if workers <= 1:
        results = (run_one(j) for j in jobs)
        for n, (path, status) in enumerate(results, 1):
            print(f'[{n}/{len(jobs)}] {path} -> {status} ({time.time() - t_start:.0f}s)', flush=True)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_one, j): j for j in jobs}
        for n, fut in enumerate(as_completed(futures), 1):
            path, status = fut.result()
            print(f'[{n}/{len(jobs)}] {path} -> {status} ({time.time() - t_start:.0f}s)', flush=True)


def e3_run(out_dir: Path, budget: int | None, workers: int, limit: int | None) -> int:
    reg_budget = registered_inputs()[1]
    jobs = e3_jobs(out_dir, reg_budget if budget is None else budget)
    if limit is not None:
        jobs = jobs[:limit]
    pending = [j for j in jobs if not cached_ok(j)]
    print(f'{LABEL}: {len(jobs)} runs requested into {out_dir}, {len(jobs) - len(pending)} already done, '
          f'{len(pending)} to run with {workers} workers (budget {jobs[0].budget if jobs else "-"}).', flush=True)
    if pending:
        _execute(pending, workers)
    return 0


# ================================================================== E3 analysis

def load_e3(root: Path) -> dict:
    """{arm: [record, ...]} in seed order, validated against the declared arms."""
    arms = {a: [] for a, _, _ in E3_ARMS}
    spec = {a: (k, bug) for a, k, bug in E3_ARMS}
    for p in sorted(Path(root).glob('*__seed*.json')):
        rec = json.loads(p.read_text())
        arm = rec.get('cell_id')
        if arm not in spec:
            raise ValueError(f'{p}: cell_id {arm!r} is not a declared E3 arm')
        k, bug = spec[arm]
        if rec.get('archived_dones_bug') is not bug:
            raise ValueError(f"{p}: archived_dones_bug={rec.get('archived_dones_bug')!r} contradicts arm {arm}")
        if rec.get('config', {}).get('num_frames') != k:
            raise ValueError(f"{p}: num_frames={rec.get('config', {}).get('num_frames')!r} contradicts arm {arm}")
        arms[arm].append(rec)
    missing = [a for a, recs in arms.items() if not recs]
    if missing:
        raise ValueError(f"E3 analysis: no records for arm(s) {', '.join(missing)} in {root}")
    budgets = {r['budget'] for recs in arms.values() for r in recs}
    if len(budgets) != 1:
        raise ValueError(f'E3 analysis: records mix budgets {sorted(budgets)}')
    return {a: sorted(recs, key=lambda r: r['seed']) for a, recs in arms.items()}


def e3_compute(root: Path) -> dict:
    arms = load_e3(root)
    budget = next(iter(arms.values()))[0]['budget']
    if Path(root).resolve() == E3_DIR.resolve() and budget != registered_inputs()[1]:
        raise ValueError(f'E3 analysis: {root} records budget {budget}, not the registered budget')
    values = {a: [float(r['normalized_distance']) for r in recs] for a, recs in arms.items()}
    per_arm = {a: dict(n=len(v), seeds=[r['seed'] for r in arms[a]], iqm=stats.iqm_ci(v, rng=_rng()))
               for a, v in values.items()}
    diffs = []
    for name, expectation, direction, members, fn in CONTRASTS:
        est = stats.bootstrap_ci(fn, *[values[m] for m in members], rng=_rng())
        diffs.append(dict(name=name, expectation=expectation, direction=direction, arms=members, est=est))
    return dict(values=values, arms=per_arm, diffs=diffs, budget=budget)


def e3_analyse(root: Path = E3_DIR, out: Path = OUT_DIR, figures: bool = True) -> list[Path]:
    res = e3_compute(root)
    out = Path(out)
    spec = {a: (k, bug) for a, k, bug in E3_ARMS}
    written = []

    rows = [[a, spec[a][0], _fmt(spec[a][1]), s, _fmt(v)]
            for a in res['values'] for s, v in zip(res['arms'][a]['seeds'], res['values'][a])]
    written.append(_write_csv(out / 'e3_runs.csv', ['arm', 'k', 'archived_dones_bug', 'seed', 'normalized_distance'],
                              rows, f"E3 per-run normalised distance (final 10% of {res['budget']:,} steps, "
                                    'fraction of reference).'))

    header = ['arm', 'k', 'archived_dones_bug', 'n', 'iqm', 'ci_lo', 'ci_hi']
    rows, tex_rows = [], []
    for a, v in res['arms'].items():
        m, lo, hi = v['iqm']
        rows.append([a, spec[a][0], _fmt(spec[a][1]), v['n'], _fmt(m), _fmt(lo), _fmt(hi)])
        tex_rows.append([a, spec[a][0], _fmt(spec[a][1]), v['n'], f'{m:.3f}', f'{lo:.3f}', f'{hi:.3f}'])
    caption = ('E3 testbed replication: IQM normalised distance (fraction of reference) per arm with its 95% '
               f"stratified-bootstrap percentile CI (analysis.stats, RNG seed {stats.RNG_SEED}), adopted Revision 8 "
               f"configuration, {res['budget']:,} steps.")
    written += _write_table('e3_arms', header, rows, tex_rows, caption, 'lrlrrrr', out)

    header = ['contrast', 'declared_expectation', 'expected_direction', 'arms', 'estimate', 'ci_lo', 'ci_hi']
    rows, tex_rows = [], []
    for d in res['diffs']:
        m, lo, hi = d['est']
        base = [d['name'], d['expectation'], d['direction'], ' '.join(d['arms'])]
        rows.append(base + [_fmt(m), _fmt(lo), _fmt(hi)])
        tex_rows.append(base + [f'{m:.3f}', f'{lo:.3f}', f'{hi:.3f}'])
    caption = ("E3 declared differences of IQM normalised distance with 95% stratified-bootstrap percentile CIs "
               f"(RNG seed {stats.RNG_SEED}, a fresh generator per row). (a) the bug lowers the score at k=1 and "
               "k=4; (b) the bug's cost, IQM(fixed) - IQM(bug), is at least the k=1 to k=4 observability gain. "
               'Estimates and intervals only; no test or label is applied.')
    written += _write_table('e3_differences', header, rows, tex_rows, caption, 'lllllrr', out)

    if figures:
        written += _fig_e3(res, out)
    return written


def _fig_e3(res: dict, out: Path) -> list[Path]:
    plt, F = _figure_context()
    from matplotlib.lines import Line2D
    spec = {a: (k, bug) for a, k, bug in E3_ARMS}
    xpos = {'k1_fixed': 0.0, 'k1_bug': 1.0, 'k4_fixed': 2.5, 'k4_bug': 3.5}
    color = lambda a: F.SERIES[1] if spec[a][1] else F.SERIES[0]   # noqa: E731
    with plt.rc_context(F.RC):
        fig, (ax, gx) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw=dict(width_ratios=[1, 1.25]))
        fig.subplots_adjust(left=0.09, right=0.985, top=0.74, bottom=0.2, wspace=0.62)
        for a, x in xpos.items():
            v = res['values'][a]
            F._dots(ax, x - 0.12 + F._offsets(len(v), 0.12), v, color(a), alpha=0.6, size=3.2)
            F._iqm_ci_mark(ax, x + 0.2, res['arms'][a]['iqm'])
        ax.set_xticks(list(xpos.values()), ['fixed', 'bug', 'fixed', 'bug'])
        for x, txt in ((0.5, 'k=1 blind'), (3.0, 'k=4 ordered')):
            ax.text(x, -0.13, txt, transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=6.8,
                    color=F.INK2)
        ax.set_xlim(-0.6, 4.1)
        ax.set_ylabel(F.TB_YLABEL)
        ax.set_title('Per arm')

        diffs = res['diffs']
        ys = np.arange(len(diffs))[::-1]
        gx.axvline(0, color=F.AXIS, lw=0.8, zorder=1)
        for y, d in zip(ys, diffs):
            m, lo, hi = d['est']
            gx.plot([lo, hi], [y, y], color=F.INK, lw=1.1, solid_capstyle='butt', zorder=4)
            F._dots(gx, [m], [y], F.INK, size=F.DOT + 0.4, zorder=5)
        short = {CONTRAST_NAMES[0]: '(a) bug − fixed, k=1', CONTRAST_NAMES[1]: '(a) bug − fixed, k=4',
                 CONTRAST_NAMES[2]: 'gain: k=4 − k=1, fixed', CONTRAST_NAMES[3]: '(b) cost at k=1 − gain',
                 CONTRAST_NAMES[4]: '(b) cost at k=4 − gain'}
        gx.set_yticks(ys, [short[d['name']] for d in diffs], fontsize=6.2)
        gx.grid(axis='x', color=F.GRID, lw=0.5)
        gx.grid(axis='y', visible=False)
        gx.set_xlabel('difference in IQM (fraction of reference)')
        gx.set_title('Declared differences, 95% bootstrap CI')

        handles = [Line2D([], [], marker='o', ls='none', color=F.SERIES[0], markeredgecolor=F.SURFACE,
                          markersize=3.2, label='seed, dones fixed'),
                   Line2D([], [], marker='o', ls='none', color=F.SERIES[1], markeredgecolor=F.SURFACE,
                          markersize=3.2, label='seed, archived dones bug'),
                   Line2D([], [], marker='o', color=F.INK, lw=1.1, markersize=F.DOT + 0.8,
                          markeredgecolor=F.SURFACE, label='IQM, 95% bootstrap CI')]
        fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.01, 0.885), ncol=3, handlelength=1.8)
        n = sorted({v['n'] for v in res['arms'].values()})
        F._header(fig, f'{LABEL}  E3: archived dones bug in the testbed',
                  f"Adopted Revision 8 configuration, {res['budget']:,} steps, n = {'/'.join(map(str, n))} seeds "
                  'per arm; normalised distance over the final 10% of steps.')
        F._footnote(fig, f'{LABEL}. Plan: {PLAN}. Estimates and intervals only; no test or label is applied.\n'
                         'cost = IQM(fixed) − IQM(bug) at that k; gain = IQM(k=4 fixed) − IQM(k=1 fixed).')
        return F._save(fig, 'e3_testbed', out)


# ================================================================== CLI

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='python -m analysis.exploratory_dones',
                                     description=f'{LABEL} dones-mechanism follow-up ({PLAN}).')
    sub = parser.add_subparsers(dest='cmd', required=True)
    p1 = sub.add_parser('e1', help='DeepRacer descriptives (no new compute)')
    p1.add_argument('--root', type=Path, default=DEEPRACER_ROOT)
    p1.add_argument('--out', type=Path, default=OUT_DIR)
    p2 = sub.add_parser('e2', help='the mechanism through compute_gae')
    p2.add_argument('--out', type=Path, default=OUT_DIR)
    p3 = sub.add_parser('e3-run', help='the 40 testbed runs')
    p3.add_argument('--workers', type=int, default=DEFAULT_WORKERS)
    p3.add_argument('--out', type=Path, default=E3_DIR)
    p3.add_argument('--budget', type=int, default=None,
                    help='smoke tests only: refused unless --out is a non-default directory')
    p3.add_argument('--limit', type=int, default=None,
                    help='run only the first N jobs; smoke tests only, refused unless --out is non-default')
    p4 = sub.add_parser('e3-analyse', help='IQM per arm and the declared differences')
    p4.add_argument('--root', type=Path, default=E3_DIR)
    p4.add_argument('--out', type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)

    if args.cmd == 'e3-run':
        default_out = args.out.resolve() == E3_DIR.resolve()
        if default_out and (args.budget is not None or args.limit is not None):
            parser.error(f'--budget/--limit are refused for the declared output {E3_DIR}; the registered '
                         'budget and all 40 runs are used there. Pass a non-default --out for a smoke test.')
        return e3_run(args.out, args.budget, args.workers, args.limit)
    written = {'e1': lambda: e1(root=args.root, out=args.out),
               'e2': lambda: e2(out=args.out),
               'e3-analyse': lambda: e3_analyse(root=args.root, out=args.out)}[args.cmd]()
    for p in written:
        print(p.relative_to(REPO) if p.is_relative_to(REPO) else p)
    if args.cmd == 'e2':
        print('\n' + CONDITION)
    return 0


if __name__ == '__main__':
    sys.exit(main())
