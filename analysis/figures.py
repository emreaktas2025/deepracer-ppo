"""
Every paper figure and table, from committed data only:

    python -m analysis.figures

Reads the raw run records (testbed T2v8-T5v8, benchmarks, DeepRacer), the
verdict JSONs in results/, the testbed instrument (ceiling gate + search) and
protocol/protocol.yaml. Writes PDF + PNG (300 dpi) figures to
results/figures/ and CSV + booktabs .tex tables to results/tables/. It never
writes anywhere else and never modifies an input.

Display only: every plotted or tabulated quantity is either read from a
verdict JSON / instrument file or computed with the registered estimators
(analysis.stats.iqm / iqm_ci, analysis.deepracer_verdicts binning and
endpoint window). No new test is run and no label is derived here. Each
bootstrap interval starts its own generator at stats.RNG_SEED, so a re-run
is byte-identical for the CSV/TeX tables (and the PDFs, whose CreationDate
is suppressed).

Wording (spec §0.6): testbed scores are a "fraction of reference" (the
reference check failed, so they are never "of optimum"); every DeepRacer
figure is labelled descriptive, because the pre-registered gate failed.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from analysis import benchmark_verdicts as bench  # noqa: E402
from analysis import deepracer_verdicts as dv  # noqa: E402
from analysis import stats  # noqa: E402
from analysis.testbed_v8_verdicts import load_experiment  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / 'results'                     # inputs (read only)
OUT_ROOT = REPO / 'results'                    # outputs go to OUT_ROOT/figures, OUT_ROOT/tables
PROTOCOL = REPO / 'protocol' / 'protocol.yaml'
TESTBED_ROOT = REPO / 'deepracer' / 'sweeps'
BENCH_ROOT = REPO / 'deepracer' / 'sweeps' / 'rev8' / 'bench'
DEEPRACER_ROOT = REPO / 'deepracer' / 'sweeps' / 'rev8' / 'deepracer'

DPI = 300
FIGURES = ('deepracer_curves', 'deepracer_progress', 'testbed_arms', 'testbed_t5_dose_response',
           'benchmark_arms', 'ceiling_search')
TABLES = ('verdicts', 'deepracer_cells', 'testbed_ceilings')

# DeepRacer cells: the control C, the Holm family in registered order, the positive control P,
# then F last (its episode-length scale is ~10x the others').
DR_CELLS = ('C', 'A', 'D', 'E', 'B', 'P', 'F')

# Testbed arms: (label, experiment, cell, dominated-ceiling class or None).
# k=4 is T2v8/k4; T3v8/ordered_k4 is the same configuration (same cell hash).
TB_ARMS = (
    ('k=1', 'T2v8', 'k1', 'blind_k1'),
    ('k=2', 'T2v8', 'k2', 'ordered_k2'),
    ('k=3', 'T2v8', 'k3', 'ordered_k3'),
    ('k=4', 'T2v8', 'k4', 'ordered_k4'),
    ('repeated\nk=4', 'T3v8', 'repeated_k4', 'repeated_k4'),
    ('shuffled\nk=4', 'T3v8', 'shuffled_k4', 'shuffled_k4'),
    ('sighted\nk=1', 'T3v8', 'sighted_k1', 'sighted_k1'),
    ('GRU\nk=1', 'T3v8', 'gru_k1', None),
)
T5_INERTIAS = ('0.0', '0.75', '0.96')
BENCH_ARMS = (('full', 'full'), ('masked_k1', 'k=1'), ('masked_k2', 'k=2'), ('masked_k4', 'k=4'),
              ('masked_k4_repeated', 'rep.\nk=4'), ('masked_k4_shuffled', 'shuf.\nk=4'),
              ('masked_gru', 'GRU\nk=1'))
CEILING_PANELS = (('blind_k1', 'blind k=1', 'G1_blind_max', 'G1: ≤ {:g}'),
                  ('ordered_k2', 'ordered k=2', 'G2_k2_min', 'G2: ≥ {:g}'),
                  ('sighted_k1', 'sighted k=1', 'G3_sighted_min', 'G3: ≥ {:g}'),
                  ('repeated_k4', 'repeated k=4', None, None))

TB_YLABEL = 'normalised distance\n(fraction of reference)'

# ----------------------------------------------------------------- style
# dataviz reference palette, light mode, on a white print surface. Slots 1-2
# validated (scripts/validate_palette.js, --surface #ffffff, adjacent and
# all-pairs: CVD dE 24.7, normal-vision dE 33.6, both >= 3:1 contrast).
SURFACE = '#ffffff'
INK = '#0b0b0b'            # primary text / reference ink
INK2 = '#52514e'           # secondary text
MUTED = '#898781'          # muted annotations
GRID = '#e1e0d9'           # hairline grid
AXIS = '#c3c2b7'           # baseline / axis
WASH = '#f0efec'           # neutral band (registered regions)
SERIES = ('#2a78d6', '#eb6834')     # categorical slot 1 (blue), slot 2 (orange)

RC = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 7.5,
    'axes.titlesize': 8,
    'axes.titleweight': 'semibold',
    'axes.titlelocation': 'left',
    'axes.titlecolor': INK,
    'axes.labelsize': 7.5,
    'axes.labelcolor': INK2,
    'axes.edgecolor': AXIS,
    'axes.linewidth': 0.6,
    'axes.facecolor': SURFACE,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'axes.grid.axis': 'y',
    'axes.axisbelow': True,
    'grid.color': GRID,
    'grid.linewidth': 0.5,
    'grid.linestyle': '-',
    'xtick.color': AXIS,
    'ytick.color': AXIS,
    'xtick.labelcolor': INK2,
    'ytick.labelcolor': INK2,
    'xtick.labelsize': 6.5,
    'ytick.labelsize': 6.5,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'xtick.major.size': 2.5,
    'ytick.major.size': 2.5,
    'legend.fontsize': 6.5,
    'legend.frameon': False,
    'legend.labelcolor': INK2,
    'lines.solid_capstyle': 'round',
    'lines.solid_joinstyle': 'round',
    'figure.facecolor': SURFACE,
    'savefig.facecolor': SURFACE,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.hashsalt': 'analysis.figures',
}
IQM_LW = 1.6              # the thick (2px-equivalent at print size) series line
SEED_LW = 0.6
DOT = 4.2                 # marker size in points (>= 8px at 300 dpi)
RING = 0.8                # surface ring around dots


# ----------------------------------------------------------------- inputs

def _json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding='utf-8'))


def _rng() -> np.random.Generator:
    return np.random.default_rng(stats.RNG_SEED)


def _ci(values) -> tuple[float, float, float]:
    """IQM and its registered 95% stratified-bootstrap percentile CI, a fresh RNG per call."""
    return stats.iqm_ci(values, rng=_rng())


def _seed_sorted(recs: list) -> list:
    return sorted(recs, key=lambda r: r['seed'])


def load_inputs() -> dict:
    protocol = yaml.safe_load(PROTOCOL.read_text(encoding='utf-8'))
    testbed = {e: {c: _seed_sorted(r) for c, r in load_experiment(TESTBED_ROOT / e).items()}
               for e in ('T2v8', 'T3v8', 'T5v8')}
    runs = dv.load_runs(DEEPRACER_ROOT)
    # Lap progress is not part of the verdict loader; read it from the same run
    # directories, in the same (sorted) order dv.load_runs uses.
    for cell, seeds in runs.items():
        dirs = sorted(d for d in DEEPRACER_ROOT.glob(f'{cell}_seed*') if d.is_dir())
        assert len(dirs) == len(seeds)
        for d, r in zip(dirs, seeds):
            with open(d / 'episodes.csv', newline='') as f:
                rows = list(csv.DictReader(f))
            steps = np.array([int(x['global_step']) for x in rows])
            assert np.array_equal(steps, r['end_steps'])
            r['progress'] = np.array([float(x['progress']) for x in rows])
    with open(RESULTS / 'ceiling_search.csv', newline='') as f:
        search = list(csv.DictReader(f))
    return dict(
        protocol=protocol, testbed=testbed, bench=bench.load(BENCH_ROOT), runs=runs, search=search,
        tb_verdicts=_json('testbed_verdicts.json'), bench_verdicts=_json('benchmark_verdicts.json'),
        dr_verdicts=_json('deepracer_verdicts.json'), gate=_json('ceiling_gate_adopted.json'),
        geometry=_json('geometry_prediction.json'))


def _nd(recs) -> list[float]:
    return [r['normalized_distance'] for r in recs]


def derive(inp: dict) -> dict:
    """Every displayed quantity, computed once and shared by the figures and tables."""
    tb, gate = inp['testbed'], inp['gate']
    arms = []
    for label, exp, cell, cls in TB_ARMS:
        v = _nd(tb[exp][cell])
        arms.append(dict(label=label, exp=exp, cell=cell, cls=cls, values=v, iqm=_ci(v),
                         ceiling=gate['ceilings'].get(cls) if cls else None,
                         raw_ceiling=gate['raw_ceilings'].get(cls) if cls else None))
    same_k4 = _nd(tb['T2v8']['k4']) == _nd(tb['T3v8']['ordered_k4'])

    t5 = {}
    clauses = inp['tb_verdicts']['T5v8']['clauses']
    for i in T5_INERTIAS:
        k1, k4 = _nd(tb['T5v8'][f'inertia{i}_k1']), _nd(tb['T5v8'][f'inertia{i}_k4'])
        clause_name, clause = next((n, c) for n, c in clauses.items() if n.startswith(f'inertia {i}:'))
        ceil = gate['t5_ceilings'][i]
        t5[i] = dict(k1=_ci(k1), k4=_ci(k4), k1_values=k1, k4_values=k4, clause=clause_name,
                     learned_gap=(clause['diff'], clause['lo'], clause['hi']), label=clause['label'],
                     ceiling_k1=ceil['blind_k1'], ceiling_k4=ceil['ordered_k4'],
                     ceiling_gap=ceil['ordered_k4'] - ceil['blind_k1'],
                     prediction=gate['t5_predictions'][i])

    benchmarks = {}
    for env, records in inp['bench'].items():
        scale = abs(stats.iqm(records['full']))          # benchmark_verdicts' normalisation
        assert np.isclose(scale, inp['bench_verdicts'][env]['scale'])
        per_arm = {}
        for arm, _ in BENCH_ARMS:
            v = [x / scale for x in records[arm]]
            per_arm[arm] = dict(values=v, iqm=_ci(v))
        benchmarks[env] = dict(scale=scale, arms=per_arm, label=inp['bench_verdicts'][env]['label'])

    runs, dverd = inp['runs'], inp['dr_verdicts']['verdicts']
    dr = {}
    for cell in DR_CELLS:
        seeds = runs[cell]
        bins = np.array([dv.bin_means(r['end_steps'], r['lengths']) for r in seeds])
        endpoints = [dv.endpoint(r['end_steps'], r['lengths']) for r in seeds]
        assert np.allclose(endpoints, dverd[cell]['endpoints'])
        progress = [dv.endpoint(r['end_steps'], r['progress']) for r in seeds]   # same final-10% window
        dr[cell] = dict(bins=bins, bin_iqm=np.array([stats.iqm(bins[:, j]) for j in range(bins.shape[1])]),
                        endpoints=endpoints, endpoint_iqm=stats.iqm(endpoints), progress=progress,
                        progress_iqm=stats.iqm(progress), n=dverd[cell]['n'],
                        n_escaped=dverd[cell]['n_escaped'], n_plateau=dverd[cell]['n_plateau'])
    c = dverd['C']
    gate_text = ('confirmatory (gate passed)' if dverd['gates_pass'] else
                 f"descriptive (gate failed: C reproduced in {c['n_plateau']}/{c['n']} seeds)")
    return dict(arms=arms, same_k4=same_k4, t5=t5, benchmarks=benchmarks, dr=dr, dr_gate_text=gate_text)


# ----------------------------------------------------------------- helpers

def _save(fig, name: str, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    pdf, png = out / f'{name}.pdf', out / f'{name}.png'
    fig.savefig(pdf, metadata={'CreationDate': None, 'Creator': None, 'Producer': None})
    fig.savefig(png, dpi=DPI, metadata={'Software': None})
    plt.close(fig)
    return [pdf, png]


def _header(fig, title: str, subtitle: str | None = None) -> None:
    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.05 / h, title, ha='left', va='top', fontsize=9, fontweight='semibold', color=INK)
    if subtitle:
        fig.text(0.01, 1 - 0.23 / h, subtitle, ha='left', va='top', fontsize=7, color=INK2)


def _footnote(fig, text: str) -> None:
    fig.text(0.01, 0.01, text, ha='left', va='bottom', fontsize=6, color=MUTED)


def _offsets(n: int, width: float) -> np.ndarray:
    """Deterministic strip-plot offsets in seed order."""
    return np.linspace(-width, width, n) if n > 1 else np.zeros(1)


def _dots(ax, x, y, color, alpha=1.0, size=DOT, zorder=3, **kw):
    ax.plot(x, y, 'o', color=color, alpha=alpha, markersize=size, markeredgecolor=SURFACE,
            markeredgewidth=RING, linestyle='none', zorder=zorder, **kw)


def _iqm_ci_mark(ax, x, est, color=INK, zorder=5, cap=0.06, size=DOT + 0.8):
    m, lo, hi = est
    ax.plot([x, x], [lo, hi], color=color, lw=1.1, solid_capstyle='butt', zorder=zorder)
    ax.plot([x - cap, x + cap], [lo, lo], color=color, lw=0.8, zorder=zorder)
    ax.plot([x - cap, x + cap], [hi, hi], color=color, lw=0.8, zorder=zorder)
    _dots(ax, [x], [m], color, size=size, zorder=zorder + 1)


# ----------------------------------------------------------------- figures

def fig_deepracer_curves(inp, d, out) -> list[Path]:
    dr, cells_cfg = d['dr'], inp['protocol']['deepracer']['cells']
    lo_band, hi_band = dv.PLATEAU_BAND
    esc = dv.ESCAPE_PRIMARY_MEAN
    geo = inp['geometry']['predicted_steps']
    n_bins = dr['C']['bins'].shape[1]
    x = (np.arange(n_bins) * dv.BIN + dv.BIN / 2) / 1000.0

    def top(cells):
        m = max(np.nanmax(dr[c]['bins']) for c in cells)
        return float(np.ceil(m * 1.08 / 25.0) * 25.0)
    shared = [c for c in DR_CELLS if c != 'F']
    y_shared, y_f = top(shared), top(['F'])

    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.4), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.83, bottom=0.12, wspace=0.28, hspace=0.42)
    for ax, cell in zip(axes.flat, DR_CELLS):
        cfg, v = cells_cfg[cell], dr[cell]
        ax.axhspan(lo_band, hi_band, color=WASH, zorder=0, lw=0)
        ax.axhline(esc, color=INK2, lw=0.7, ls=(0, (4, 2)), zorder=1)
        ax.axhline(geo, color=INK2, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
        for row in v['bins']:
            ax.plot(x, row, color=SERIES[0], lw=SEED_LW, alpha=0.45, zorder=2)
        ax.plot(x, v['bin_iqm'], color=SERIES[0], lw=IQM_LW, zorder=3)
        frames = f"k={cfg['num_frames']}" + (f" {cfg['stack_mode']}" if cfg['num_frames'] > 1 else '')
        title = f"{cell}  ·  reward {cfg['reward']}, {frames}" + (', dones fixed' if cfg['fix_dones'] else '')
        ax.set_title(title + ('  (own y-scale)' if cell == 'F' else ''), fontsize=7.2, pad=4)
        ax.text(0.03, 0.97, f"escaped {v['n_escaped']}/{v['n']} · plateau {v['n_plateau']}/{v['n']}",
                transform=ax.transAxes, ha='left', va='top', fontsize=6, color=INK2)
        ax.set_ylim(0, y_f if cell == 'F' else y_shared)
        ax.set_xlim(0, dv.BUDGET / 1000)
        ax.set_xticks([0, 200, 400, 600])
    for ax in axes[:, 0]:
        ax.set_ylabel('mean episode length (steps)')
    for ax in axes[1]:
        ax.set_xlabel('training step (thousands)')
    for ax in axes[0]:
        ax.tick_params(labelbottom=True)

    key = axes.flat[len(DR_CELLS)]
    key.axis('off')
    handles = [Line2D([], [], color=SERIES[0], lw=SEED_LW, alpha=0.45, label='seed (5 per cell)'),
               Line2D([], [], color=SERIES[0], lw=IQM_LW, label='IQM across seeds'),
               Patch(facecolor=WASH, edgecolor='none', label=f'plateau band [{lo_band}, {hi_band}]'),
               Line2D([], [], color=INK2, lw=0.7, ls=(0, (4, 2)), label=f'escape threshold ({esc})'),
               Line2D([], [], color=INK2, lw=0.7, ls=(0, (1, 1.5)),
                      label=f'geometry prediction ({geo:.1f})')]
    key.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.0, 1.02), handlelength=2.2,
               borderaxespad=0)
    key.text(0.0, 0.40, f"F has its own y-scale (0–{y_f:g});\nall other panels share 0–{y_shared:g}.",
             transform=key.transAxes, fontsize=6.3, color=INK, va='top', linespacing=1.4)
    key.text(0.0, 0.12, f"{dv.BIN // 1000}k-step bins by episode end\n(complete bins only).",
             transform=key.transAxes, fontsize=6, color=MUTED, va='top', linespacing=1.4)
    _header(fig, 'DeepRacer: binned mean episode length per cell', d['dr_gate_text'])
    return _save(fig, 'deepracer_curves', out)


def fig_deepracer_progress(inp, d, out) -> list[Path]:
    dr = d['dr']
    fig, ax = plt.subplots(figsize=(4.2, 2.9))
    fig.subplots_adjust(left=0.14, right=0.97, top=0.82, bottom=0.14)
    for i, cell in enumerate(DR_CELLS):
        v = dr[cell]['progress']
        _dots(ax, i + _offsets(len(v), 0.16), v, SERIES[0], alpha=0.85)
        m = dr[cell]['progress_iqm']
        ax.plot([i - 0.3, i + 0.3], [m, m], color=INK, lw=IQM_LW, solid_capstyle='butt', zorder=4)
    ax.set_xticks(range(len(DR_CELLS)), DR_CELLS)
    ax.set_xlim(-0.6, len(DR_CELLS) - 0.4)
    ax.set_ylim(0, 100)
    ax.set_ylabel('lap progress (%), final 10% of steps')
    ax.set_xlabel('cell')
    handles = [Line2D([], [], marker='o', ls='none', color=SERIES[0], markeredgecolor=SURFACE,
                      markersize=DOT, label='seed'),
               Line2D([], [], color=INK, lw=IQM_LW, label='IQM (5 seeds)')]
    ax.legend(handles=handles, loc='upper left', ncol=2, handlelength=1.6)
    _header(fig, 'DeepRacer: final-window lap progress per cell', d['dr_gate_text'])
    return _save(fig, 'deepracer_progress', out)


def fig_testbed_arms(inp, d, out) -> list[Path]:
    arms, gate = d['arms'], inp['gate']
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    fig.subplots_adjust(left=0.1, right=0.985, top=0.84, bottom=0.22)
    for i, a in enumerate(arms):
        v = a['values']
        _dots(ax, i - 0.12 + _offsets(len(v), 0.13), v, SERIES[0], alpha=0.55, size=3.2)
        _iqm_ci_mark(ax, i + 0.2, a['iqm'])
        if a['ceiling'] is not None:
            ax.plot([i - 0.34, i + 0.34], [a['ceiling']] * 2, color=INK, lw=1.0, ls=(0, (3, 1.5)), zorder=4)
        else:
            ax.text(i, 0.985, 'no class\nceiling', ha='center', va='top', fontsize=5.8, color=MUTED,
                    transform=ax.get_xaxis_transform())
    split = sum(a['exp'] == 'T2v8' for a in arms) - 0.5
    ax.axvline(split, color=GRID, lw=0.8, zorder=0)
    ax.text(split - 0.1, 1.0, 'T2: blind k=1 to k=4', ha='right', va='bottom', fontsize=6.3, color=INK2,
            transform=ax.get_xaxis_transform())
    ax.text(split + 0.1, 1.0, 'T3: k=1 alternatives (baseline T2 k=1)', ha='left', va='bottom', fontsize=6.3,
            color=INK2, transform=ax.get_xaxis_transform())
    ax.set_xticks(range(len(arms)), [a['label'] for a in arms])
    ax.set_xlim(-0.6, len(arms) - 0.4)
    ax.set_ylabel(TB_YLABEL)
    handles = [Line2D([], [], marker='o', ls='none', color=SERIES[0], alpha=0.55, markersize=3.2,
                      markeredgecolor=SURFACE, label='seed (20 per arm)'),
               Line2D([], [], marker='o', color=INK, lw=1.1, markersize=DOT + 0.8, markeredgecolor=SURFACE,
                      label='IQM, 95% bootstrap CI'),
               Line2D([], [], color=INK, lw=1.0, ls=(0, (3, 1.5)), label='dominated class ceiling')]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(0.985, 0.965), ncol=3, handlelength=2)
    by_i = gate['reference_check_by_inertia']
    note = (f"Inertia 0.96. Reference check failed (§0.6): the highest class ceiling is {by_i['0.96']:.3f} of "
            f"reference here and {gate['max_class_over_reference']:.3f} overall,\nso scores are a fraction of "
            f"reference, not of optimum.")
    if d['same_k4']:
        note += ' k=4 is T2v8/k4; T3v8 ordered k=4 has identical per-seed values.'
    _footnote(fig, note)
    _header(fig, 'Testbed: learned endpoint per arm')
    return _save(fig, 'testbed_arms', out)


def fig_testbed_t5(inp, d, out) -> list[Path]:
    t5 = d['t5']
    th = inp['protocol']['testbed']['analysis_thresholds']
    margin = inp['protocol']['testbed']['margin']
    xs = np.arange(len(T5_INERTIAS), dtype=float)      # the three registered levels, evenly spaced
    fig, (ax, gx) = plt.subplots(1, 2, figsize=(7.2, 3.4))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.72, bottom=0.17, wspace=0.3)
    off = 0.1
    for color, key, ceil_key, sgn in ((SERIES[0], 'k1', 'ceiling_k1', -1), (SERIES[1], 'k4', 'ceiling_k4', 1)):
        lx = xs + sgn * off
        ax.plot(lx, [t5[i][key][0] for i in T5_INERTIAS], color=color, lw=IQM_LW, zorder=3)
        for x, i in zip(lx, T5_INERTIAS):
            _iqm_ci_mark(ax, x, t5[i][key], color=color, cap=0.05, size=DOT, zorder=4)
        c = [t5[i][ceil_key] for i in T5_INERTIAS]
        ax.plot(lx, c, color=color, lw=0.8, ls=(0, (3, 1.5)), zorder=2)
        ax.plot(lx, c, 'D', color=SURFACE, markeredgecolor=color, markeredgewidth=1.1, markersize=4, zorder=4)
    ax.axhline(1.0, color=AXIS, lw=0.8, zorder=1)
    ax.text(1.0, 1.0, 'reference ', va='bottom', ha='right', fontsize=6, color=INK2,
            transform=ax.get_yaxis_transform())
    ax.set_xticks(xs, T5_INERTIAS)
    ax.set_xlim(-0.5, len(xs) - 0.5)
    ax.set_xlabel('inertia (registered levels)')
    ax.set_ylabel(TB_YLABEL)
    ax.set_title('Learned endpoints and dominated ceilings')

    gx.axhspan(-margin, margin, color=WASH, lw=0, zorder=0)
    gx.axhline(0, color=AXIS, lw=0.8, zorder=1)
    for y, txt in ((th['t5_present_gap'], f"present if ceiling gap ≥ {th['t5_present_gap']:g}"),
                   (th['t5_absent_gap'], f"absent if ceiling gap < {th['t5_absent_gap']:g}")):
        gx.axhline(y, color=INK2, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
        gx.text(0.01, y, ' ' + txt, ha='left', va='bottom', fontsize=5.8, color=INK2,
                transform=gx.get_yaxis_transform())
    for x, i in zip(xs, T5_INERTIAS):
        _iqm_ci_mark(gx, x - off, t5[i]['learned_gap'], cap=0.05, size=DOT, zorder=4)
        gx.plot([x + off], [t5[i]['ceiling_gap']], 'D', color=SURFACE, markeredgecolor=INK,
                markeredgewidth=1.1, markersize=4, zorder=4)
        gx.text(x, 1.0, f"{t5[i]['prediction']} · {t5[i]['label']}", ha='center', va='bottom', fontsize=6,
                color=INK2, transform=gx.get_xaxis_transform())
    gx.set_xticks(xs, T5_INERTIAS)
    gx.set_xlim(-0.5, len(xs) - 0.5)
    gx.set_xlabel('inertia (registered levels)')
    gx.set_ylabel('k=4 − k=1 (fraction of reference)')
    gx.set_title('Gap: learned vs ceiling', pad=13)
    gx.set_ylim(min(-margin * 1.6, gx.get_ylim()[0]), gx.get_ylim()[1])

    ci = dict(marker='o', markersize=DOT, markeredgecolor=SURFACE, lw=1.1)
    ceil = dict(lw=0.8, ls=(0, (3, 1.5)), marker='D', markersize=4, markerfacecolor=SURFACE)
    handles = [Line2D([], [], color=SERIES[0], label='k=1 learned (IQM, 95% CI)', **ci),
               Line2D([], [], color=SERIES[1], label='k=4 learned (IQM, 95% CI)', **ci),
               Line2D([], [], color=SERIES[0], label='k=1 dominated ceiling', **ceil),
               Line2D([], [], color=SERIES[1], label='k=4 dominated ceiling', **ceil),
               Line2D([], [], color=INK, label='learned k=4 − k=1 (IQM diff., 95% CI)', **ci),
               Line2D([], [], ls='none', marker='D', markersize=4, markerfacecolor=SURFACE,
                      markeredgecolor=INK, label='ceiling gap'),
               Patch(facecolor=WASH, edgecolor='none', label=f'±{margin:g} equivalence margin')]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.01, 0.915), ncol=4, handlelength=2.2,
               columnspacing=1.2)
    _header(fig, 'Testbed T5: frame-stacking effect vs inertia')
    _footnote(fig, 'Above the gap panel: registered prediction · clause label (testbed_verdicts.json). '
                   'Scores are a fraction of reference (reference check failed, §0.6).')
    return _save(fig, 'testbed_t5_dose_response', out)


def fig_benchmark_arms(inp, d, out) -> list[Path]:
    b = d['benchmarks']
    margin = inp['protocol']['benchmarks']['margin']
    envs = list(inp['protocol']['benchmarks']['envs'])
    fig, axes = plt.subplots(1, len(envs), figsize=(7.2, 3.1))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.8, bottom=0.22, wspace=0.32)
    for ax, env in zip(axes, envs):
        arms = b[env]['arms']
        ref = arms['full']['iqm'][0]
        ax.axhspan(ref - margin, ref + margin, color=WASH, lw=0, zorder=0)
        ax.axhline(ref, color=INK2, lw=0.7, ls=(0, (4, 2)), zorder=1)
        for i, (arm, _) in enumerate(BENCH_ARMS):
            v = arms[arm]['values']
            _dots(ax, i - 0.12 + _offsets(len(v), 0.12), v, SERIES[0], alpha=0.5, size=3.0)
            _iqm_ci_mark(ax, i + 0.2, arms[arm]['iqm'])
        ax.set_xticks(range(len(BENCH_ARMS)), [lab for _, lab in BENCH_ARMS], fontsize=5.8)
        ax.set_xlim(-0.6, len(BENCH_ARMS) - 0.4)
        ax.set_title(f"{env}  ({b[env]['label']})", fontsize=7.2)
    axes[0].set_ylabel('return / |IQM(full)|  (higher is better)')
    handles = [Line2D([], [], marker='o', ls='none', color=SERIES[0], alpha=0.5, markersize=3.0,
                      markeredgecolor=SURFACE, label='seed (10 per arm)'),
               Line2D([], [], marker='o', color=INK, lw=1.1, markersize=DOT + 0.8, markeredgecolor=SURFACE,
                      label='IQM, 95% bootstrap CI'),
               Line2D([], [], color=INK2, lw=0.7, ls=(0, (4, 2)), label='full arm (reference level)'),
               Patch(facecolor=WASH, edgecolor='none', label=f'±{margin:g} margin')]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(0.985, 0.955), ncol=4, handlelength=2)
    _header(fig, 'Benchmarks: normalised final-window return per arm')
    _footnote(fig, 'Normalised by |IQM(full)| per environment (Acrobot returns are negative, so full sits at −1). '
                   'k=1 to k=4: masked observation, k frames; rep./shuf.: repeated/shuffled k=4.\n'
                   'Title label: registered prediction verdict (benchmark_verdicts.json).')
    return _save(fig, 'benchmark_arms', out)


def _config_label(cid: str) -> str:
    s, sp, r = cid.split('_')
    return f"σ{s.removeprefix('sigma')} s{sp.removeprefix('spacing')} r{r.removeprefix('rays')}"


def fig_ceiling_search(inp, d, out) -> list[Path]:
    rows, gate = inp['search'], inp['gate']
    thresholds = inp['protocol']['testbed']['ceiling_gate_thresholds']
    adopted = gate['gate_row']['config_id']
    ids = [r['config_id'] for r in rows]
    xa = ids.index(adopted)
    x = np.arange(len(rows))
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.84, bottom=0.17, wspace=0.22, hspace=0.3)
    for ax, (cls, title, tkey, tfmt) in zip(axes.flat, CEILING_PANELS):
        raw = np.array([float(r[f'{cls}_raw']) for r in rows])
        dom = np.array([float(r[f'{cls}_dominated']) for r in rows])
        ax.axvspan(xa - 0.45, xa + 0.45, color=WASH, lw=0, zorder=0)
        for xi, a, b_ in zip(x, raw, dom):
            if not np.isclose(a, b_):
                ax.plot([xi, xi], [a, b_], color=SERIES[0], lw=0.8, zorder=2)
        ax.plot(x, raw, 'o', color=SURFACE, markeredgecolor=SERIES[0], markeredgewidth=1.0, markersize=DOT,
                zorder=3, linestyle='none')
        _dots(ax, x, dom, SERIES[0], size=DOT - 1.2, zorder=4)
        if tkey:
            t = thresholds[tkey]
            ax.axhline(t, color=INK, lw=0.8, ls=(0, (4, 2)), zorder=1)
            ax.text(1.0, t, tfmt.format(t) + ' ', ha='right', va='bottom', fontsize=6, color=INK,
                    transform=ax.get_yaxis_transform())
        ax.set_title(title)
        ax.text(xa, 1.0, 'adopted', ha='center', va='bottom', fontsize=6, color=INK2,
                transform=ax.get_xaxis_transform())
    for ax in axes[1]:
        ax.set_xticks(x, [_config_label(c) for c in ids], rotation=55, ha='right', rotation_mode='anchor',
                      fontsize=5.8)
    for ax in axes[:, 0]:
        ax.set_ylabel('ceiling (fraction of reference)')
    handles = [Line2D([], [], marker='o', ls='none', color=SURFACE, markeredgecolor=SERIES[0], markersize=DOT,
                      label='raw ceiling'),
               Line2D([], [], marker='o', ls='none', color=SERIES[0], markeredgecolor=SURFACE,
                      markersize=DOT - 1.2, label='dominated ceiling'),
               Line2D([], [], color=INK, lw=0.8, ls=(0, (4, 2)), label='gate threshold'),
               Patch(facecolor=WASH, edgecolor='none', label=f'adopted: {_config_label(adopted)}')]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(0.985, 0.955), ncol=4, handlelength=1.8)
    _header(fig, 'Testbed ceiling search: 12 configurations, inertia 0.96')
    _footnote(fig, 'σ: speed-noise sigma, s: mean corner spacing, r: rays. Dominated = max over same σ, s '
                   'and fewer rays (nested-observation dominance, §0.6). Gates use dominated ceilings.')
    return _save(fig, 'ceiling_search', out)


# ----------------------------------------------------------------- tables

def _fmt(x, sig: int = 6) -> str:
    if x is None or x == '':
        return ''
    if isinstance(x, (bool, np.bool_)):
        return 'yes' if x else 'no'
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        return f'{float(x):.{sig}g}'
    return str(x)


_TEX = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#', '_': r'\_',
        '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}',
        '<': r'$<$', '>': r'$>$', '±': r'$\pm$', '≥': r'$\geq$', '≤': r'$\leq$', '−': r'$-$',
        'σ': r'$\sigma$', '\n': ' '}


def _tex(s) -> str:
    return ''.join(_TEX.get(ch, ch) for ch in str(s))


def _write_table(name: str, header: list, rows: list, tex_rows: list, caption: str, align: str,
                 out: Path, group_col: int | None = None) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    csv_path, tex_path = out / f'{name}.csv', out / f'{name}.tex'
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)
    lines = ['% Generated by analysis/figures.py -- do not edit by hand.',
             r'\begin{table}[t]', r'\centering', r'\small',
             rf'\caption{{{_tex(caption)}}}', rf'\label{{tab:{name}}}',
             rf'\begin{{tabular}}{{{align}}}', r'\toprule',
             ' & '.join(_tex(h) for h in header) + r' \\', r'\midrule']
    prev = None
    for r in tex_rows:
        if group_col is not None and prev is not None and r[group_col] != prev:
            lines.append(r'\addlinespace')
        prev = r[group_col] if group_col is not None else None
        lines.append(' & '.join(_tex(c) for c in r) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    tex_path.write_text('\n'.join(lines), encoding='utf-8')
    return [csv_path, tex_path]


def _interval_note(c: dict) -> str:
    if 'level' in c and 'lo' in c:
        return f"{100 * c['level']:.4g}% one-sided, Holm step {c['step'] + 1}, p = {c['p']:.3g}"
    if 'ci' in c and 'lo' in c:
        return f"{100 * c['ci']:.4g}% two-sided"
    if 'slope' in c:
        return '95% bootstrap percentile'
    return ''


def _clause_rows(c: dict) -> list[tuple]:
    """(clause suffix, label, estimate, lo, hi, margin, interval note) for one clause."""
    if c.get('test') == 'between':
        return [(f': {side} side', c[k]['label'], c[k].get('diff'), c[k].get('lo'), c[k].get('hi'), None,
                 _interval_note(c[k])) for side, k in (('lower', 'lo_side'), ('upper', 'hi_side'))]
    if 'slope' in c:
        return [('', c['label'], c['slope'], c['lo'], c['hi'], None, _interval_note(c))]
    if 'n_escaped' in c:
        return [('', c['label'], f"{c['n_escaped']}/{c['n']} escaped", None, None, None, 'cell rule')]
    if 'diff' in c:
        return [('', c['label'], c['diff'], c['lo'], c['hi'], c.get('margin'), _interval_note(c))]
    return [('', c['label'], None, None, None, None, c.get('reason', ''))]


def table_verdicts(inp, d, out) -> list[Path]:
    preds = []
    for e, v in inp['tb_verdicts'].items():
        preds.append(('testbed', e.removesuffix('v8'), v['label'], v.get('clauses', {})))
    for env, v in inp['bench_verdicts'].items():
        preds.append(('benchmarks', env, v['label'], v['clauses']))
    for h, v in inp['dr_verdicts']['hypotheses'].items():
        preds.append(('deepracer', h, v['label'], v['clauses']))
    header = ['tier', 'prediction', 'prediction label', 'clause', 'clause label', 'estimate', 'lo', 'hi',
              'margin', 'interval']
    rows, tex_rows = [], []
    for tier, pred, plabel, clauses in preds:
        for name, c in clauses.items():
            for suffix, label, est, lo, hi, margin, note in _clause_rows(c):
                base = [tier, pred, plabel, name + suffix, label]
                rows.append(base + [_fmt(est), _fmt(lo), _fmt(hi), _fmt(margin), note])
                tex_rows.append(base + [_fmt(est, 4), _fmt(lo, 4), _fmt(hi, 4), _fmt(margin, 3), note])
    g = inp['dr_verdicts']['geometry']
    tol = inp['geometry']['tolerance']
    base = ['deepracer', 'geometry', g['label'], f'C IQM endpoint within ±{tol:.0%} of prediction', g['label']]
    note = f"predicted {g['predicted_steps']:.4g} steps"
    rows.append(base + [_fmt(g['observed_c_iqm']), '', '', '', note])
    tex_rows.append(base + [_fmt(g['observed_c_iqm'], 4), '', '', '', note])
    caption = ('Pre-registered verdicts: every clause with its label, estimate and interval, from '
               'results/{testbed,benchmark,deepracer}_verdicts.json. Testbed estimates are fractions of '
               f"reference; DeepRacer clauses are {d['dr_gate_text']}.")
    return _write_table('verdicts', header, rows, tex_rows, caption, 'lllllrrrrl', out, group_col=1)


def table_deepracer_cells(inp, d, out) -> list[Path]:
    cfg = inp['protocol']['deepracer']['cells']
    header = ['cell', 'reward', 'frames', 'stack mode', 'dones fixed', 'n', 'n escaped', 'n plateau',
              'IQM endpoint (steps)', 'IQM lap progress (%)']
    rows, tex_rows = [], []
    for cell in DR_CELLS:
        c, v = cfg[cell], d['dr'][cell]
        base = [cell, c['reward'], c['num_frames'], c['stack_mode'] if c['num_frames'] > 1 else '',
                bool(c['fix_dones']), v['n'], v['n_escaped'], v['n_plateau']]
        rows.append([_fmt(x) for x in base] + [_fmt(v['endpoint_iqm']), _fmt(v['progress_iqm'])])
        tex_rows.append([_fmt(x) for x in base] + [f"{v['endpoint_iqm']:.1f}", f"{v['progress_iqm']:.1f}"])
    caption = (f"DeepRacer cells, {d['dr_gate_text']}. Endpoint and lap progress: per-seed means over "
               f"episodes ending in the final {dv.ENDPOINT_FRACTION:.0%} of {dv.BUDGET:,} steps, IQM over seeds.")
    return _write_table('deepracer_cells', header, rows, tex_rows, caption, 'lllllrrrrr', out)


def table_testbed_ceilings(inp, d, out) -> list[Path]:
    gate = inp['gate']
    by_cls = {a['cls']: a for a in d['arms'] if a['cls']}
    header = ['inertia', 'class', 'learned arm', 'raw ceiling', 'dominated ceiling', 'R2',
              'learned IQM', 'learned lo', 'learned hi']
    rows = []
    for cls in ('blind_k1', 'ordered_k2', 'ordered_k3', 'ordered_k4', 'repeated_k4', 'shuffled_k4', 'sighted_k1'):
        a = by_cls[cls]
        m, lo, hi = a['iqm']
        rows.append(['0.96', cls, f"{a['exp']}/{a['cell']}", gate['raw_ceilings'][cls], gate['ceilings'][cls],
                     gate['r2'].get(cls), m, lo, hi])
    for i in ('0.0', '0.75'):
        for cls, key in (('blind_k1', 'k1'), ('ordered_k4', 'k4')):
            m, lo, hi = d['t5'][i][key]
            rows.append([i, cls, f'T5v8/inertia{i}_{key}', gate['raw_t5_ceilings'][i][cls],
                         gate['t5_ceilings'][i][cls], None, m, lo, hi])
    csv_rows = [[_fmt(x) for x in r] for r in rows]
    tex_rows = [[_fmt(x, 3) if isinstance(x, float) else _fmt(x) for x in r] for r in rows]
    ref = ', '.join(f'{k}: {v:.3f}' for k, v in gate['reference_check_by_inertia'].items())
    caption = ('Testbed ceilings (fraction of reference) at the adopted configuration '
               f"{gate['gate_row']['config_id']}, raw and dominated (§0.6), with the learned IQM and its 95% "
               f"bootstrap CI. Reference check failed; highest class ceiling by inertia: {ref}.")
    return _write_table('testbed_ceilings', header, csv_rows, tex_rows, caption, 'lllrrrrrr', out, group_col=0)


# ----------------------------------------------------------------- driver

def run(out_root: Path | None = None, figures: bool = True, tables: bool = True) -> list[Path]:
    out_root = Path(out_root) if out_root is not None else Path(OUT_ROOT)
    inp = load_inputs()
    d = derive(inp)
    written: list[Path] = []
    if tables:
        t = out_root / 'tables'
        for fn in (table_verdicts, table_deepracer_cells, table_testbed_ceilings):
            written += fn(inp, d, t)
    if figures:
        f = out_root / 'figures'
        with plt.rc_context(RC):
            for fn in (fig_deepracer_curves, fig_deepracer_progress, fig_testbed_arms, fig_testbed_t5,
                       fig_benchmark_arms, fig_ceiling_search):
                written += fn(inp, d, f)
    return written


def main(argv=None) -> int:
    for p in run():
        print(p.relative_to(REPO) if p.is_relative_to(REPO) else p)
    return 0


if __name__ == '__main__':
    sys.exit(main())
