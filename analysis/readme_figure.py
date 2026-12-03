"""The one figure the README leads with: lap completed during training, with the
episode-boundary bug and with it fixed.

It draws two of the seven DeepRacer cells, C (the original trainer) and F (the
same configuration with the bug fixed), from the per-bin table that
`python -m analysis.exploratory_dones e1` writes. It computes nothing new: each
thin line is one run's mean lap progress per 30K-step bin, and each thick line
is the plain average of the five runs in that bin.

    python -m analysis.readme_figure
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from analysis.figures import AXIS, GRID, INK, INK2, RC, SERIES, SURFACE  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
BINS = REPO / 'results' / 'exploratory' / 'dones' / 'e1_bins.csv'
OUT = REPO / 'docs' / 'figures' / 'bug_vs_fix.png'

# cell -> (label, colour); F first so the fixed trainer takes categorical slot 1
CELLS = {'F': ('bug fixed', SERIES[0]), 'C': ('original trainer\n(with the bug)', SERIES[1])}


def load(path: Path = BINS) -> dict:
    """{cell: {seed: [(bin midpoint in thousands of steps, mean lap progress %), ...]}}"""
    lines = [ln for ln in path.read_text(encoding='utf-8').splitlines() if not ln.startswith('#')]
    out: dict = {cell: defaultdict(list) for cell in CELLS}
    for row in csv.DictReader(lines):
        if row['cell'] in CELLS:
            mid = (float(row['bin_start']) + float(row['bin_end'])) / 2000.0
            out[row['cell']][int(row['seed'])].append((mid, float(row['mean_progress'])))
    return {cell: {seed: sorted(pts) for seed, pts in seeds.items()} for cell, seeds in out.items()}


def average(seeds: dict) -> list:
    """Plain mean across runs at each bin that every run has."""
    by_bin = defaultdict(list)
    for pts in seeds.values():
        for x, y in pts:
            by_bin[x].append(y)
    return [(x, sum(ys) / len(ys)) for x, ys in sorted(by_bin.items()) if len(ys) == len(seeds)]


def draw(data: dict, out: Path = OUT) -> Path:
    with plt.rc_context({**RC, 'font.size': 10}):
        fig, ax = plt.subplots(figsize=(7.6, 3.9), facecolor=SURFACE)
        fig.subplots_adjust(left=0.085, right=0.76, top=0.80, bottom=0.15)
        for cell, (label, colour) in CELLS.items():
            for pts in data[cell].values():
                ax.plot(*zip(*pts), color=colour, lw=0.8, alpha=0.4, solid_capstyle='round')
            mean = average(data[cell])
            ax.plot(*zip(*mean), color=colour, lw=2.2, solid_capstyle='round')
            x_end, y_end = mean[-1]
            ax.plot([x_end], [y_end], 'o', ms=6, color=colour, mec=SURFACE, mew=1.2, zorder=4)
            ax.annotate(label, (x_end, y_end), xytext=(10, 0), textcoords='offset points',
                        va='center', ha='left', color=INK, fontsize=9.5, linespacing=1.35,
                        annotation_clip=False)
        ax.set_xlim(0, 700)
        ax.set_ylim(0, 100)
        ax.set_yticks(range(0, 101, 25), [f'{v}%' for v in range(0, 101, 25)])
        ax.set_xticks(range(0, 701, 100))
        ax.set_xlabel('training steps (thousands)', color=INK2)
        ax.grid(axis='y', color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color(AXIS)
        ax.tick_params(colors=INK2, length=0)
        fig.text(0.012, 0.955, 'How much of a lap the car completes, during training',
                 ha='left', va='top', fontsize=12, fontweight='semibold', color=INK)
        fig.text(0.012, 0.885, 'Same reward, network and settings. The only difference is the '
                 'one-line fix. Thin lines are the 5 runs, thick lines their average.',
                 ha='left', va='top', fontsize=8.6, color=INK2)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200, facecolor=SURFACE,
                    metadata={'Software': None})
        plt.close(fig)
    return out


def main(argv=None) -> int:
    print(draw(load()).relative_to(REPO))
    return 0


if __name__ == '__main__':
    sys.exit(main())
