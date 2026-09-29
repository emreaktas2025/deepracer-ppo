"""
DeepRacer power statement (Revision 8 spec §6): the smallest IQM endpoint
difference that 5-vs-5 seeds detect at the strictest step of the study's own
Holm family (one-sided alpha = 0.05 / 5 = 0.01, i.e. a 98%-CI lower bound above
0), with at least 80% power.

Between-seed variance cannot be estimated from the single archived v1 seed,
so the seed SD is bracketed at 1x, 3x and 10x the within-seed noise of the
archived run's final-window mean. A non-significant comparison is read
against these numbers.

    python -m analysis.deepracer_power
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis import stats

REPO = Path(__file__).resolve().parents[1]
V1_RUN = 'deepracer-v0__time_trial_wide__42__1776824375'

FAMILY_SIZE = 5             # analysis.deepracer_verdicts.FAMILY: A, D, E, B, F vs C
ALPHA = 0.05
HOLM_ALPHA = ALPHA / FAMILY_SIZE           # 0.01: the strictest (smallest-p) Holm step
CI = 1.0 - 2.0 * HOLM_ALPHA                # 0.98: two-sided percentile CI whose lower
                                            # bound is the one-sided HOLM_ALPHA quantile
N_BOOT = 500
GRID_LO, GRID_HI, GRID_N = 0.25, 6.0, 24
GRID_STEP = (GRID_HI - GRID_LO) / (GRID_N - 1)     # grid resolution, in units of seed_sd


def archived_window_sd(lengths, n_boot: int = 2000, rng=None) -> float:
    rng = rng if rng is not None else np.random.default_rng(0)
    x = np.asarray(lengths, float)
    return float(np.std([rng.choice(x, x.size).mean() for _ in range(n_boot)], ddof=1))


def min_detectable_difference(seed_sd: float, n: int = 5, power: float = 0.8, rng=None,
                              sims: int = 400, grid=None, ci: float = CI,
                              n_boot: int = N_BOOT) -> float:
    rng = rng if rng is not None else np.random.default_rng(0)
    grid = grid if grid is not None else np.linspace(GRID_LO, GRID_HI, GRID_N) * seed_sd
    for delta in grid:
        hits = 0
        for _ in range(sims):
            x = rng.normal(delta, seed_sd, n); y = rng.normal(0.0, seed_sd, n)
            lo = stats.iqm_diff_ci(x, y, n_boot=n_boot, ci=ci, rng=rng)[1]
            hits += lo > 0
        if hits / sims >= power:
            return float(delta)
    return float('inf')


def main() -> None:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea = EventAccumulator(str(REPO / 'deepracer' / 'runs' / V1_RUN), size_guidance={'scalars': 0})
    ea.Reload()
    ev = ea.Scalars('charts/episodic_length')
    steps = np.array([e.step for e in ev]); lengths = np.array([e.value for e in ev])
    window = lengths[steps >= 0.9 * steps.max()]
    sd0 = archived_window_sd(window)
    n, power, sims = 5, 0.8, 400
    out = dict(source=V1_RUN, window_episodes=int(window.size), window_mean=float(window.mean()),
               within_seed_sd_of_window_mean=sd0,
               mde_steps={f'x{k}': min_detectable_difference(k * sd0, n=n, power=power, sims=sims)
                          for k in (1, 3, 10)},
               ci=CI, n=n, power=power, sims=sims, n_boot=N_BOOT, grid_step=GRID_STEP,
               note='between-seed variance is not identifiable from one archived seed, so the seed SD is '
                    'bracketed at 1x/3x/10x of the archived within-seed noise; the MDE is computed at the '
                    'strictest Holm step (one-sided alpha=0.01) for the 5-member family, so a non-significant '
                    'comparison at any Holm step is read against these bracketed values')
    (REPO / 'results').mkdir(exist_ok=True)
    (REPO / 'results' / 'deepracer_power.json').write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == '__main__':
    main()
