"""
DeepRacer power statement (Revision 8 spec §6): the smallest IQM endpoint
difference that 5-vs-5 seeds detect with 80% power under the study's own
superiority rule (bootstrap CI of the IQM difference above 0).

Between-seed variance cannot be estimated from the single archived v1 seed,
so the seed SD is bracketed at 1x, 3x and 10x the within-seed noise of the
archived run's final-window mean. A non-significant comparison is read
against these numbers.

    python analysis/deepracer_power.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from analysis import stats

REPO = Path(__file__).resolve().parents[1]
V1_RUN = 'deepracer-v0__time_trial_wide__42__1776824375'


def archived_window_sd(lengths, n_boot: int = 2000, rng=None) -> float:
    rng = rng if rng is not None else np.random.default_rng(0)
    x = np.asarray(lengths, float)
    return float(np.std([rng.choice(x, x.size).mean() for _ in range(n_boot)], ddof=1))


def min_detectable_difference(seed_sd: float, n: int = 5, power: float = 0.8, rng=None,
                              sims: int = 400, grid=None) -> float:
    rng = rng if rng is not None else np.random.default_rng(0)
    grid = grid if grid is not None else np.linspace(0.25, 6.0, 24) * seed_sd
    for delta in grid:
        hits = 0
        for _ in range(sims):
            x = rng.normal(delta, seed_sd, n); y = rng.normal(0.0, seed_sd, n)
            lo = stats.iqm_diff_ci(x, y, n_boot=500, rng=rng)[1]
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
    out = dict(source=V1_RUN, window_episodes=int(window.size), window_mean=float(window.mean()),
               within_seed_sd_of_window_mean=sd0,
               mde_steps={f'x{k}': min_detectable_difference(k * sd0) for k in (1, 3, 10)},
               note='between-seed variance is not identifiable from one archived seed; bracketed at 1x/3x/10x')
    (REPO / 'results').mkdir(exist_ok=True)
    (REPO / 'results' / 'deepracer_power.json').write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == '__main__':
    main()
