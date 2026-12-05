"""
The two runs that started the study: the one that got stuck and the one that recovered.

Both are time-trial training on reInvent2019_wide with seed 42. Their logs were extracted to
plain CSV files in deepracer/sweeps/first-runs/: `stuck_run.csv` (old reward, one frame, 300K
steps) and `recovered_run.csv` (new reward, four frames, logged to 560K of 700K steps). Each
has the columns tag, step and value, taken from the run's TensorBoard log without rounding or
filtering. This script prints episode length and lap progress through training for each, and
what the comparison can and cannot say.

    python analysis/phase1_plateau_telemetry.py

The two runs differ in four ways at once: reward, number of frames, learning rate with
entropy bonus, and training length. They are one run each. So this is a description of what
happened, not evidence for any one cause.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

FIRST_RUNS = Path(__file__).resolve().parent.parent / 'deepracer' / 'sweeps' / 'first-runs'
RUNS = {'stuck_run': 'old reward, 1 frame', 'recovered_run': 'new reward, 4 frames'}
WINDOW = 60_000
TAGS = ('charts/episodic_length', 'charts/progress')


def load(name: str, root: Path = FIRST_RUNS) -> dict:
    """{'settings': {...}, tag: (steps, values)} for one extracted run."""
    series: dict[str, tuple[list, list]] = {}
    with open(root / f'{name}.csv', newline='') as f:
        for row in csv.DictReader(f):
            steps, values = series.setdefault(row['tag'], ([], []))
            steps.append(int(row['step'])); values.append(float(row['value']))
    out = {tag: (np.array(s), np.array(v)) for tag, (s, v) in series.items()}
    out['settings'] = json.loads((root / f'{name}_settings.json').read_text())['settings']
    return out


def windows(run: dict, tag: str, width: int = WINDOW) -> list[tuple[int, float]]:
    """(window start, mean value) for each full or partial window of `width` steps."""
    steps, values = run[tag]
    return [(lo, float(values[(steps >= lo) & (steps < lo + width)].mean()))
            for lo in range(0, int(steps.max()) + 1, width)
            if ((steps >= lo) & (steps < lo + width)).any()]


def summary(run: dict) -> dict:
    steps, length = run['charts/episodic_length']
    _, progress = run['charts/progress']
    tenth = max(len(length) // 10, 1)
    return dict(episodes=len(length), last_step=int(steps.max()),
                length_first=float(length[:tenth].mean()), length_last=float(length[-tenth:].mean()),
                progress_last=float(progress[-tenth:].mean()))


def main() -> None:
    print(__doc__)
    runs = {name: load(name) for name in RUNS}
    for name, label in RUNS.items():
        r, s = runs[name], summary(runs[name])
        st = r['settings']
        print(f"\n{name} ({label}; learning rate {st['learning_rate']}, entropy bonus {st['ent_coef']}, "
              f"budget {int(st['total_timesteps']):,} steps; log ends at {s['last_step']:,})")
        print(f"  {'steps':>12}  {'episode length':>15}  {'lap progress':>13}")
        prog = dict(windows(r, 'charts/progress'))
        for lo, length in windows(r, 'charts/episodic_length'):
            print(f"  {lo // 1000:>5}K-{(lo + WINDOW) // 1000:>4}K  {length:>15.1f}  {prog[lo]:>12.1f}%")
    stuck, rec = summary(runs['stuck_run']), runs['recovered_run']
    at_300k = [v for lo, v in windows(rec, 'charts/episodic_length') if lo + WINDOW <= 300_000][-1]
    took_off = next((lo for lo, v in windows(rec, 'charts/episodic_length') if v > 50), None)
    print(f"""
What this shows
  The stuck run stays at {stuck['length_first']:.0f} to {stuck['length_last']:.0f} steps per episode for its whole 300K steps
  and ends at {stuck['progress_last']:.1f}% of a lap.
  The recovered run is at {at_300k:.0f} steps per episode by 300K and first averages over 50 in the
  window starting at {took_off // 1000}K. That is after the point where the stuck run stopped.

What it does not show
  It does not rule out training length: the recovered run only took off after 300K.
  It does not rule out the training settings: the two runs used different ones.
  It is one run against one run with the same seed.
""")


if __name__ == '__main__':
    main()
