"""
Phase 1 — What does the training telemetry say about the 6% plateau?

Phase 0 ruled out reward misspecification. This script reads the archived
TensorBoard runs for the v1 and v2 Time-Trial training on reInvent2019_wide
(same track, same seed 42) and compares them.

The headline is `episodic_length`: under v1 it sits at ~34 steps for the entire
300k-step run and never grows. The car drives off the track after ~34 steps,
every episode, forever. Under v2 it climbs from 34 to 113.

Requires the tensorboard package. The original project venv has it:

    <repo>/deepracer/.venv/bin/python analysis/phase1_plateau_telemetry.py

Run directories are under deepracer/runs/ and are gitignored (12M), so this
script only runs where those artifacts exist locally.
"""

import os
import sys

import numpy as np

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
except ImportError:
    sys.exit("tensorboard not installed — see the module docstring for the venv to use.")

RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "deepracer", "runs")

# Same track (reInvent2019_wide), same seed (42). Only the config differs.
V1 = "deepracer-v0__time_trial_wide__42__1776824375"
V2 = "deepracer-v0__time_trial_wide__42__1777429506"

TAGS = [
    "charts/progress",
    "charts/episodic_length",
    "charts/episodic_return",
    "losses/entropy",
    "losses/value_loss",
    "losses/approx_kl",
    "losses/clip_frac",
]


def load(run):
    path = os.path.join(RUNS, run)
    if not os.path.isdir(path):
        sys.exit(f"run directory not found: {path}")
    ea = EventAccumulator(path)
    ea.Reload()
    available = ea.Tags()["scalars"]
    out = {}
    for t in TAGS:
        if t in available:
            s = ea.Scalars(t)
            out[t] = (np.array([x.step for x in s]),
                      np.array([x.value for x in s]))
    return out


def table(label, run):
    d = load(run)
    steps = d["charts/progress"][0]
    top = steps.max()
    print(f"\n{'=' * 92}")
    print(f"  {label}  —  {run}   (max step {top:,})")
    print(f"{'=' * 92}")
    header = f"  {'step range':>19}"
    for t in TAGS:
        header += f"{t.split('/')[1][:11]:>13}"
    print(header)
    for i in range(10):
        lo, hi = i / 10, (i + 1) / 10
        row = f"  {int(lo * top):>8,}-{int(hi * top):>9,}"
        for t in TAGS:
            if t not in d:
                row += f"{'-':>13}"
                continue
            st, v = d[t]
            m = (st >= lo * top) & (st < hi * top)
            row += f"{v[m].mean():>13.3f}" if m.sum() else f"{'-':>13}"
        print(row)
    return d


def main():
    print(__doc__)
    d1 = table("v1  (single frame, ratio reward, lr 1.5e-4, ent 0.02)", V1)
    d2 = table("v2  (4-frame stack, absolute reward, lr 1.0e-4, ent 0.015)", V2)

    len1 = d1["charts/episodic_length"][1]
    len2 = d2["charts/episodic_length"][1]
    prog1 = d1["charts/progress"][1]
    prog2 = d2["charts/progress"][1]
    st2 = d2["charts/progress"][0]

    # When does v2 first beat v1's final performance, and at what step?
    v1_asymptote = prog1[int(0.8 * len(prog1)):].mean()
    window = 200
    smooth2 = np.convolve(prog2, np.ones(window) / window, mode="valid")
    idx = np.argmax(smooth2 > v1_asymptote)
    crossover = st2[idx + window - 1] if smooth2.max() > v1_asymptote else None

    print(f"\n{'=' * 92}")
    print("  FINDINGS")
    print(f"{'=' * 92}")
    print(f"""
  Episode length  v1: {len1[:len(len1)//10].mean():5.1f} -> {len1[-len(len1)//10:].mean():5.1f} steps  (flat across 300k steps)
                  v2: {len2[:len(len2)//10].mean():5.1f} -> {len2[-len(len2)//10:].mean():5.1f} steps

  Progress        v1: {prog1[:len(prog1)//10].mean():5.1f}% -> {v1_asymptote:5.1f}%
                  v2: {prog2[:len(prog2)//10].mean():5.1f}% -> {prog2[-len(prog2)//10:].mean():5.1f}%

  v2 passes v1's asymptote at step {crossover:,} -- inside v1's own 300k budget.
  => TRAINING BUDGET IS RULED OUT as the cause of the plateau.

  v1 ran with a HIGHER learning rate (1.5e-4 vs 1.0e-4) and a HIGHER entropy
  bonus (0.02 vs 0.015) than v2, yet reached LOWER entropy and stopped
  improving. v1 was not starved of exploration or step size by its
  hyperparameters; it converged.

  v1 approx_kl and clip_frac decay to 0.000. Combined with anneal_lr=true, the
  policy stops changing entirely in the last third of training. This explains
  why v1 never escaped, but not why it plateaued -- progress was already flat
  from ~120k, long before the policy froze.
""")


if __name__ == "__main__":
    main()
