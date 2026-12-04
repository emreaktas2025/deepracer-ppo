"""
Phase 2 — Ablation verdict, against the pre-declared criteria.

Written and committed BEFORE any ablation cell ran (2026-08-29), so the
criteria cannot drift after seeing data. Source of truth:
docs/specs/2026-08-29-plateau-ablation-design.md.

Cells (reInvent2019_wide, seed 42, v2 lr/ent everywhere):
    C  v1 ratio reward, 1 frame   — control, must reproduce the plateau
    A  v1 ratio reward, 4 frames  — isolates frame stacking
    B  v2 reward,       1 frame   — isolates the reward changes

Criteria (episodic_length, 30K-step bins):
    plateau reproduced (C): every bin mean in [28, 42] AND
                            last bin - first bin < 5
    escape primary (A/B):   two consecutive bins with mean > 50
    escape secondary:       last bin - first bin > 15
    no-escape:              neither, at >= 250K steps observed

Needs tensorboard, and the TensorBoard logs of those five runs under deepracer/runs/. Those
logs are not in this repository, so this script is kept as the record of the criteria.
"""

import glob
import os
import sys

import numpy as np

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
except ImportError:
    sys.exit("tensorboard not installed (pip install tensorboard).")

RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "deepracer", "runs")
BIN = 30_000
CELLS = {
    "C": "control: v1 reward, 1 frame",
    "A": "v1 reward, 4 frames",
    "B": "v2 reward, 1 frame",
}


def load_cell(cell):
    pat = os.path.join(RUNS, f"deepracer-v0__ablation_{cell}__*")
    dirs = sorted(glob.glob(pat))
    if not dirs:
        return None
    if len(dirs) > 1:
        sys.exit(
            f"cell {cell}: {len(dirs)} run dirs match {pat}.\n"
            "Resume appends to one dir, so multiples mean stray runs (smoke "
            "leftovers?). Remove the strays before judging."
        )
    ea = EventAccumulator(dirs[0])
    ea.Reload()
    out = {}
    for tag in ("charts/episodic_length", "charts/progress"):
        s = ea.Scalars(tag)
        out[tag] = (np.array([x.step for x in s]), np.array([x.value for x in s]))
    return out


def bin_means(steps, vals, width=BIN):
    top = steps.max()
    means = []
    for lo in range(0, int(top) + 1, width):
        m = (steps >= lo) & (steps < lo + width)
        if m.sum() >= 5:                      # ignore slivers
            means.append(vals[m].mean())
    return np.array(means)


def judge(cell, data):
    steps, length = data["charts/episodic_length"]
    _, prog = data["charts/progress"]
    b = bin_means(steps, length)
    top = int(steps.max()) if len(steps) else 0
    if len(b) == 0:
        print(f"\n  cell {cell}  ({CELLS[cell]})  — {top:,} steps")
        print("    VERDICT: INCOMPLETE (not enough data to form a single bin)")
        return "INCOMPLETE"
    first, last = b[0], b[-1]

    plateau = bool(np.all((b >= 28) & (b <= 42)) and (last - first) < 5)
    primary = bool(np.any([(b[i] > 50 and b[i + 1] > 50) for i in range(len(b) - 1)]))
    secondary = bool((last - first) > 15)

    if cell == "C":
        verdict = "PLATEAU REPRODUCED" if plateau else (
            "ESCAPED (control invalid!)" if (primary or secondary)
            else "AMBIGUOUS — matches neither criterion")
    else:
        if primary:
            verdict = "ESCAPE (primary: two consecutive bins > 50)"
        elif secondary:
            verdict = "ESCAPE (secondary: trend +%.0f steps)" % (last - first)
        elif top >= 250_000:
            verdict = "NO ESCAPE"
        else:
            verdict = f"INCOMPLETE ({top:,} steps — needs >= 250K for a no-escape call)"

    print(f"\n  cell {cell}  ({CELLS[cell]})  — {top:,} steps")
    print(f"    episodic_length bins: {np.array2string(b, precision=1)}")
    print(f"    first->last: {first:.1f} -> {last:.1f}   "
          f"final-bin progress: {bin_means(steps, prog)[-1]:.1f}%")
    print(f"    VERDICT: {verdict}")
    return verdict


def main():
    print(__doc__)
    verdicts = {}
    for cell in ("C", "A", "B"):
        data = load_cell(cell)
        if data is None:
            print(f"\n  cell {cell}: no run found — not yet executed")
            continue
        verdicts[cell] = judge(cell, data)

    print(f"\n{'=' * 76}\n  INTERPRETATION (pre-declared mapping)\n{'=' * 76}")
    if "C" in verdicts and "REPRODUCED" not in verdicts["C"]:
        print("""
  Control failed to reproduce the plateau: A and B are NOT interpretable as
  planned. The partial-observability hypothesis fails at the first hurdle;
  investigate what differs from the archived v1 run before proceeding.""")
        return
    a, bv = verdicts.get("A", ""), verdicts.get("B", "")
    if a.startswith("ESCAPE") and bv.startswith("NO"):
        print("\n  A escaped, B did not -> FRAME STACKING caused the recovery;"
              "\n  the report's reward attribution is wrong.")
    elif bv.startswith("ESCAPE") and a.startswith("NO"):
        print("\n  B escaped, A did not -> the REWARD CHANGES (racing-line "
              "shaping included)\n  caused it; the partial-observability "
              "hypothesis is wrong.")
    elif a.startswith("ESCAPE") and bv.startswith("ESCAPE"):
        print("\n  Both escaped -> jointly sufficient; the report was "
              "partially right.")
    elif a.startswith("NO") and bv.startswith("NO"):
        print("\n  Neither escaped -> both hypotheses wrong; the cause is an "
              "interaction\n  or an untested component.")
    else:
        print("\n  Verdicts incomplete — run the missing/unfinished cells "
              "before interpreting.")


if __name__ == "__main__":
    main()
