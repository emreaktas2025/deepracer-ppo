# Void: the Revision 5 grid (2,000,000-step budget, 500-step cap)

**Status: void as evidence about H_obs. Preserved as a record, not a result.**

This directory holds the full 170-run pre-registered T1-T5 grid (plus the 40-run T1
budget-robustness arm at 500,000 steps) run under spec Revision 5: production budget
2,000,000 steps, `max_episode_steps=500`.

## Why it is void

`crash_rate` was 0.00-0.01 in every cell of every experiment (`verdict.txt` in this
directory). The pathology this testbed exists to manufacture — crashing at a corner the
agent could not slow for — did not occur once across all 170 runs. `mean_len` sat at
483-499 against the 500-step cap in every arm: every cell was decided by whether the
agent beat the clock, not by whether it could anticipate a corner.

**Mechanism.** The hand-written reference policy used by the §5.0 instrument-validity
gate drives flat out and crashes 20/20, as designed — but that gate never exercises a
*trained* agent. PPO found a third option the hand-written policy cannot express:
dawdle just below the corner's limit speed. Learned policies never crashed and mostly
ran out of clock instead. The 500-step cap left 40% slack over the 358-step fastest
traverse — enough for a middling constant speed to nearly finish while never being fast
enough to be at risk.

**What this voids, specifically:**

- **T1's null, T2's flat curve in `k`, T5's absent effect** — void as evidence about
  H_obs. They say that in a task where nobody crashes, frame depth does not matter.
- **T3's effects are real but off-target.** Explicit velocity (0.857) and shuffled
  stacking (0.672) both beat the blind baseline (0.288) — a genuine effect on
  *finishing in time*, not on shedding speed for a corner. This also explains why the
  shuffled capacity control fired: extra input width helps a speed-regulation race
  regardless of temporal order.
- **T4 was structurally untestable.** With 0-1 crashes per seed in the final-10%-of-
  steps window, there was no crash-position data to regress.

Full detail: `docs/specs/2026-09-08-observability-plateau-study-design.md` §0 Revision 6,
and `docs/findings/2026-09-08-testbed-validity.md` F4.

## What changed for the next run

Spec Revision 6: `max_episode_steps` 500 → 400 (12% slack over the fastest traverse,
rather than 40%), and the §5.0 instrument-validity gate was strengthened to require a
*trained* blind policy — not just the hand-written reference policy — to still crash at
a materially non-zero rate before any grid may be interpreted as evidence about H_obs
(`deepracer/testbed/validity_gate_trained.py`).
