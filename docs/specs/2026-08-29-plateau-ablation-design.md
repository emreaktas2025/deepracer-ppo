# Plateau Ablation — Design

**Date:** 2026-08-29 · **Status:** approved, staged rollout
**Question:** What actually caused the v1 training plateau (episodes pinned at ~34
steps, progress asymptote ~12.7%)?

## Background

Phase 0 (`analysis/phase0_reward_analysis.py`) ruled out the report's explanation:
the v1 reward never made crashing or non-finishing optimal at the trained γ = 0.99.
Phase 1 (`analysis/phase1_plateau_telemetry.py`) ruled out training budget (v2
passed v1's asymptote at step ~150K, half of v1's budget) and exploration/step-size
starvation (v1 ran *higher* lr and ent_coef than v2 and still converged).

The v1→v2 commit (`af4ee8b`) changed four things at once: reward function, 4-frame
stacking, racing-line shaping, and lr/ent_coef. Phase 1 eliminated the
hyperparameters as the plateau's cause, leaving frame stacking and the reward
changes confounded.

**Working hypothesis:** the plateau is a partial-observability failure. The
per-frame observation `[LiDAR (64,) | stereo (2,120,160)]` contains no velocity
signal, and v1 fed the policy a single frame. The agent selects among three speed
tiers while structurally unable to observe its own speed. Predicted consequence:
it cannot regulate speed into corners, and episodes end at the first corner that
requires it — the observed fixed ~34-step episode length.

## Experiment

Three cells on `reInvent2019_wide`, seed 42, all other hyperparameters per
`configs/hyper_params.yaml` at v2 values (lr 1.0e-4, ent_coef 0.015) so lr/ent
are held constant across cells.

**Step budgets** (revised 2026-08-29, after re-reading the v2 telemetry: episode
length crossed 50 only near step ~400K, and the v1/v2 progress gap at 200K was
~3pp — a 200K budget risks "no result"):
- **C: 153,600 steps (300 updates).** v1's plateau signature (flat episode
  length ~34) was fully visible by 90K in the archived run; 150K adds margin.
- **A and B: 307,200 steps (600 updates)**, with an early-stop option once the
  escape/no-escape verdict is unambiguous under the pre-declared criteria.

| Cell | Reward | Frames | Isolates |
|---|---|---|---|
| C (control) | v1 ratio | 1 | reproduces the plateau on the new hardware |
| A | v1 ratio | 4 | frame stacking |
| B | v2 absolute + racing line | 1 | reward changes |

**Pre-declared predictions.**
- C must pin at ~34-step episodes / ~12% progress. If it does not, the
  partial-observability hypothesis is refuted at the first hurdle (the plateau
  does not reproduce under the controlled config) and neither A nor B is
  interpretable as planned.
- If A escapes the 34-step ceiling and B does not → frame stacking caused the
  recovery; the report's reward attribution is wrong.
- If B escapes and A does not → the reward changes (racing-line shaping included)
  caused it; the partial-observability hypothesis is wrong.
- If both escape → jointly sufficient; report was partially right.
- If neither escapes → both hypotheses wrong; the cause is an interaction or an
  untested component.

**Success metrics (pre-declared, evaluated by `analysis/phase2_ablation_results.py`):**
binned `charts/episodic_length` and `charts/progress` trajectories, same binning
as Phase 1.

- **Plateau reproduced (cell C):** every 30K-step bin's mean episodic_length in
  [28, 42], and no upward trend (last-bin mean − first-bin mean < 5 steps).
  The archived v1 run sat at 34.1→35.3 over 300K.
- **Escape (cells A/B), primary:** sustained episodic_length — two consecutive
  bins with mean > 50 (the archived v1 run never exceeded ~36 in any bin).
- **Escape, secondary (trend):** episodic_length slope — last-bin mean exceeds
  the first-bin mean by > 15 steps (~45%). Catches a clear escape still in
  progress at budget end; the archived v2 run met this by ~200K.
- **No-escape:** neither criterion met by 307,200 steps.
- A cell may stop early once its verdict under these criteria cannot change
  (e.g. two >50 bins already recorded).

## Staged rollout

1. **Stage 1 — control only.** Cell C first. Gates the experiment: no
   reproduction, no ablation.
2. **Stage 2 — A, then B**, run on subsequent nights, only after C reproduces.

## Infrastructure (revised 2026-08-29: local Mac, cloud abandoned)

- **Host:** the M2 Pro MacBook (12 cores, 16 GB) that ran the April Mac
  sessions. The sim image (linux/amd64) runs under Docker Desktop's Rosetta
  translation at a measured 4–5 SPS. All three cells run on this one machine.
- **Internal consistency replaces PACE parity.** Cell C is the in-experiment
  baseline, so what matters is that all cells share identical resources — not
  that they match the PACE runs. Sim allocation: `-C 6 -M 6g` for every cell,
  recorded in each cell's log. The archived PACE runs remain reference context,
  not controls.
- **Execution:** `run_ablation_cell.sh <CELL>` — swaps the reward (idempotent),
  sets the world, starts or reuses the sim container per the resume rules, and
  trains under `caffeinate` so the laptop stays awake overnight.
- **Multi-night cells:** full-state resume (`RESUME=1`), restoring agent,
  optimizer, step counters, and LR-anneal position, appending to the original
  TensorBoard run dir. Guards refuse to resume across a DR_NUM_FRAMES or step-
  budget change. One Ctrl+C stops cleanly at the next update boundary.
- **Timeline at 4–5 SPS:** C ≈ one overnight session; A and B ≈ two nights
  each. ~5 nights total, $0.
- **Smoke test before night 1:** short cell-C run, SIGINT mid-run, resume to
  completion; verifies reward swap, sim boot, training, graceful stop, and
  counter-continuous resume end-to-end.

## Code changes (in this repo)

1. `--frame-stack N` flag threaded through training entry (`src/run.py` /
   `src/utils.py`); `N=1` must bypass stacking semantics exactly (single-frame
   observation layout, encoder input dim adjusted accordingly).
2. Reward selector for Part 1 training so cell C/A can run the v1 reward
   (`analysis/reward_v1.py`) without hand-editing `configs/reward_function.py`.
   The existing reward-swap pattern in `part2_train.py` is the model.
3. `analysis/phase2_ablation_results.py` — reads the three new runs plus the two
   archived PACE runs through the Phase 1 binning and prints the verdict against
   the pre-declared predictions.

## Risks

- **Encoder input-dim coupling:** `EncodeObservation` is built for the 4-frame
  layout; single-frame cells need the network constructed for the 1-frame dim,
  not zero-padded. ✅ Resolved: `DR_NUM_FRAMES` drives every derived shape at
  import; verified at 1 and 4 frames (obs 38,464 vs 153,856, tests pass).
- **Emulated-sim instability:** the April Mac sessions crashed more often than
  PACE. Mitigated by the existing ZMQ restart wrapper, checkpoints every 5
  updates, and full-state resume; a mid-night crash costs minutes of progress,
  not the night.
- **Throughput drift across nights** (thermals, background load): SPS is logged
  per session; grossly divergent sessions are noted in the writeup. Learning
  dynamics per step are unaffected by wall-clock speed.
- **Platform confound vs archived runs:** Mac/MPS + emulated sim differs from
  PACE/CPU. This is why cell C exists — all conclusions rest on C vs A vs B on
  identical hardware, never on new-vs-archived comparisons.
- **MPS numerics:** trainer runs on Apple MPS rather than CUDA/CPU. Identical
  across cells, so internally valid; noted as an environment fact in the
  writeup.
