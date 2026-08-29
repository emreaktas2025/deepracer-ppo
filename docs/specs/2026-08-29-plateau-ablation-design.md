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

Three cells, 200K steps each, `reInvent2019_wide`, seed 42, all other
hyperparameters per `configs/hyper_params.yaml` at v2 values (lr 1.0e-4,
ent_coef 0.015) so lr/ent are held constant across cells.

| Cell | Reward | Frames | Isolates |
|---|---|---|---|
| C (control) | v1 ratio | 1 | reproduces the plateau on the new hardware |
| A | v1 ratio | 4 | frame stacking |
| B | v2 absolute + racing line | 1 | reward changes |

**Pre-declared predictions.**
- C must pin at ~34-step episodes / ~12% progress. If it does not, the experiment
  is invalid (environment differs from the PACE baseline in some unmodeled way)
  and neither A nor B is interpretable.
- If A escapes the 34-step ceiling and B does not → frame stacking caused the
  recovery; the report's reward attribution is wrong.
- If B escapes and A does not → the reward changes (racing-line shaping included)
  caused it; the partial-observability hypothesis is wrong.
- If both escape → jointly sufficient; report was partially right.
- If neither escapes → both hypotheses wrong; the cause is an interaction or an
  untested component.

**Success metric:** binned `charts/episodic_length` and `charts/progress`
trajectories, compared against the archived v1/v2 PACE runs by the same method as
Phase 1. Escape = sustained episodic_length > 50 (v1 never exceeded ~36 in any
bin).

## Staged rollout

1. **Stage 1 — control only.** One instance, cell C. Validates the cloud pipeline
   end-to-end with one box to debug, and gates the experiment: no reproduction,
   no ablation.
2. **Stage 2 — A and B in parallel.** Two instances, launched only after C
   reproduces.

## Infrastructure

- **Instance:** `c6i.2xlarge` (8 vCPU Intel, 16 GB) — container is linux/amd64
  only; instance class chosen to match the sim's needs with headroom.
- **Region:** us-east-1. **Pricing:** on-demand (~$0.34/hr; ~$2.50/cell,
  ~$7–8 total). No spot for the ablation itself — an eviction mid-run adds a
  variable to an experiment about isolating one.
- **Sim resource cap:** `-C 3 -M 6g`, identical to the PACE runs. Preserved
  deliberately: changing it would introduce a new environmental variable.
- **AMI:** latest Ubuntu 24.04 LTS amd64. User-data installs Docker, pulls
  `uzairakbar/deepracer:v0` (5 GB compressed), and prepares directories.
- **Storage:** 40 GB gp3 root volume (image ~12 GB uncompressed + checkpoints).
- **Code transfer:** `rsync` the code subset (src/, configs/, packages/, scripts/,
  patches/, training entry points) from the laptop over SSH. No GitHub
  credentials ever reach the instance; the repo stays private.
- **Execution:** `tmux` session per instance; sim container + trainer process.
  Existing ZMQ crash-recovery and checkpoint-resume logic handles sim restarts.
- **Result sync:** pull-based `rsync` from the laptop (runs/, checkpoints/,
  logs); the instance never needs credentials for anything.
- **Teardown:** explicit terminate script; billing alarm on the account as a
  backstop.
- **Identity:** local AWS profile `deepracer` (dedicated IAM user); the
  pre-existing `bdsp` user is not used.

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
  not zero-padded. Must be verified with the existing
  `scripts/test_frame_stack.py` pattern before any cloud run.
- **Throughput assumption:** 9 SPS is from PACE telemetry; c6i single-core turbo
  is likely faster, but if SPS lands materially lower, runtime and cost scale
  accordingly. Checked during Stage 1 before launching Stage 2.
- **vCPU quota:** fresh account; default on-demand quota may be below 8 vCPUs.
  Increase to 32 requested before Stage 1.
- **Sim instability:** known, mitigated by existing restart wrapper +
  checkpoints every 5 updates.
