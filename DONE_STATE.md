# DONE_STATE — DeepRacer PPO

> **Done-state version:** 4 · **Last synchronized:** 2026-09-27
> **Plan of record:** `docs/specs/2026-09-27-observability-study-rev8-design.md` (external, read-only),
> with its phase plan `docs/plans/2026-09-27-rev8-plan1-deepracer-pace.md` (DeepRacer tier; plans 2-4 not yet written).
> Supersedes Revisions 1-7 (`docs/specs/2026-09-08-observability-plateau-study-design.md`, kept as the record).
> `README.md` carries the completed Part I/II results and the reward correction.

<!-- done-state-sync
docs/specs/2026-09-27-observability-study-rev8-design.md 7e92e2f28dfdaacb
-->

**Evidence tags.** `[observed]` = measured in this repository, source named. `[expected]` =
a prediction not yet tested. `[theoretical]` = derived from first principles.
`[hypothesis]` = an open question under test. `[assumption]` = inferred while writing this
document; all listed at the end. No number here is untagged.

---

## 1. Project summary

A vision-based reinforcement-learning agent — PPO trained end to end from stereo cameras and
LIDAR in the AWS DeepRacer simulator — that plateaued, was "fixed", and whose fix came with a
causal explanation that turns out to be false.

The finished project is **an arXiv preprint and its reproducible artifact**, arguing one
thing:

> When a change fixes a problem, the fix working is not evidence that the explanation
> attached to it was right. A confident, plausible, self-published causal diagnosis can be
> wrong, and there is a cheap protocol that catches this class of error before expensive
> experiments are built on top of it.

The DeepRacer plateau is the case study. The substantive answer underneath it is that the
plateau was a **partial-observability failure** — the agent chose among discrete speed tiers
while structurally unable to observe its own speed — and that the reward rewrite credited
with the recovery was largely incidental `[hypothesis]`. Three rival explanations are tested
against it on equal footing: the reward, network capacity, and a sign-flipping `dones` bug in
the DeepRacer training loop (§8).

The artifact is produced first and the paper second: the plan of record covers producing every
result, and writing the preprint begins only once all results exist.

The project began as an earlier DeepRacer project. The original project results are now **background**, not
evidence (§12).

The audience is a reader of the preprint: someone who has written a plausible post-hoc
diagnosis of their own and has not tested it.

## 2. Problem and motivation

Three problems stack, and only the third is the paper's.

**The racing problem.** Learn a control policy from a 153,856-element raw observation with no
state estimator, selecting among 15 discrete steering/throttle actions, on tracks that punish
carrying too much speed into a corner.

**The transfer problem.** Time-Trial, Object-Avoidance and Head-to-Bot share dynamics but not
objectives. Does a Time-Trial policy warm-start the others, or does fine-tuning destroy what
it learned? Answered descriptively in the original project; retained as background.

**The diagnosis problem, which is the paper.** v1 training plateaued at ~12.7% progress with
episodes pinned near 34 steps. The original report attributed this to reward
misspecification — a progress-per-step ratio that "silently rewards crashing." Changing the
reward did fix it, which made the explanation feel confirmed. It is wrong, and the project
exists in its current form because *a fix working is not evidence that the explanation was
right.*

## 3. Final system architecture

```
  ═══════ SHARED PROTOCOL  (protocol/, results/) ═══════
   protocol.yaml   every cell, seed, budget, endpoint, threshold, prediction;
                   a config hash per cell · frozen and tagged `prereg-v8`
                   after the gates pass and before any outcome run
   deviations.yaml every post-freeze change: date, reason, outcome data seen?
   analysis gate   refuses any run whose config hash ≠ protocol.yaml
   revision audit  results/revision_audit.csv — one row per revision 1-8
                                  │
  ═══════ TIER 1 · TESTBED  (local, CPU, fast) ═══════
   Minimal racing MDP, Revision 8 configuration (all switches on
   TestbedConfig; defaults reproduce Revisions 1-7 for the audit):
     v[t+1] = inertia·v + (1−inertia)·a + N(0, σ)  ← speed noise: blind speed spreads
     obs    = rays + sin/cos(2π·x/4)               ← texture: 2 ordered frames = speed,
                                                     1 frame = nothing
     track  = random per episode, limits U[0.55,1.15] m/s — no timing to memorise
     reward = 'delta' (progress this step); crash terminates
     cap    = 400 steps as a TIMEOUT, bootstrapped through (Pardo et al. 2018)
     stack  = ordered | shuffled | REPEATED (capacity control)
     endpoint: NORMALIZED DISTANCE = distance ÷ full-information optimum
   §4.2 CEILING GATE (no training): exact DP optimum over (position, speed) on
        200 tracks; CEM best-found ceiling per observation class; speed-decoding
        R². Pass G1-G5 on a declared 12-point config search, or BLOCKED.
   §4.3 LEARNABILITY GATE: sighted k=1 PPO at {1M, 2M, 4M} → production budget
   grid T2-T5, seeds from a power analysis (10-20)
                                  │   same PPO core
  ═══════ TIER 2 · BENCHMARKS  (local, gymnasium) ═══════
   CartPole-v1 · Acrobot-v1 · LunarLander-v3 with velocities removed
   arms: full · k=1 · k=2 · k=4 ordered · k=4 repeated · k=4 shuffled · GRU
   rl-baselines3-zoo PPO settings · full-obs gate within 10% of zoo · 10 seeds
                                  │   same PPO core
  ═══════ TIER 3 · DEEPRACER  (PACE ICE, slow, realistic) ═══════
  ┌─────────────── SIMULATOR (Apptainer, PACE ICE, ZMQ) ──────────────┐
  │  AWS DeepRacer sim · linux/amd64 · native x86 · forced time trial │
  └───────────────┬───────────────────────────────────────────────────┘
                  │  env.step / env.reset wrapped in retry + restart
                  ▼
  OBSERVATION  k frames × [ stereo 2×120×160 grayscale | LIDAR 64 beams ]
               k=4 → 153,856 elements · k=2 → 76,928 · k=1 → 38,464
               DR_STACK_MODE = ordered | repeated (src/framestack.StackBuffer)
                  │
                  ▼
  ┌─────────────────── EncodeObservation (asymmetric by design) ───────┐
  │  LIDAR  ──► 1D conv ×2 (16 filters, k=4, s=2) ──► linear ──► 32-d  │
  │  camera ──► 2D conv ×2 (8 filters, k=4, s=2)                       │
  │   (L,R)     WEIGHTS SHARED between eyes                            │
  │         ──► conv over channel-concatenated maps (64) ──► 96-d      │
  │  concat ──► 128-d joint latent ──► 256 hidden                      │
  └──────────────────┬──────────────────────────┬──────────────────────┘
                     ▼                          ▼
                ACTOR (15 logits)          CRITIC (value)
   per-run flags: --reward v1|v2 · --seed · --fix-dones · --run-dir
   raw records:   episodes.csv (resume-safe) · manifest.json (SHA, config hash)

  ═══════ SHARED PPO CORE (one implementation, every tier) ═══════
   lr 1e-4 annealed · ent 0.015 · γ 0.99 · λ 0.95 · clip 0.2 · 512-step
   rollouts · 4 epochs · minibatch 128 · grad-norm 0.5 · ckpt every 5 updates
                     │
  ═══════ EXECUTION · PACE ICE (pace/) ═══════
   SLURM array over a committed 35-run manifest: index → (cell, seed)
   per-job ports + Apptainer instance from SLURM_JOB_ID / ARRAY_TASK_ID
   per-job configs copy · CPU-only · --requeue · SIGUSR1 before walltime →
   full-state checkpoint; resume guard refuses a changed cell
   throughput + geometry probe on ICE before the 2026-10-05 maintenance
                     │
  ═══════ ANALYSIS ═══════
   Phase 0  reward-behaviour ranking, NO SIMULATOR, <1s   → refuted the report
   Phase 1  plateau telemetry                             → ruled out budget + hypers
   python -m analysis.all  → every table, CSV and figure in results/ from raw
            run files; IQM + stratified bootstrap CIs; Holm families;
            each prediction marked confirmed / refuted / not testable
                     │
                     ▼
   preprint (written after all results exist)
```

The three-tier structure is the design's central decision. DeepRacer gives roughly five runs a
week; searching for a mechanism there is unaffordable, and any result would rest on seed
counts too small to support a causal claim. The testbed inverts the economics: the mechanism
is established under an instrument whose *ceilings* are computed before anything trains. The
benchmarks answer the objection that the testbed was built to give its own answer — standard
environments nobody here designed must show the same stacking and capacity signatures. And
DeepRacer becomes the place where **pre-registered predictions are confirmed**, not where
hypotheses are discovered.

## 4. Technical inventory

| Layer | Choice | Why |
|---|---|---|
| RL algorithm | PPO with GAE, one implementation shared by every tier | on-policy, stable; a second algorithm anywhere would confound every cross-tier comparison |
| Framework | PyTorch | |
| Encoder | custom asymmetric CNN (`transforms.py`) | cameras carry texture, LIDAR carries geometry; one MLP learning that split from data wastes capacity |
| Testbed | custom gymnasium environment, every Revision 8 behaviour a `TestbedConfig` switch | voided configurations must stay runnable for the revision audit |
| Ceiling computation | exact dynamic programming over (position, speed), speed at ≤ 0.005 m/s; cross-entropy method over small MLP policies per observation class | the gate must cover the policy class, not hand-picked policies (§13) |
| Benchmarks | gymnasium CartPole-v1, Acrobot-v1, LunarLander-v3, velocities masked; rl-baselines3-zoo PPO hyperparameters | published, externally tuned settings; the full-observation arm is a positive control |
| Simulator | AWS DeepRacer sim, Apptainer, ZMQ transport | Intel-only image; runs natively on PACE |
| Compute | PACE ICE (GT instructional cluster) for DeepRacer; local CPU for testbed and benchmarks | free, native x86, seeds run in parallel |
| Scheduling | SLURM job arrays over a committed manifest, requeue plus SIGUSR1 checkpoint | ICE walltime is shorter than a 700K-step cell |
| Config | per-run CLI flags and `DR_*` environment variables; `configs/hyper_params.yaml`; `reward_function_v1.py` / `reward_function.py` selected per process | concurrent jobs on one node must never share a mutable file |
| Protocol | `protocol/protocol.yaml`, `deviations.yaml`, `revision_classification.yaml`, git tag `prereg-v8` | predictions and budgets fixed in machine-readable form before any outcome run |
| Racing lines | precomputed apex/inside/outside waypoint labels | `scripts/compute_racing_lines.py` |
| Statistics | IQM + stratified bootstrap 95% CIs, Holm-corrected families, equivalence margins, power analyses | few-seed RL comparisons; Agarwal et al., NeurIPS 2021 |
| Logging | `episodes.csv` + `manifest.json` per run (analysis reads only these); TensorBoard for inspection | |
| Analysis | `python -m analysis.all`, pure Python | no number reaches `results/` by hand |

## 5. Repository and code organization

```
deepracer/
  src/ppo_core.py      PPO loop, GAE, checkpointing — environment-agnostic, shared
  src/run.py           DeepRacer entry: ZMQ crash recovery, full-state resume,
                       --reward/--seed/--fix-dones/--run-dir, SIGUSR1 checkpoint-and-stop
  src/run_config.py    reward selection, dones-after-reset rule, resume-compatibility
                       check — no simulator or torch imports, unit-testable
  src/run_record.py    episodes.csv (truncated to the checkpoint on resume),
                       manifest.json, config_hash
  src/framestack.py    StackBuffer: ordered | shuffled | repeated
  src/transforms.py    EncodeObservation; FrameStack built on StackBuffer (DR_STACK_MODE)
  src/agents.py        PPOAgent — actor/critic over the shared encoder
  src/utils.py         env construction, seeding, eval, demo recording
  testbed/             minimal racing MDP: track generator (fixed or random), inertia
                       and speed-noise dynamics, texture/ray observation, delta reward,
                       timeout cap, plus:
                         ceiling gate           DP optimum + CEM class ceilings (§4.2)
                         sweep.py               grid runner, resumable per (cell, seed)
                         reference_policies.py  hand-written policies (Revisions 1-7 gates)
                         validity_gate_trained.py  Revision 6/7 trained-agent gate
                         recurrent_policy.py    GRU policy, T3's memory route to velocity
  configs/             reward_function.py (v2) · reward_function_v1.py (byte-identical
                       to analysis/reward_v1.py) · _oa.py · _h2b.py · racing_lines/ ·
                       hyper_params.yaml
  sweeps/              void-revision5/  the 170-run Revision 5 grid, preserved as record
                       validity_gate_trained/  Revision 6/7 blind vs sighted, 5 seeds each
  part1_train.py       curriculum: wide → track → Vegas
  part2_train.py       warm-start + reward swap + fine-tune
  evaluations/ plots/ demos/ checkpoints/ runs/ logs/
benchmarks/            velocity-masked gymnasium wrappers and arm runner (§5 of the spec)
pace/                  build_sif.sh · jobenv.py (ports, instance) · prepare_configs.py
                       (forced time trial) · cells.yaml · manifest.py · runs.csv ·
                       run_cell.sh · array.sbatch · submit.sh · probe_geometry.py ·
                       probe.sbatch
protocol/              protocol.yaml · deviations.yaml · revision_classification.yaml
results/               generated only: tables, CSVs, figures, ceiling_search.csv,
                       revision_audit.csv
analysis/
  all.py                       one command: raw run files → results/
  phase0_reward_analysis.py    behaviour ranking; no simulator, <1s
  phase1_plateau_telemetry.py  binned episode-length / progress trajectories
  phase2a_geometry_check.py    zero-compute curvature check (reported, §12)
  probe_geometry.py            timestep and turning-radius fits from the ICE probe
  reward_v1.py                 the original reward, recovered from git history
docs/
  specs/2026-09-27-observability-study-rev8-design.md   the plan of record
  specs/2026-09-08-observability-plateau-study-design.md  Revisions 1-7, kept intact
  specs/2026-08-29-plateau-ablation-design.md           superseded, kept intact
  plans/                                                phase plans
  findings/2026-09-08-testbed-validity.md               C1-C3, I3, F4
  paper/                                                preprint source and figures
  report.pdf · slides.pptx · demo-video.mp4             original write-up
tests/                 one file per module, fast suite runs without the simulator
```

`analysis/reward_v1.py` being *recovered from git history* rather than reconstructed matters:
the whole Phase 0 argument depends on ranking behaviours under the reward that actually
trained, not a paraphrase of it. The same file is copied byte-for-byte into
`configs/reward_function_v1.py` so that cells C, A, D, E and F train on exactly that reward,
and a test pins the two as identical.

## 6. Development and runtime environment

**PACE ICE**, Georgia Tech's instructional cluster, runs the DeepRacer tier. Native x86, so
the simulator container runs under Apptainer without emulation; the SIF is built once
(`pace/build_sif.sh`). Free, so the binding constraints are walltime and the concurrent-job
cap, not cost. Jobs are CPU-only, so ICE's GPU caps do not apply. The testbed and benchmark
tiers run locally on CPU.

Three consequences shape the infrastructure:

- **Cells outlive a walltime slot,** so every run is requeue-safe. A SIGUSR1 before walltime
  triggers a full-state checkpoint (agent, optimizer, step counters, LR-anneal position), and
  `episodes.csv` drops any rows past the checkpoint's global step on resume so replayed steps
  are not double-counted. The resume guard **refuses** a changed reward, stack mode, frame
  count, dones mode, seed or budget, and refuses checkpoints written before Revision 8.
- **Seeds are the parallel axis,** so every job needs its own ports. The original project harness
  derived one port from `hash($USER)` (`packages/deepracer_gym/envs/deepracer_gym.py:28` and
  `scripts/start_deepracer.sh`) `[observed]`, so concurrent jobs from one account collided. The
  finished system derives the gym, Gazebo and ROS ports from `SLURM_JOB_ID` and
  `SLURM_ARRAY_TASK_ID`, with a unique Apptainer instance name, overlay directory and
  read-only `configs/` copy per job.
- **The committed simulator config resolves to head-to-bot,** so each job's configs copy is
  forced to a time trial (`NUMBER_OF_BOT_CARS: '0'`, `NUMBER_OF_OBSTACLES: '0'`).

Native ICE throughput is **unmeasured** `[assumption]`; the local Mac under Rosetta measured
4–5 SPS `[observed]` (2026-08-29 design, Infrastructure). The ICE probe — 2,000 steps of cell C
recording steps/s, CPU model, simulator restarts and per-step pose — measures it, and must run
before the 2026-10-05 → 10-08 maintenance window.

**Platform confound, and how it is handled.** Archived original project runs were on PACE CPU; some
2026 sessions ran on Mac/MPS. Rather than chase parity, cells C and P are **in-experiment
controls**: all cells share hardware, resources and seeds within this study, and no conclusion
rests on new-versus-archived comparison. Archived runs are reference context only.

## 7. Core logic — the reward investigation

This is the part of the project worth reading.

**What the report claimed.** The v1 reward used progress *per step*:

```python
progress_rate   = (progress / 100.0) / max(steps, 1)
progress_reward = min(1.0, progress_rate * 200.0)      # = min(1, 2p/t)
```

and the report said this "silently rewards crashing", because `p/t → 0` as episodes lengthen,
making early termination optimal.

**Why that is wrong** `[theoretical]`. For an agent progressing at a steady rate, `p` is
proportional to `t`, so `p/t` is **constant** — an agent at step 10 with 5% progress and one
at step 100 with 50% receive identical reward. The ratio only decays once progress *stalls*.
And every on-track reward is positive (floor `1e-3`), so ending an episode forfeits all
remaining reward. Crashing was never optimal.

**What Phase 0 found instead** `[observed]` (`analysis/phase0_reward_analysis.py`): under v1
the crash behaviours rank **8th and 9th of 9**, and at the trained γ = 0.99 the intended
behaviour `fast_clean` ranks **#1 under both v1 and v2**. Both the report's explanation and
the obvious alternative ("the rate form gives no gradient toward finishing") are refuted.

What actually governs the behaviour ranking is **the discount factor, not the reward's
shape**:

| γ | v1 winner | v1 rank of `fast` | v2 winner | v2 rank of `fast` |
|---|---|---|---|---|
| 1.0 | slow_clean | 5 | slow_clean | 6 |
| 0.999 | slow_clean | 4 | slow_clean | 6 |
| 0.995 | medium_clean | 2 | slow_clean | 3 |
| **0.99** | **fast_clean** | **1** | **fast_clean** | **1** ← trained here |
| 0.95 | fast_clean | 1 | fast_clean | 1 |

*Caveat, stated in the README and preserved here:* the v2 column runs v2's no-racing-line
fallback path, where the 30% racing-line term collapses onto the centreline score. Training
used real racing-line data, so the v2 numbers are not faithful to the trained configuration.
**v1 has no such caveat, and v1 is where both refuted claims lived.**

**Phase 1** then ruled out two more candidates `[observed]`
(`analysis/phase1_plateau_telemetry.py`): training budget (v2 passed v1's asymptote at step
~150K, half of v1's budget) and exploration/step-size starvation (v1 ran *higher* lr and
ent_coef than v2 and still converged).

**What remains.** The v1→v2 commit (`af4ee8b`) changed four things at once — reward, 4-frame
stacking, racing-line shaping, and lr/ent_coef. Phase 1 eliminated the hyperparameters,
leaving **frame stacking and the reward changes confounded**. A fourth candidate surfaced
while building the testbed: finding I3, a `dones` bug in `src/run.py` that flips the sign of
the terminal advantage on crash transitions (§8). That is what the study separates.

## 8. The study

### Hypotheses

Four explanations of the v1 plateau, each paired with an experiment that can separate it from
the others (strong inference, Platt 1964). They are not mutually exclusive.

- **H_obs (primary)** `[hypothesis]`: velocity is unobservable in a single frame under an
  action space that commands speed. Two or more *ordered* frames recover it as a finite
  difference.
- **H_reward** `[hypothesis]`: the v1 progress-rate reward caused the plateau. Phase 0 refuted
  the report's *stated* mechanism, not the possibility that the reward contributed.
- **H_capacity (nuisance, must be excluded)** `[hypothesis]`: stacking helps because it
  enlarges the input and the network, not because it carries velocity.
- **H_dones** `[hypothesis]`: finding I3. `src/run.py` overwrites `next_done` after
  `env.reset()`, which flips the sign of the terminal advantage on crash transitions — −6.0000
  → +1.4741 on the 6-step fixture `[observed]` (`docs/findings/2026-09-08-testbed-validity.md`
  I3). The bug is constant across every archived run, so it cannot explain v1→v2, but it is a
  candidate for the plateau's absolute level. The finished runner carries both behaviours
  behind `--fix-dones` (default off, preserving the archived dynamics) `[observed]`
  (`src/run_config.py`, commit `38d16ab`).

### Tier 1 — testbed

**Environment** (spec §4.1). Every change is a `TestbedConfig` switch whose default
reproduces Revisions 1-7:

| switch | Revision 8 value | why |
|---|---|---|
| `texture_period` | 4 cells; observation gains sin, cos of `2π·x/P` | every step changes the observation, as a camera image does; two ordered frames give displacement (unaliased, since speed ≤ 1.2 < P/2), one frame gives nothing |
| `random_track` | new track per episode, limit speeds U[0.55, 1.15] m/s | no timing can be memorised; speed knowledge is needed at every corner |
| `speed_noise_sigma` | from the ceiling search | blind speed spreads with stationary sd ≈ σ/√(1−inertia²) `[theoretical]`, closing the stochastic-mixture loophole (§12) |
| `num_rays` | from the ceiling search | the horizon must *allow* a sighted agent to brake from top speed; Revision 3's "braking > horizon" invariant is retracted |
| `reward` | `'delta'`: progress this step; crash terminates | "go far without crashing", with no crawling optimum (finding C2) |
| `cap_mode` | `'timeout'`, bootstrapped through | the cap stops defining the task |
| `max_episode_steps` | 400, track never finishable | |
| `stack_mode` | ordered / shuffled / **repeated** | repeated is the capacity control |
| `inertia` | 0.96, varied in T5 | |
| `first_severe_corner_at` | unset, or {100, 150, 200} for T4 | one 0.6 m/s corner; the rest stay random |

**Primary endpoint:** *normalized distance* — distance covered divided by the
full-information optimum's distance on the same track, averaged over episodes ending in the
final 10% of training steps. Crash rate and episode length are descriptive only.

**Ceiling gate (§4.2), before any training.** For each candidate configuration: the exact DP
optimum on 200 sampled tracks (the endpoint's denominator); best-found CEM ceilings for blind
k=1, repeated k=4, shuffled k=4, ordered k∈{2,3,4} and sighted k=1, with ≥ 100× PPO's
environment steps — reported as **lower bounds**; and speed-decoding R² per class. Pass
criteria, all required:

- **G1** blind k=1 ceiling ≤ 0.75 — a gap exists.
- **G2** ordered k=2 ceiling ≥ 0.90 — one finite difference closes it.
- **G3** sighted k=1 ceiling ≥ 0.90 — the horizon allows competent play.
- **G4** repeated k=4 within 0.03 of blind k=1, decoding R² within 0.05 — the capacity control
  carries no information.
- **G5** at inertia 0, blind k=1 ceiling ≥ 0.90 — the gap vanishes when speed is not hidden.

The search is declared in full: σ ∈ {0.01, 0.02, 0.04} × mean corner spacing ∈ {40, 80} ×
`num_rays` ∈ {12, 16}, in lexicographic order; the first passing configuration is adopted and
every evaluated one is logged to `results/ceiling_search.csv`. **If none passes, the study
reports BLOCKED** and the grid is not extended without a new revision.

**Learnability gate (§4.3).** Sighted k=1 PPO at {1M, 2M, 4M} steps, 5 seeds each; the
smallest budget whose seed-mean endpoint is ≥ 0.70 × the sighted ceiling becomes the
production budget for every testbed arm. 4M failing is BLOCKED. No blind, stacked, repeated
or shuffled arm trains before `prereg-v8`. The passing runs' between-seed variance sizes the
seed count: 80% power for a 0.10 difference at Holm-adjusted α, floored at 10 and capped at 20.

**Grid.**

| # | Arms | Prediction under H_obs |
|---|---|---|
| T2 | k ∈ {1,2,3,4}, ordered | k=2 > k=1; k=3 and k=4 equivalent to k=2 within ±0.05 `[expected]` |
| T3 | sighted k=1 · GRU k=1 · ordered k=4 · **repeated k=4** · shuffled k=4 (secondary) | repeated ≡ k=1 within ±0.05; ordered, sighted, GRU each > k=1; shuffled between k=1 and ordered k=4 `[expected]` |
| T4 | k=1, `first_severe_corner_at` ∈ {100, 150, 200} | crash-distance slope on corner position in [0.8, 1.2]; **not testable** if blind crash rate < 5% in any arm — not a gate `[expected]` |
| T5 | inertia ∈ {0, 0.75, 0.96} × k ∈ {1, 4} | the k=4 − k=1 effect present (CI excludes 0) where the ceiling gap ≥ 0.10, equivalent to 0 within ±0.05 where the gap < 0.03 `[expected]` |

T1 (reward × observability) is not in the testbed; the reward question is answered where it
matters, in DeepRacer cells B and P. T5 exists because the standing objection to a
purpose-built environment is that it was designed to produce its own answer — the reply is a
pre-declared condition under which the theory demands the effect disappear, with the
thresholds fixed by computed ceilings rather than the designer's arithmetic.

### Tier 2 — standard benchmarks with velocity removed

| Environment | Kept | Removed |
|---|---|---|
| CartPole-v1 | x, θ | ẋ, θ̇ |
| Acrobot-v1 | cos/sin θ₁, θ₂ | θ̇₁, θ̇₂ |
| LunarLander-v3 | x, y, angle, leg contacts | vx, vy, angular velocity |

Arms: full observation (positive control) · masked k=1 · k=2 · k=4 ordered · k=4 repeated ·
k=4 shuffled · GRU. Shared PPO core with the zoo's published hyperparameters and budgets,
identical across arms. **Gate:** the full-observation arm reaches the zoo's reported score
within 10% across 5 seeds, or the environment is dropped and recorded in `deviations.yaml`
before its other arms run. Endpoint: final-10% mean return normalized by the full arm's IQM.
10 seeds per arm. Predictions `[expected]`: k=1 < full; k=2 and k=4 ≡ full within ±0.05;
repeated ≡ k=1 within ±0.05; shuffled strictly between k=1 and ordered k=4.

### Tier 3 — DeepRacer confirmation

`reInvent2019_wide`, seeds 0-4, **700,000 steps** (v2's own annealing budget, §12), v2
hyperparameters held constant, **no early stopping**.

| Cell | Reward | Frames | Dones | Role |
|---|---|---|---|---|
| C | v1 ratio | 1 | archived (bug) | control — reproduce the plateau. **Gate** |
| P | v2 + racing line | 4 ordered | archived | **positive control — reproduce v2's escape. Gate** |
| A | v1 ratio | 4 ordered | archived | frame stacking alone |
| D | v1 ratio | 2 ordered | archived | the step: D should match A |
| E | v1 ratio | 4 **repeated** | archived | capacity control |
| B | v2 + racing line | 1 | archived | reward change alone |
| F | v1 ratio | 1 | **fixed** | H_dones |

35 runs, 24.5M simulator steps.

| Hypothesis | Predicted pattern `[expected]` |
|---|---|
| H_obs | C plateaus; A and D escape and are equivalent; E does not escape; B at most a small effect; F does not escape |
| H_reward | B escapes; A does not |
| H_capacity | E escapes with A; D falls between C and A |
| H_dones | F escapes |
| none | no cell other than P escapes — H_obs, H_reward and H_dones are all wrong for this environment, and that is the reported outcome |

**Geometry prediction, restated from measurement.** The ICE probe logs pose every step; the
simulator timestep and the minimum turning radius per speed tier are fitted from it, replacing
the assumed 0.165 m wheelbase. The kinematic plateau prediction is recomputed and written into
`protocol.yaml` **before any cell runs**; it passes if cell C's final-window IQM episode length
is within ±20% of the predicted step `[expected]`.

**Ordering guard:** every cell, prediction and threshold is fixed in `protocol.yaml` and tagged
`prereg-v8` before any outcome run. The testbed and benchmarks may explain; they may not select
what gets confirmed.

**Seed count is declared at 5 and analyzed once.** No extension because 5 looked marginal —
optional stopping is the error class this paper is about. A power statement — the minimum
detectable IQM difference at n=5, bootstrapped from the archived v1 run's per-episode lengths —
is written into `protocol.yaml` before launch, and every non-significant comparison is read
against it.

### Pre-declared criteria

Carried forward from the 2026-08-29 design, written before any data existed, with the budget
extended from 307,200 to 700,000 steps:

- **Plateau (per seed):** every 30K-step bin's mean episodic length in [28, 42], and last-bin
  minus first-bin < 5 steps. The archived v1 run sat at 34.1 → 35.3 over 300K `[observed]`.
- **Escape, primary:** two consecutive bins with mean episodic length > 50. The archived v1
  run never exceeded ~36 in any bin `[observed]`.
- **Escape, secondary (trend):** last-bin mean exceeds first-bin mean by > 15 steps.
- **No-escape:** neither escape criterion met by 700,000 steps.
- **Cell verdicts:** a cell *escapes* if ≥ 3 of 5 seeds meet an escape criterion; C
  *reproduces* if ≥ 4 of 5 meet the plateau criterion. **If C does not reproduce, or P does
  not escape, every other cell is reported descriptively and supports no hypothesis.**

**Endpoint** (DeepRacer): mean episodic length over the final 10% of steps. Cells are compared
by IQM difference with a stratified bootstrap 95% CI. **Holm family:** A−C, D−C, E−C, B−C,
F−C, and the D−A equivalence test (margin ±10 steps). Each tier decides on its own primary
endpoint (normalized distance in the testbed, normalized return in the benchmarks, episode
length in DeepRacer); anything outside a declared family is labeled exploratory in those words.

## 9. Trade-offs

- **Three tiers rather than DeepRacer alone.** Buys seed counts, a validated mechanism and an
  answer to the generality objection; costs a new environment, a benchmark harness, and the
  risk that the toy absorbs the project — held off by the ordering guard and by the ceiling
  gate's hard BLOCKED exit.
- **A purpose-built testbed *and* standard benchmarks.** The testbed manufactures the
  pathology on demand, which no off-the-shelf environment offers, but four redesigns showed
  its designer can be wrong about it (§13). The benchmarks buy back external validity with
  environments and hyperparameters nobody here chose.
- **Computed ceilings over trained-agent gates.** Checks the whole policy class before any
  training, so a gate cannot pass on a hand-picked set of policies again; costs a DP and a CEM
  search per configuration, and CEM ceilings are only lower bounds.
- **Repeated-frame stacking as the capacity control, not shuffled.** Shuffled stacking keeps
  ~70% of the ordered stack's speed information because the car only moves forward (§12);
  repeated frames match input dimension and parameters with zero temporal information. Shuffled
  stays as a secondary partial-information arm.
- **700K steps rather than 307K.** Matches v2's annealing budget, so the positive control can
  register v2's escape; roughly doubles the DeepRacer compute.
- **One PPO implementation across every tier.** Removes the algorithm as a confound.
- **`--fix-dones` off by default.** Keeps six cells comparable with the archived runs that
  calibrated the criteria; cell F isolates the bug's effect instead of silently changing every
  cell.
- **PACE ICE over local Mac.** Native x86, parallel seeds, $0; costs walltime fragmentation
  and requires per-job isolation.
- **Five seeds in DeepRacer, power-sized seeds elsewhere.** Honest about what each tier can
  afford; five is still few, and the paper says so.
- **Discrete 15-action space over continuous control.** Simpler and stable for PPO; costs
  fine-grained throttle control. Also load-bearing for the hypothesis — commanding speed
  without observing it is the pathology.
- **Asymmetric encoder over one shared MLP.** Encodes the texture/geometry prior explicitly;
  costs generality and adds hand-design.
- **Part I/II demoted to background.** Costs the headline results; keeping them as evidence
  would repeat the error the paper is about.

## 10. Testing and quality control

An end-to-end **smoke test** — a short cell-C run, SIGINT mid-run, resume to completion —
verifies reward swap, sim boot, training, graceful stop, and counter-continuous resume. It
has been run and surfaced two issues, both fixed `[observed]` (commit `f868ea5`). The finished
system repeats it as a 200-step local Docker smoke of the Revision 8 runner before the ICE
handoff.

The fast suite (`pytest -m "not slow" tests`) runs without the simulator and pins the
properties the study depends on:

- the v1 reward module is byte-identical to the recovered v1 reward;
- the ordered stack is byte-identical to the archived `FrameStack` (golden test), and the
  repeated stack has the same dimensions with zero speed information;
- `--fix-dones` reproduces the I3 fixture: fixed → terminal advantage −6.0000, archived →
  +1.4741;
- the resume guard refuses a changed cell and pre-Revision 8 checkpoints; `episodes.csv` does
  not duplicate replayed steps;
- manifest index → (cell, seed) mapping; port and instance uniqueness across array tasks;
  per-job configs forced to a time trial through the real `get_race_type`;
- the testbed's Revision 8 switches, with defaults reproducing Revisions 1-7.

Tasks 1-4 of the DeepRacer phase plan (reward selection, stack modes, the dones rule and resume
guard, raw run records) are implemented with their tests `[observed]` (commits `23a91f1`,
`65a423b`, `38d16ab`, `01edf38`).

Robustness machinery, load-bearing under a simulator that fails often: ZMQ retry-plus-restart
around `env.step`/`env.reset`; checkpoints every five PPO updates; full-state resume;
SIGUSR1 and Ctrl+C both stopping cleanly at the next update boundary.

## 11. Outputs and artifacts

- **The preprint** (`docs/paper/`) — arXiv, cs.LG; written after every result exists
- **`python -m analysis.all`** and **`results/`** — every table, CSV and figure, regenerated
  from raw run files, including `ceiling_search.csv` and `revision_audit.csv`
- **`protocol/`** — the frozen pre-registration (`prereg-v8`), deviations, revision
  classification
- **`analysis/phase0_reward_analysis.py`** — the refutation, reproducible in under a second
- **`analysis/phase1_plateau_telemetry.py`** — budget and hyperparameter elimination
- **`testbed/`** — the environment and its ceiling gate, reusable by anyone testing an
  observability hypothesis
- **`benchmarks/`** — velocity-masked standard environments
- **`pace/`** — the SLURM array, per-job isolation and the ICE probe
- **`deepracer/sweeps/void-revision5/`, `validity_gate_trained/`** — the earlier
  instrument's runs, preserved as the record the revision audit points to
- **`README.md`** — results, the correction, and the method
- **`evaluations/`, `plots/`, `demos/`** — original project per-cell metrics, figures, recorded
  episodes
- **`docs/report.pdf`, `slides.pptx`, `demo-video.mp4`** — the original write-up, retained
  with its error documented rather than quietly corrected

## 12. Results

### Observed — original project, now background

These motivate the investigation. **They support no claim in the paper.** Every archived run
is seed 42 `[observed]` (`deepracer/runs/`, all 37 run dirs).

**Part I — Time-Trial**, final policy, mean progress over 5 evaluation episodes:

| Track | Mean progress | Laps | Mean lap time |
|---|---|---|---|
| reInvent2019_wide | **52.0%** | 2 / 5 | 21.4 s |
| reInvent2019_track | 13.9% | 0 / 5 | — |
| Vegas_track | 10.3% | 0 / 5 | — |

**Part II — adaptation lift.** Baseline is the unmodified Part I agent on the same task:

| Race type | Track | Baseline | Fine-tuned | Lift |
|---|---|---|---|---|
| Object-Avoidance | wide | 13.8% | 12.7% | −1.1 |
| Object-Avoidance | track | 5.7% | 11.8% | **+6.1** |
| Object-Avoidance | Vegas | 3.9% | 13.0% | **+9.1** |
| Head-to-Bot | wide | 29.9% | 15.1% | **−14.8** |
| Head-to-Bot | track | 21.4% | **51.5%** | **+30.1** |
| Head-to-Bot | Vegas | 9.8% | 23.5% | **+13.7** |

Positive lift on 4 of 6 cells. The −14.8 regression is **read as** catastrophic forgetting —
`wide` is the track the Part I agent trained on longest, so it had the most task-specific
racing line to lose `[hypothesis]`. This reading is untested at n = 5, one seed, and is
labeled as such in the paper rather than asserted.

**The strict original project criterion was not met.** Five consecutive 100% laps on every track
for every race type was achieved on **no combination**. Lap completions were 2/5 on
Time-Trial/wide and 1/5 on Head-to-Bot/track; every other cell completed zero.

### Observed — the investigation

**The plateau signature:** v1 episodes pinned at ~34 steps with a progress asymptote of
~12.7%; the archived v1 run moved only 34.1 → 35.3 over 300K steps and never exceeded ~36 in
any 30K bin.

**Phase 0 and Phase 1** as in §7: the report's reward diagnosis is refuted, the discount
factor governs behaviour ranking, and training budget and hyperparameters are ruled out.

**No Revision 8 outcome run has executed.** No DeepRacer confirmation cell has run
(`deepracer/runs/` holds only Part I/II run dirs) `[observed]`; the Revision 8 testbed
switches, ceiling gate, benchmarks, `pace/`, `protocol/` and `results/` are not yet built
`[observed]` (repository at `01edf38`). What exists for the DeepRacer tier is the per-run
runner: reward selection, repeated stacking, the dones rule, the resume guard and raw run
records (§10).

**The archived v2 run's escape, binned** `[observed]` (spec Revision 8 §0.4, archived v2 run on
`reInvent2019_wide`): mean episodic length per 30K-step bin was 31-36 (0-150K), 37-44
(150-300K), 43-47 (300-420K), **59.1** (420-450K), **89.0** (450-480K), 108-117 (480-560K). The
primary escape criterion is first met at **480K**; at 307,200 steps v2 sat near 45 — neither
escaped nor plateaued. Its logged learning rate (1.0e-4 at step 512, 6.01e-5 at 280,064,
2.01e-5 at 559,616) implies a **700K** annealing budget `[observed]`, so a 307K run would also
have annealed the rate to zero before the point where v2 escaped. v1's archived run used a
300K budget (1.5e-4 annealed to 3e-7) `[observed]`. This is why the DeepRacer budget is 700K.

**Correction to the carried-forward criteria.** The 2026-08-29 design, and this document through
v3, stated that the archived v2 run met the secondary escape criterion "by ~200K". It did not:
the bin mean was 40.0 at 180-210K against 51.1 required; the first bin above 51.1 is 420-450K
`[observed]` (spec Revision 8 §0.4).

**Zero-compute geometry check weakens H_obs's quantitative prediction** `[observed]`
(`analysis/phase2a_geometry_check.py`, output archived at
`docs/geometry_check_result.txt`). Swept over the full cross product of the three v1 speed
tiers (0.5, 0.8, 1.2 m/s) and four friction coefficients (mu = 0.6, 0.8, 1.0, 1.2),
**no combination finds a limiting corner anywhere on `reInvent2019_wide` at all** — the
script prints `none` for all twelve cells, so no predicted-steps figure exists to compare
against the observed 34. The tightest curvature on the track (waypoint 102, near the final
hairpin) has a curvature-limited speed of 1.89 m/s at the loosest friction swept (mu = 0.6)
and 2.68 m/s at the tightest (mu = 1.2); even the fastest v1 speed tier (1.2 m/s) never
exceeds any corner's limit speed anywhere in the swept mu range. Under this friction/geometry
model, the agent's available speeds are conservative enough that no corner on the track ever
physically requires deceleration — so the plateau's *value* cannot be explained by "first
corner whose curvature-limited speed falls below cruise speed" for any plausible (cruise, mu)
pair. This does not by itself rule out partial observability as a cause of the plateau, but it
does rule out the specific quantitative mechanism this check tests: the ~34-step ceiling is
not the geometric consequence of a curvature-forced slowdown under any swept assumption.
`MU_RANGE` and `SPEED_TIERS` were not widened to search for agreement. The finished study
replaces the assumed geometry with a measured one (§8, geometry prediction).

**The Revision 5 testbed grid completed and is void as evidence about H_obs** `[observed]`
(`deepracer/sweeps/void-revision5/verdict.txt`). 170 runs at 2,000,000 steps, under
`max_episode_steps=500`. `crash_rate` was 0.00–0.01 in every cell of every experiment;
`mean_len` sat at 483–499 against the 500-step cap in every arm, so every cell was decided by
whether the agent beat the clock. **T3's effects were real but off-target**:
`explicit_velocity_k1` reached IQM finish rate 0.857 against a 0.288 blind baseline
(`absolute_k1`), and `shuffled_k4` (0.672) escaped too, contradicting the then-declared
prediction that shuffled stacking would not. **T4 was structurally untestable**: only one seed
crashed at all (`first_corner_at=100`, crash position 102.0). T2's per-transition CIs were
mixed and non-monotone. A 500,000-step robustness check agreed with the 2M T1 verdict — both
PARTIAL — and the 3-seed, 1.2M-step calibration that set the 2M budget found no arm converged
and the GRU arm escaping in one of three seeds, not before ~900K `[observed]`.

*Why it is void has been re-explained twice, and the observations above stand under every
explanation.* Revision 6 attributed it to crash avoidance; Revision 7 retracted that and
attributed it to lost dynamic range; **Revision 8 found the structural reason** `[observed]`
(spec Revision 8 §0.2-0.3, scratch computations): on the featureless straight, 80 steps at full
speed with k=4 produce **1 distinct observation**, so stacked frames are identical and velocity
becomes recoverable only once the corner is in view — 8 cells out, when braking from 1.2 m/s
needs 9.67. Revision 3's own invariant (braking distance > ray horizon) guaranteed stacking
could not help. And because the car only moves forward, a *shuffled* stack still encodes
displacement: speed-decoding R² in corner-visible states was −0.07 (k=1), −0.07 (k=4
repeated), 0.17 (k=4 shuffled), 0.24 (k=4 ordered) `[observed]` — shuffled keeps ~70% of the
ordered stack's information, which explains its 0.672.

**The Revision 6/7 trained-agent gate: blind and sighted both finish 0/5** `[observed]`
(`deepracer/sweeps/validity_gate_trained/`, 2,000,000 steps, cap 400). Blind: final-window
finish rate 0.000 and crash rate 0.000 in all 5 seeds. Sighted (velocity in the observation):
finish rate 0.000 in all 5 seeds, crash rate 0.000-0.026. Revision 7's gate required blind ≤
0.15 and sighted ≥ 0.70, so it BLOCKED.

**A blind policy matches a sighted one in the Revision 7 testbed** `[observed]` (spec Revision
8 §0.1, 300 rollouts each, cap 400, scratch computation): a memoryless blind policy mixing 1.2
m/s w.p. 0.6-0.75 with 0.8 on the straight, braking once the corner is in view, finishes
**1.00** in 372-378 steps for return ~171; a sighted bang-bang hold of v* ∈ [1.0, 1.15] finishes
1.00 in 364-374 steps for ~170. Inertia averages out the sampling noise, so a stochastic mixture
holds a safe *expected* speed. Revision 7's gate argument compared only constant policies and
missed this; the two trained arms finishing 0% is a PPO optimization failure, not an
information gap. This is the fourth instance of the pattern in §13, and the reason the finished
gate computes ceilings over the policy class.

### Superseded

**Superseded (2026-09-08):** the 2026-08-29 design ran three cells (C/A/B) at a single seed
on a local Mac under Rosetta, on the reasoning that cloud cost and queueing were not worth
it and that internal consistency across cells substituted for statistical power. PACE ICE
access removed the cost argument, and single-seed cells cannot support the causal claim the
paper makes. Cells C/A/B survive unchanged inside a multi-seed design; the pre-declared
criteria survive with their budget extended.

**Superseded (2026-09-08, spec Revision 2):** the testbed's first configuration used
`inertia=0.75`, no episode step cap, and mean episodic length as its endpoint, on the reasoning
that inertia only needed to be "large enough" and that a reward paid per step would naturally
favor finishing. Measurement showed otherwise `[observed]`: a velocity-blind, memoryless,
single-frame policy — "brake if any ray shows the corner, else full speed" — survived every
configured cell, because braking cost only 1.92 of an 8-cell sensor horizon at inertia 0.75;
both reward forms made the slowest tier the global optimum of an uncapped episode (401-step
`absolute` return 198.0 for the slowest tier vs. 3.3 for a crashing fast tier); and the
learning-gate test passed with velocity hidden (blind Δ+73.8 vs. observable Δ+64.1) because it
was detecting that slowdown, not learning. `inertia` moved to 0.96 and `max_episode_steps` was
introduced; the reward forms, speed tiers and corner geometry were left unchanged so T1's
contrast survives.

**Superseded (2026-09-08, spec Revision 3):** raising inertia to 0.96 alone did not work
either — 0 crashes in 20 seeds `[observed]` — because the corner (at cell 40) arrived before
the car had reached cruising speed, so braking from 1.07 m/s was still easy. The invariant was
corrected to require both `braking_distance > NUM_RAYS` *and*
`first_corner_at ≥ distance_to_reach_top_speed(inertia)`; `first_corner_at` moved 40→100 and
`length` moved 300→400. Fixing the earlier dawdling optimum with a step cap also inverted what
episode length means: observable runs got *shorter* (380.9→345.5) while blind runs converged
to *idling at the cap* (381.9→400.0) `[observed]`, so the testbed tier was given its own
primary endpoint, finish rate, separating the conditions 20/20 vs. 0/20 `[observed]`. T5's
falsification condition was restated at the same time, from a single point (inertia=0) to a
margin dose-response (inertia ∈ {0, 0.75, 0.96}), because a single point could not show the
effect tracked the braking-to-horizon margin rather than inertia as such.

**Superseded (2026-09-09, spec Revision 6):** the completed 170-run grid was read as the
instrument failing a third time, by crash avoidance. `max_episode_steps` moved 500→400 and the
§5.0 gate was extended to require a *trained* blind policy to crash at a rate ≥ 0.10, with a
non-zero blind crash rate made a precondition for reading any T-arm verdict.

**Superseded (2026-09-09, spec Revision 7):** Revision 6's crash-rate gate was retracted. At
cap 400 the trained blind policy crashed 0.000 and finished 0.000 `[observed]`, and a direct
return computation showed why: fast-and-braking 170.8, always-slowest 89.0, flat-out 11.3 — a
blind agent that cannot brake in time from full speed *correctly* cruises. The gate became a
control contrast (trained blind finish ≤ 0.15, trained sighted ≥ 0.70) with crash rate reported
but not gated. The 500→400 cap stood.

**Superseded (2026-09-27, spec Revision 8):** Revisions 1-7's testbed — one fixed corner, rays
only, the `absolute`/`ratio` rewards, the cap as a terminal condition, finish rate as the
endpoint, "braking distance > ray horizon" as its invariant, and trained-agent gates — is
replaced by the configuration of §8. Reasons, each `[observed]` above: the blind policy class
matches the sighted one there (§0.1), stacking carries no information on the straight (§0.2),
and the Revision 7 gate BLOCKED on both arms. Also superseded at Revision 8:
- **Shuffled stacking as the capacity control**, chosen because it matched dimension and
  parameters with "order destroyed". It keeps ~70% of the speed information; repeated stacking
  replaces it.
- **T1 (reward × observability) in the testbed**, dropped: the testbed's reward is now `delta`,
  and the reward question is answered in DeepRacer cells B and P.
- **The 307,200-step DeepRacer budget**, chosen to match the archived v1 run. It cannot
  register v2's escape (first met at 480K), and truncating it changes the LR anneal; now 700K.
- **Five DeepRacer cells**, now seven: P added as a positive control, because a study whose
  known-escaping configuration cannot escape at the chosen budget can support nothing; F added
  for H_dones.

### Expected

- The ceiling gate passes on one of its 12 declared configurations, or the study reports
  BLOCKED with `results/ceiling_search.csv` `[expected]`.
- In the testbed and benchmarks, **the k=1→2 improvement is a step, not a smooth curve in k**,
  and repeated stacking is equivalent to k=1 `[expected]`.
- Cell C **reproduces the plateau** and cell P **reproduces v2's escape** at 700K `[expected]`.
  If either fails, the other cells are descriptive by design.
- Under H_obs, **A and D escape and are equivalent, E does not, B shows at most a small effect,
  F does not escape** `[expected]`.
- The plateau's *value* tracks the distance to the first deceleration-requiring corner
  `[expected]` — tested in the testbed by T4, and in DeepRacer against a kinematic prediction
  recomputed from the measured probe geometry. The earlier operationalization on assumed
  geometry found no limiting corner at all (above).

## 13. Failure modes and limitations

- **The ceiling gate may BLOCK.** Then the testbed cannot test H_obs at any declared
  configuration, and that is reported with the search log rather than fixed by extending the
  grid.
- **Four testbed redesigns, each caught only by measurement, not reasoning** `[observed]`
  (`docs/findings/2026-09-08-testbed-validity.md`; spec Revision 8 §0.5):

  | Revision | Flaw | What the check tested | What was true |
  |---|---|---|---|
  | 1 | velocity hidden but irrelevant | designer's braking arithmetic | memoryless policy survived |
  | 3 | corner too close to reach speed | braking from *top* speed | agent arrived at 1.07 m/s |
  | 6 | crashes avoidable by dawdling | a hand-written flat-out policy | learned policies idled below the limit |
  | 7 | blind mixing matches sighted play | two constant policies | a stochastic blind policy finishes 100% |

  In every case the check covered a hand-picked set of policies, never the whole policy class —
  the same class of error the paper's central claim describes, found inside the instrument
  built to demonstrate it. It belongs in the write-up as a finding, recorded as data in
  `results/revision_audit.csv`, not smoothed over.
- **CEM ceilings are lower bounds.** A class's true ceiling may be higher than the best found,
  so G1 and G4 could pass on a search failure. The ≥ 100× PPO-step budget is the mitigation,
  not a proof.
- **The testbed analogy expresses blindness differently from DeepRacer.** In the testbed the
  slowest tier stays below every corner limit, so a safe strategy always exists and
  velocity-blindness shows up as covering less distance; in DeepRacer a slow car still leaves
  the track through steering error, which is why v1 crashed at ~34 steps. Cross-tier claims
  must be stated in those terms.
- **Cell C or P may not reproduce.** The gates stop the confirmation stage; reportable as a
  platform- or configuration-dependent plateau.
- **Five seeds is still few.** IQM with bootstrap CIs is honest about interval width; it does
  not manufacture power, and the pre-launch power statement says how large an effect n=5 can
  see.
- **A purpose-built environment invites the charge that it was built to give this answer.**
  T5 and the benchmark tier are the pre-declared answers to that charge.
- **Frame stacking as a velocity fix is not novel** — DQN did it in 2015. The contribution is
  the diagnosis and the protocol, and the paper must say so plainly rather than oversell the
  mechanism.
- **The Phase-0 v2 column uses the no-racing-line fallback** and is not faithful to the
  trained configuration.
- **Fixing `dones` breaks comparability with the archived runs** that calibrated the criteria;
  that is why only cell F fixes it.
- **Original project results are n = 5 at one seed** `[observed]` and carry no interval.
- **Throughput drift across sessions** (queue, node, thermals). Logged per run in
  `manifest.json`; learning dynamics per step are unaffected by wall-clock speed.
- **DeepRacer is a simulator.** Nothing here transfers to a physical vehicle.

## 14. Reproducibility

```bash
python analysis/phase0_reward_analysis.py      # refutation; no simulator, <1s
python analysis/phase1_plateau_telemetry.py    # budget/hyperparameter elimination

# testbed and benchmarks — local, CPU only, no simulator
python -m testbed.sweep ...                    # ceiling gate, learnability gate, T2-T5
python -m benchmarks ...                       # velocity-masked gymnasium arms

# DeepRacer tier — PACE ICE, Apptainer
bash pace/build_sif.sh                         # once
sbatch pace/probe.sbatch                       # throughput + geometry probe
bash pace/submit.sh                            # 35-run array over pace/runs.csv

python -m analysis.all                         # every table, CSV, figure → results/
```

Every figure in the preprint rebuilds from committed configs, seeds and raw run files, and the
analysis refuses a run whose config hash does not match `protocol.yaml`. The analysis, testbed
and benchmark tiers reproduce on any machine with Python; only the DeepRacer tier needs the
simulator container and an x86 host. The voided Revision 1-7 configurations remain runnable
through `TestbedConfig` defaults.

## 15. Operationalization

None, and none is appropriate. The transferable output is the **protocol**, not the agent:

1. When a fix works, state the explanation as a separate, testable claim.
2. Try to refute it with the cheapest instrument that could — analysis before simulation.
3. Eliminate the obvious alternatives before designing an expensive experiment.
4. Validate the instrument against the whole policy class, not a policy you wrote by hand.
5. Where the mechanism can be controlled, control it; where it originally failed, confirm it,
   with a positive control that must reproduce the known fix.
6. Write the predictions down, with the seed count and the endpoint, *before* running.

## 16. Definition of done

- [x] Part I curriculum trained and evaluated across three tracks `[observed]`
- [x] Part II adaptation across two race types × three tracks, with baselines `[observed]`
- [x] The original reward diagnosis tested and its refutation published (Phase 0) `[observed]`
- [x] Training budget and hyperparameters eliminated (Phase 1) `[observed]`
- [x] Zero-compute geometry check run and reported, whichever way it comes out `[observed]`
- [x] Shared PPO core extracted; testbed built against it `[observed]`
      (`docs/findings/2026-09-08-testbed-validity.md`: PPO extraction bit-for-bit
      behaviour-preserving, `tests/test_ppo_core.py`)
- [x] Revisions 1-7 testbed runs executed and preserved as record `[observed]`
      (`sweeps/void-revision5/`, `sweeps/validity_gate_trained/`) — void as evidence about
      H_obs (§12)
- [x] DeepRacer per-run runner: reward per process, repeated stacking, `--fix-dones`, resume
      guard, raw run records `[observed]` (commits `23a91f1`–`01edf38`)
- [ ] `pace/` infrastructure: per-job ports and instances, forced time trial, 35-run manifest,
      SLURM array with requeue
- [ ] ICE probe run before 2026-10-05; throughput measured; geometry prediction restated from
      measured values and written into `protocol.yaml`
- [ ] Testbed Revision 8 switches built; §4.2 ceiling gate passes, or BLOCKED reported with
      `results/ceiling_search.csv`
- [ ] §4.3 learnability gate passes and the production budget is set
- [ ] Benchmark full-observation gates pass, or drops recorded in `deviations.yaml`
- [ ] Power analyses run and seed counts written to `protocol.yaml`
- [ ] `prereg-v8` tagged before any outcome run
- [ ] T2-T5 and the benchmark arms run at the declared seed counts
- [ ] All 35 DeepRacer runs complete, or failures recorded in `deviations.yaml`
- [ ] `python -m analysis.all` regenerates every result, including the revision audit
- [ ] Each prediction in §8 marked confirmed, refuted, or not testable, with no post-hoc
      endpoint changes
- [ ] Preprint states which pre-declared outcome occurred, including outcomes refuting H_obs
- [ ] Artifact reproduces every figure from committed configs and seeds

Done is a stated verdict, not a confirmation. "The ceiling gate blocks", "C does not
reproduce", "P does not escape" and "no cell escapes" are all complete outcomes, and this
document says so before any of them has run.

## Assumptions

- `[assumption]` Native x86 throughput on PACE ICE is materially higher than the 4–5 SPS
  measured under Rosetta, but it is **unmeasured**. At 24.5M simulator steps across 35 runs,
  cell walltimes, requeue counts and whether the array finishes on schedule all depend on it.
  The ICE probe measures it.
- `[assumption]` ICE's concurrent-job cap and per-job memory allow enough simultaneous
  simulator instances for seeds to run in parallel. Not yet checked against `qlimits`.
- `[assumption]` The testbed, benchmark and protocol/analysis work will follow the layouts
  sketched in §5 (`testbed/` extensions, `benchmarks/`, `protocol/`, `results/`,
  `analysis/all.py`). The spec names `protocol/`, `results/` and `analysis.all`; the phase plans
  for the testbed, benchmarks and analysis (plans 2-4) are not yet written, so the module
  layout under them is inferred.
- `[assumption]` `README.md` is the report of record for Part I/II results. It is not a
  planning document and is not stamped.
- `[assumption]` `docs/report.pdf` has not been read; the description of what it claimed comes
  from the README's correction section.

---

*Resolved since v1:* that no ablation cell had completed was an `[assumption]` inferred from
`evaluations/`; it is now `[observed]` against the full `runs/` listing.

*Resolved since v2:* whether the testbed grid had run was `[expected]`; it is now `[observed]`
— 170 runs completed, preserved at `deepracer/sweeps/void-revision5/` — and void as evidence
about H_obs.

*Resolved since v3:* v3 listed `analysis/phase2_testbed_results.py` and
`analysis/phase3_ablation_results.py` as the analysis entry points and `slurm/` as the array
directory; the repository has `phase2_testbed_results.py` and `phase2_ablation_results.py`, and
Revision 8 replaces all per-phase scripts for results with `python -m analysis.all` and
`slurm/` with `pace/`.
