# Observability and the Plateau — Study Design

**Date:** 2026-09-08 · **Status:** approved, pre-registration
**Supersedes:** `docs/specs/2026-08-29-plateau-ablation-design.md`, whose three-cell
single-seed ablation is absorbed here as cells C/A/B of a larger, multi-seed
confirmation stage. The pre-declared criteria in that document carry forward
**unchanged**; they were written before any data existed and are not revised here.

**Target output:** an arXiv preprint (cs.LG), plus a reproducible artifact repository.

---

## 1. Claim

The v1 training plateau was a **partial-observability failure** — the agent selected
among discrete speed tiers while structurally unable to observe its own speed — and the
reward rewrite credited with fixing it was largely incidental.

The general claim, which is the paper's reason to exist:

> When a change fixes a problem, the fix working is not evidence that the explanation
> attached to it was right. A confident, plausible, self-published causal diagnosis can be
> false, and there is a cheap protocol that catches this class of error before expensive
> experiments are designed around it.

## 2. Argument structure

Five moves. Each must be necessary; a move that could be deleted without weakening the
claim does not get compute.

1. **The original explanation is refuted analytically.** `analysis/phase0_reward_analysis.py`,
   no simulator, under one second. `[done]`
2. **Obvious alternatives are eliminated.** Training budget, learning rate, entropy
   coefficient. `analysis/phase1_plateau_telemetry.py`. `[done]`
3. **A mechanism is proposed that predicts the plateau's value, not merely its existence.**
   Episode length should pin at the distance to the first corner requiring deceleration,
   and should move when that corner moves.
4. **The mechanism is tested where it can be controlled** — the testbed (§4), where
   observability is a switch and 10 seeds per cell are affordable.
5. **The prediction is confirmed where it originally failed** — pre-registered DeepRacer
   cells (§5) whose expected outcomes are fixed in writing before they run.

Move 3 is what distinguishes this from an ablation. Showing that condition A trains better
than condition B is a comparison. Predicting where the plateau sits from track geometry,
and then relocating it deliberately, is a mechanism claim.

## 3. Hypotheses

- **H_obs (primary):** the plateau is caused by velocity being unobservable in a
  single-frame observation, under an action space that commands speed. Frame stacking
  resolves it by making velocity recoverable as a finite difference of positions.
- **H_reward (the report's claim, already refuted at the ordering level):** the plateau is
  caused by the v1 progress-rate reward. Retained as a testable factor because Phase 0
  refuted the *stated mechanism*, not the possibility that the reward change contributed.
- **H_capacity (nuisance, must be excluded):** stacking helps because it enlarges the
  observation and the network, not because it carries velocity information.

## 4. Testbed

A minimal racing MDP that manufactures the pathology on purpose at ~10^4 steps/second.

**Design requirements, each load-bearing:**

- **Speed carries inertia.** `v[t+1] = clip(v[t] + a(action))`. If the commanded tier were
  the speed, velocity would be fully determined by the last action and there would be no
  hidden state. Inertia is what makes velocity genuinely unobservable.
- **Observation is geometry only** — rays to the track boundary ahead, a function of
  position. This mirrors DeepRacer, where cameras and LIDAR report where the car is and
  never how fast it is going.
- **Termination is velocity-dependent** — exceeding a curvature-derived speed limit ends
  the episode, so a corner is survivable only if deceleration began earlier.
- **Actions are discrete speed tiers x steering**, mirroring the 15-action space.
- **Observability, frame depth, and inertia are configuration, not code paths.**

**One trainer for both environments.** The testbed uses the same PPO implementation as
DeepRacer (`src/run.py` core, extracted for shared import). A different algorithm in the
toy would confound every cross-environment comparison the paper makes.

**Ordering guard:** the DeepRacer confirmation cells and their predicted outcomes (§5) are
fixed in this document before the testbed sweep runs. The testbed may explain results; it
may not select which confirmations are attempted.

## 5. Experiments

### 5.1 Testbed grid

| # | Design | Seeds | Runs | What it decides |
|---|---|---|---|---|
| T1 | reward {v1 ratio, v2 absolute} x obs {k=1, k=4} | 10 | 40 | **The confound.** The exact 2x2 that commit `af4ee8b` changed jointly. Predicts a large observability main effect, a small reward main effect, no interaction. |
| T2 | k in {1,2,3,4}, v1 reward held | 10 | 40 | **Step vs. smooth.** A step at k=1→2 indicates information (one finite difference = velocity). A smooth curve in k indicates capacity, and refutes H_obs as stated. |
| T3 | k=1 + explicit velocity · k=4 shuffled · GRU at k=1 | 10 | 30 | **Mechanism vs. capacity.** Three routes to recovering velocity should all escape; shuffled stacking — identical input dimension and parameter count, temporal order destroyed — should not. Excludes H_capacity. |
| T4 | distance to first hard corner in {short, med, long}, k=1 | 10 | 30 | **The quantitative prediction.** Plateau length should equal steps-to-first-corner and track it as the corner moves. |
| T5 | inertia in {0, low, high} x k in {1,4} | 5 | 30 | **Falsification.** At inertia = 0 velocity ceases to be hidden state and the observability effect **must vanish**. Persistence of the k=1 deficit at inertia = 0 means the environment is rigged or the effect is an artifact. |

T5 exists because the standing objection to a purpose-built environment is that it was
designed to produce its own answer. The reply must be a pre-declared condition under which
the theory demands the effect disappear.

### 5.2 DeepRacer confirmation

`reInvent2019_wide`, **5 seeds**, 307,200 steps, v2 hyperparameters held constant
(lr 1.0e-4, ent_coef 0.015, gamma 0.99, lambda 0.95, clip 0.2).

| Cell | Reward | Frames | Role |
|---|---|---|---|
| C | v1 ratio | 1 | Control — reproduce the plateau. **Gate: no reproduction, no experiment.** |
| A | v1 ratio | 4 | Frame stacking |
| B | v2 absolute + racing line | 1 | Reward change |
| D | v1 ratio | 2 | The step prediction: D should match A, not fall between C and A |
| E | v1 ratio | 4, shuffled | Capacity control, carried from T3 |

**Pre-declared predictions.**

- **Under H_obs:** C reproduces the plateau; **A and D escape and are indistinguishable
  from each other**; **E does not escape**; B shows at most a small effect.
- **Under H_reward:** B escapes and A does not.
- **Under H_capacity:** E escapes alongside A, and D falls between C and A rather than
  matching A.
- **If no cell escapes**, H_obs and H_reward are both wrong for this environment, and the
  paper reports that outcome.

**Seed count is declared at 5 and analyzed once.** No extension to 7 seeds because 5 looked
marginal; optional stopping is the error class this paper is about.

### 5.3 Zero-compute prior check

Before any run: using waypoint geometry in `configs/racing_lines/`, compute the step index
of the first curvature-limited corner on `reInvent2019_wide` at v1's observed speeds, and
compare with the observed ~34-step ceiling. Agreement is prior confirmation at no cost;
disagreement weakens H_obs before a single PACE hour is spent, which is the point.

## 6. Evaluation and statistics

- **Primary endpoint per run:** mean episodic length over the final 10% of training steps.
  Declared in advance so the measurement point cannot be chosen after the fact.
- **Aggregation:** interquartile mean with stratified bootstrap 95% CIs across seeds
  (Agarwal et al., *Deep RL at the Edge of the Statistical Precipice*, NeurIPS 2021), not
  mean +/- std.
- **Effect reporting:** difference in IQM with CI, plus probability of improvement P(X > Y).
- **T1 interaction:** permutation test on the interaction contrast — assumption-light at
  n = 10 and pre-declared, so a null result cannot be reframed as a trend.
- **Multiplicity:** the confirmation-cell comparison family is fixed here and Holm-corrected.
  Anything outside it is labeled exploratory in the paper, in those words.
- **Curves:** per-seed traces visible behind every aggregate; no lone smoothed mean.
- **Carried forward unchanged** from the 2026-08-29 spec: plateau reproduced = every 30K-step
  bin's mean episodic length in [28, 42] with last-minus-first < 5 steps; escape (primary) =
  two consecutive bins with mean > 50; escape (secondary) = last-bin mean exceeds first-bin
  mean by > 15 steps; no-escape = neither met by 307,200 steps.

## 7. Infrastructure

Dependency order. Item 1 blocks all parallel execution.

0. **Measure native ICE throughput** with a 2,000-step cell-C run. Every budget estimate
   below is provisional until this exists. Rosetta measured 4-5 SPS; native x86 is expected
   to be materially higher, and the difference decides whether cells fit one walltime slot.
1. **Job-unique simulator port.** `packages/deepracer_gym/envs/deepracer_gym.py:28` and
   `scripts/start_deepracer.sh` both derive the port from `hash($USER)`, so concurrent jobs
   from one account collide. Introduce `DR_GYM_PORT`, defaulting to a hash of the SLURM job
   ID when present and falling back to current behavior otherwise.
2. **SLURM array submission with requeue.** Array index → (cell, seed); automatic requeue on
   walltime, resuming from full state. `run.py`'s resume path already restores agent,
   optimizer, step counters, and LR-anneal position, and refuses to resume across a
   `DR_NUM_FRAMES` or budget change.
3. **Extract the PPO core** for shared import by both environments. This is also where
   `src/run.py` (439 lines: loop, GAE, ZMQ recovery, checkpointing) is split along its seams.
4. **Testbed package** — gymnasium environment, geometry generator, configuration surface for
   observability, inertia, and frame depth.
5. **Seed-aggregation analysis** — IQM, stratified bootstrap, performance profiles, extending
   the existing `analysis/phase*` pattern.
6. **Frame-shuffle variant** for cell E and T3, implemented as a wrapper so ordered and
   shuffled stacking share one code path and cannot diverge in input dimension.

## 8. Environment

PACE **ICE**. Short walltime and a concurrent-job cap, so cells must be requeue-safe and
seeds are the parallel axis. The simulator container runs natively on x86 under Apptainer;
`scripts/start_deepracer.sh` already detects ICE. No cost.

Archived PACE runs from the original project remain reference context, never controls. Cell C is
the in-experiment baseline, so every conclusion rests on comparisons within this study on
identical hardware.

## 9. Scope

**In:** the five moves of §2, the testbed grid, the five confirmation cells, the statistics
of §6, and the infrastructure of §7.

**Out, deliberately:**

- **Part I/II results become background, not evidence.** The curriculum and transfer results
  (including the -14.8 catastrophic-forgetting observation on Head-to-Bot/wide) are n = 5 at a
  single seed. They motivate the investigation and appear with that limitation stated; they
  support no claim in the paper. Promoting them would repeat the error the paper is about.
- **Transfer/forgetting mitigations** (EWC, replay, adapters). A separate study.
- **A second full environment beyond the testbed.** The testbed already provides the
  cross-environment check the generality objection requires.
- **Continuous control, new tracks, new race types.**

## 10. Risks

- **The testbed does not reproduce the pathology.** Then H_obs is wrong, and the paper
  reports that — the same discipline it argues for, applied to itself.
- **Cell C does not reproduce.** The gate stops the confirmation stage. Reportable as a
  platform- or configuration-dependent plateau.
- **The testbed absorbs the project.** Mitigated by the §4 ordering guard and by a hard rule:
  no testbed variant is added after the sweep begins.
- **ICE queue and walltime.** Costs calendar time, not results, given requeue-safe resume.
- **Emulated/containerized simulator instability.** Existing ZMQ retry-plus-restart,
  checkpoints every five updates, and full-state resume.
- **Novelty.** Frame stacking as a velocity fix dates to DQN (2015) and is not the
  contribution. The contribution is the diagnosis: a confident causal explanation was wrong,
  and a cheap protocol catches that class of error. The paper must state this plainly rather
  than oversell the mechanism.

## 11. Paper structure

1. A fix that worked and an explanation that did not
2. Setting: DeepRacer, the v1→v2 confound
3. Analytic refutation without a simulator (Phase 0)
4. Elimination of budget and hyperparameters (Phase 1)
5. The observability hypothesis and its quantitative prediction
6. Controlled evidence: the testbed
7. Pre-registered confirmation in DeepRacer
8. The diagnostic protocol, generalized
9. Limitations and what would have falsified this

## 12. Definition of done

- [ ] Zero-compute geometry check run and reported, whichever way it comes out
- [ ] Testbed built, and T1-T5 executed at declared seed counts
- [ ] ICE throughput measured; port and array infrastructure working
- [ ] Cell C run; plateau reproduced, or the confirmation stage abandoned at the gate
- [ ] Cells A, B, D, E run at 5 seeds each (only if C reproduces)
- [ ] Analysis returns a verdict against the criteria of §6 with no post-hoc endpoint changes
- [ ] Preprint states which pre-declared outcome occurred, including outcomes that refute H_obs
- [ ] Artifact repository reproduces every figure from committed configs and seeds

Done is a stated verdict, not a confirmation. "The testbed shows no observability effect"
and "cell C fails to reproduce" are complete outcomes, and this document says so before any
of them has run.
