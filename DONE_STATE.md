# DONE_STATE — DeepRacer PPO

> **Done-state version:** 3 · **Last synchronized:** 2026-09-09
> **Plan of record:** `docs/specs/2026-09-08-observability-plateau-study-design.md` (external, read-only).
> Supersedes the 2026-08-29 ablation design, whose cells and pre-declared criteria it absorbs.
> `README.md` carries the completed Part I/II results and the reward correction.

<!-- done-state-sync
docs/specs/2026-09-08-observability-plateau-study-design.md 404d750bc2cab883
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
with the recovery was largely incidental `[hypothesis]`.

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
  ══════════ TIER 1 · TESTBED  (fast, controlled, ~10^4 SPS) ══════════
   Minimal racing MDP that manufactures the pathology on purpose. Fourth-
   generation configuration `[observed]` (`testbed/env.py::TestbedConfig`,
   spec §0 Revisions 2/3/6): inertia=0.96, length=400, first_corner_at=100,
   max_episode_steps=400 — each value corrects a validity failure the
   previous generation's designer reasoned about but did not measure (§13).
     v[t+1] = clip(v[t] + a(action))        ← inertia makes velocity HIDDEN STATE
     obs    = rays to track boundary        ← geometry only: position, never speed
     term   = speed > curvature limit       ← corners survivable only if you slowed early
     cap    = max_episode_steps truncates   ← without it, dawdling was the optimum (§13)
     switches: velocity-in-obs · frame depth k · inertia · corner distance · step cap
     gate   : §5.0 instrument validity — a hand-written blind policy AND a
              blind policy TRAINED to convergence must both crash at a
              non-zero rate before any cell counts as evidence
     endpoint: FINISH RATE (testbed tier's own primary endpoint — mean
               episodic length inverted meaning once episodes truncate, §12)
                                  │
                                  │  same PPO implementation
                                  ▼
  ══════════ TIER 2 · DEEPRACER  (slow, realistic, ~5-50 SPS) ══════════
  ┌─────────────── SIMULATOR (Apptainer, PACE ICE, ZMQ) ──────────────┐
  │  AWS DeepRacer sim · linux/amd64 · native x86, no emulation       │
  └───────────────┬───────────────────────────────────────────────────┘
                  │  env.step / env.reset wrapped in retry + restart
                  ▼
  OBSERVATION  k stacked frames × [ stereo 2×120×160 grayscale | LIDAR 64 beams ]
               k=4 → 153,856 elements · k=2 → 76,928 · k=1 → 38,464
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

  ══════════ SHARED PPO CORE (one implementation, both tiers) ══════════
   lr 1e-4 annealed · γ 0.99 · λ 0.95 · clip 0.2 · 512-step rollouts
   4 epochs · minibatch 128 · grad-norm 0.5 · checkpoint every 5 updates
                     │
                     ▼
  ══════════ EXECUTION · PACE ICE ══════════
   SLURM array: index → (cell, seed) · job-unique sim port · requeue on
   walltime, resuming full state (agent, optimizer, counters, LR anneal)
                     │
                     ▼
  ══════════ ANALYSIS ══════════
   Phase 0  reward-behaviour ranking, NO SIMULATOR, <1s   → refuted the report
   Phase 1  plateau telemetry                             → ruled out budget + hypers
   Phase 2  testbed grid T1–T5, 10 seeds                  → completed (170 runs, 2M
            steps each); void as evidence about H_obs — crash_rate 0.00-0.01 in every
            cell (§12); rerun on the corrected 4th-generation instrument outstanding
   Phase 3  DeepRacer cells C/A/B/D/E, 5 seeds            → pre-registered confirmation
                     │
                     ▼
   IQM + stratified bootstrap CIs → figures → preprint
```

The two-tier structure is the design's central decision. DeepRacer gives roughly five runs a
week; searching for a mechanism there is unaffordable, and any result would rest on seed
counts too small to support a causal claim. The testbed inverts the economics: the mechanism
is established where 10 seeds per cell cost minutes, and DeepRacer becomes the place where
**pre-registered predictions are confirmed**, not the place where hypotheses are discovered.

## 4. Technical inventory

| Layer | Choice | Why |
|---|---|---|
| RL algorithm | PPO with GAE, one implementation shared by both tiers | on-policy, stable; a second algorithm in the testbed would confound every cross-tier comparison |
| Framework | PyTorch | |
| Encoder | custom asymmetric CNN (`transforms.py`) | cameras carry texture, LIDAR carries geometry; one MLP learning that split from data wastes capacity |
| Testbed | custom gymnasium environment | velocity observability, inertia, frame depth, corner distance and the episode step cap must be switches, not code paths |
| Simulator | AWS DeepRacer sim, Apptainer, ZMQ transport | Intel-only image; runs natively on PACE |
| Compute | PACE ICE (GT instructional cluster) | free, native x86, seeds run in parallel |
| Scheduling | SLURM job arrays with requeue-on-walltime | ICE walltime is shorter than a full cell |
| Config | `configs/hyper_params.yaml`, per-race-type reward modules, `DR_NUM_FRAMES` | |
| Racing lines | precomputed apex/inside/outside waypoint labels | `scripts/compute_racing_lines.py` |
| Statistics | IQM + stratified bootstrap CIs, permutation test for interaction | few-seed RL comparisons; Agarwal et al., NeurIPS 2021 |
| Logging | TensorBoard run dirs; per-session SPS recorded | |
| Analysis | `analysis/phase{0,1,2,3}_*.py`, pure Python | |

## 5. Repository and code organization

```
deepracer/
  src/ppo_core.py      PPO loop, GAE, checkpointing — environment-agnostic, shared
  src/run.py           DeepRacer entry: ZMQ crash recovery, full-state resume
  src/agents.py        PPOAgent — actor/critic over the shared encoder
  src/transforms.py    EncodeObservation, frame stacking (DR_NUM_FRAMES-driven),
                       ordered and shuffled stacking through one wrapper
  src/utils.py         env construction, seeding, eval, demo recording
  testbed/             minimal racing MDP: geometry generator, inertia dynamics,
                       observability/frame-depth/corner-distance/step-cap
                       configuration, plus:
                         sweep.py               T1-T5 grid runner (spec §5.1),
                                                 resumable per (cell_id, seed) —
                                                 a run whose result file already
                                                 exists is skipped, not retrained
                         reference_policies.py  hand-written blind policy for
                                                 the §5.0 validity gate's
                                                 necessary-but-insufficient check
                         recurrent_policy.py    GRU policy, T3's third route to
                                                 recovering velocity
  configs/             reward_function.py (TT v2) · _oa.py · _h2b.py ·
                       racing_lines/ · hyper_params.yaml
  slurm/               array submission, index → (cell, seed), requeue wrapper
  part1_train.py       curriculum: wide → track → Vegas
  part2_train.py       warm-start + reward swap + fine-tune
  evaluations/         per-cell progress and lap-time JSON
  sweeps/              T1-T5 raw output: <experiment>/<cell_id>__seed<seed>.json,
                       verdict.txt (the aggregated verdict, §12)
  plots/ demos/ checkpoints/ runs/ logs/
analysis/
  phase0_reward_analysis.py   behaviour ranking; no simulator, <1s
  phase1_plateau_telemetry.py binned episode-length / progress trajectories
  phase2_testbed_results.py   T1–T5 aggregation: IQM, bootstrap, interaction test
  phase3_ablation_results.py  DeepRacer verdict against the pre-declared criteria
  reward_v1.py                the original reward, recovered from git history
docs/
  specs/2026-09-08-observability-plateau-study-design.md   the plan of record
  specs/2026-08-29-plateau-ablation-design.md              superseded, kept intact
  paper/                                                   preprint source and figures
  report.pdf · slides.pptx · demo-video.mp4                original write-up
```

`analysis/reward_v1.py` being *recovered from git history* rather than reconstructed matters:
the whole Phase 0 argument depends on ranking behaviours under the reward that actually
trained, not a paraphrase of it.

## 6. Development and runtime environment

**PACE ICE**, Georgia Tech's instructional cluster. Native x86, so the simulator container
runs under Apptainer without emulation; `scripts/start_deepracer.sh` already detects ICE and
builds the `.sif`. Free, so the binding constraints are walltime and the concurrent-job cap,
not cost.

Two consequences shape the infrastructure:

- **Cells outlive a walltime slot,** so every run is requeue-safe. Full-state resume restores
  agent, optimizer, step counters and LR-anneal position into the original TensorBoard run
  dir, with guards that **refuse** to resume across a `DR_NUM_FRAMES` or step-budget change.
- **Seeds are the parallel axis,** which requires a job-unique simulator port. The shipped
  harness derives it from `hash($USER)` (`packages/deepracer_gym/envs/deepracer_gym.py:28`
  and `scripts/start_deepracer.sh`) `[observed]`, so concurrent jobs from one account collide
  on one port. The finished system derives it from the SLURM job ID.

Native ICE throughput is **unmeasured** `[assumption]`; the local Mac under Rosetta measured
4–5 SPS `[observed]` (2026-08-29 design, Infrastructure). Measuring it is the first task in
the plan of record, because every budget estimate depends on it.

**Platform confound, and how it is handled.** Archived original project runs were on PACE CPU; some
2026 sessions ran on Mac/MPS. Rather than chase parity, cell C is an **in-experiment
control**: all cells share hardware, resources and seeds within this study, and no conclusion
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
leaving **frame stacking and the reward changes confounded**. That is what the study
separates.

## 8. The study

### Hypotheses

- **H_obs (primary)** `[hypothesis]`: the plateau is caused by velocity being unobservable in
  a single-frame observation under an action space that commands speed. Frame stacking
  resolves it by making velocity recoverable as a finite difference of positions.
- **H_reward** `[hypothesis]`: the reward change caused the recovery. Phase 0 refuted the
  report's *stated* mechanism, not the possibility that the reward contributed.
- **H_capacity (nuisance, must be excluded)** `[hypothesis]`: stacking helps because it
  enlarges the observation and network, not because it carries velocity.

### The quantitative prediction

Not "observability matters" but: **episode length pins at the distance to the first corner
requiring deceleration, and moves when that corner moves** `[expected]`. Predicting the
plateau's *value* — rather than its existence — is what makes this a mechanism claim instead
of a comparison. A zero-compute version is checkable from waypoint geometry already in
`configs/racing_lines/` before any run.

### Instrument-validity gate (spec §5.0)

No testbed cell runs until this passes, and it is re-checked whenever any environment
parameter changes. A **hand-written blind reference policy** — velocity excluded, single
frame, no memory, "brake if any ray shows the corner, else full speed" — must fail: crash on a
majority of 20 seeds, finish rate near zero.

That check alone is **not sufficient** `[observed]` (`docs/findings/2026-09-08-testbed-validity.md`
F4): the completed 170-run grid (§12) found that a hand-written policy crashing 20/20 does not
stop a **trained** policy from finding a third option the check cannot express — dawdling just
under the corner's limit speed, never crashing, mostly running out of clock. The finished gate
therefore has two parts: the hand-written check, retained as necessary but insufficient, plus a
requirement that a **blind policy trained to convergence** must still crash at a materially
non-zero rate. A non-zero blind-arm crash rate is additionally an **interpretation
precondition**: no T-arm verdict may be read as evidence about H_obs from a grid where nothing
crashed.

### Tier 1 — testbed grid

Current configuration `[observed]` (`testbed/env.py::TestbedConfig`): `inertia=0.96`,
`length=400`, `first_corner_at=100`, `max_episode_steps=400`. Each value is the fourth attempt
at an invariant that failed measurement three times over (§13) — inertia 0.75 left braking
irrelevant against the sensor horizon; inertia 0.96 alone left the corner too close for the car
to be at speed when it arrived; a 500-step cap left 40% slack for a trained policy to dawdle
through without crashing.

**Training budget: 2,000,000 steps per run** `[observed]` (`deepracer/sweeps/verdict.txt`),
set from a 3-seed, 1.2M-step calibration showing no arm converges under a pre-declared
window-stability criterion and the slowest arm (a GRU policy) does not escape before ~900K
steps. A 500,000-step robustness check runs alongside T1; the two budgets must agree or the
divergence is itself reported.

| # | Design | Seeds | What it decides |
|---|---|---|---|
| T1 | reward {v1, v2} × obs {k=1, k=4}, at 2M and 500K steps | 10 × 2 budgets | **The confound**, crossed properly. Predicts a large observability main effect, small reward effect, no interaction `[expected]` |
| T2 | k ∈ {1,2,3,4} | 10 | **Step vs. smooth.** A step at k=1→2 means information (one finite difference = velocity); a smooth curve means capacity, refuting H_obs as stated |
| T3 | explicit velocity · k=4 shuffled · GRU at k=1 | 10 | **Mechanism vs. capacity.** Three routes to velocity should all escape; shuffled stacking — same input dimension, same parameters, order destroyed — should not. Excludes H_capacity |
| T4 | `first_corner_at` ∈ {100, 150, 200}, k=1 (blind) | 10 | **The quantitative prediction.** Mean crash position should track `first_corner_at` with slope ~1 |
| T5 | inertia ∈ {0, 0.75, 0.96} × k ∈ {1,4} | 5 | **Falsification, as a margin dose-response** (revised from a single point). The predictor is the braking-to-horizon margin, not inertia directly: braking costs 1.92 of an 8-cell sensor horizon at inertia 0.75 `[observed]`, so the effect must be absent at **both** 0 and 0.75 and present only at 0.96 |

The two tiers decide on **different primary endpoints** (spec §0 Revision 3). The testbed's is
**finish rate** — the fraction of episodes reaching the end of the track within
`max_episode_steps`, monotone in performance and immune to a length inversion the step cap
introduced: capping episodes to fix an earlier dawdling optimum made observable runs get
*shorter* while blind runs converged to *idling at the cap* — longer meaning worse, the
opposite of what episode length means once DeepRacer episodes end on crash (§12 Superseded).
Mean episodic length is still reported for the testbed as a descriptive statistic; it decides
nothing there. DeepRacer's primary endpoint is unchanged — mean episodic length over the final
10% of training steps.

T5 exists because the standing objection to a purpose-built environment is that it was
designed to produce its own answer. The reply has to be a pre-declared condition under which
the theory demands the effect disappear.

### Tier 2 — DeepRacer confirmation

`reInvent2019_wide`, **5 seeds**, 307,200 steps, v2 hyperparameters held constant.

| Cell | Reward | Frames | Role |
|---|---|---|---|
| C | v1 ratio | 1 | Control — reproduce the plateau. **Gate: no reproduction, no experiment** |
| A | v1 ratio | 4 | Frame stacking |
| B | v2 absolute + racing line | 1 | Reward change |
| D | v1 ratio | 2 | The step prediction: D should match A, not fall between C and A |
| E | v1 ratio | 4, shuffled | Capacity control |

Under H_obs: C reproduces; A and D escape and are indistinguishable; E does not; B shows at
most a small effect `[expected]`. Under H_reward: B escapes and A does not. Under H_capacity:
E escapes with A and D falls between C and A. If no cell escapes, both H_obs and H_reward are
wrong for this environment and the paper says so.

**Ordering guard:** the confirmation cells and their predicted outcomes are fixed in the plan
of record *before* the testbed sweep runs. The testbed may explain; it may not select what
gets confirmed.

**Seed count is declared at 5 and analyzed once.** No extension to 7 because 5 looked
marginal — optional stopping is the error class this paper is about.

### Pre-declared criteria

Carried forward **unchanged** from the 2026-08-29 design `[observed]`, written before any
data existed:

- **Plateau reproduced (C):** every 30K-step bin's mean episodic length in [28, 42], and
  last-bin minus first-bin < 5 steps. The archived v1 run sat at 34.1 → 35.3 over 300K.
- **Escape, primary:** two consecutive bins with mean episodic length > 50. The archived v1
  run never exceeded ~36 in any bin.
- **Escape, secondary (trend):** last-bin mean exceeds first-bin mean by > 15 steps (~45%);
  the archived v2 run met this by ~200K.
- **No-escape:** neither met by 307,200 steps.

Equally pre-declared, and applied to each tier's own primary endpoint (mean episodic length for
DeepRacer, finish rate for the testbed — see above): **aggregation** is IQM with stratified
bootstrap 95% CIs; **effects** are reported as IQM differences with CIs plus P(X > Y); the
**T1 interaction** is a permutation test on the interaction contrast; the comparison family is
fixed and Holm-corrected, and anything outside it is labeled exploratory in those words.

## 9. Trade-offs

- **Two tiers rather than DeepRacer alone.** Buys seed counts, a properly crossed 2×2, and an
  answer to the generality objection; costs a new environment and the risk that the toy
  absorbs the project, held off by the ordering guard.
- **A purpose-built testbed rather than a standard benchmark.** The pathology has to be
  manufacturable on demand, which no off-the-shelf environment offers; costs external
  validity, bought back by T5 and by the DeepRacer tier.
- **One PPO implementation across both tiers.** Removes the algorithm as a confound; costs a
  refactor of `src/run.py`.
- **PACE ICE over local Mac.** Native x86, parallel seeds, $0; costs walltime fragmentation
  and requires the port fix.
- **Five seeds in DeepRacer, ten in the testbed.** Honest about what each tier can afford;
  five is still few, and the paper says so rather than implying otherwise.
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
has been run and surfaced two issues, both fixed `[observed]` (commit `f868ea5`).

Robustness machinery, load-bearing under a simulator that fails often: ZMQ retry-plus-restart
around `env.step`/`env.reset`; checkpoints every five PPO updates; full-state resume; guards
refusing resume across a frame-count or budget change; one Ctrl+C stopping cleanly at the
next update boundary.

The encoder input-dim risk is closed rather than mitigated: `DR_NUM_FRAMES` drives every
derived shape at import, verified at 1 and 4 frames (observation 38,464 vs 153,856) with
tests passing `[observed]` (2026-08-29 design §Risks). The finished system extends this to
k = 2 and to the shuffled variant, which shares one wrapper with ordered stacking so the two
cannot diverge in input dimension.

## 11. Outputs and artifacts

- **The preprint** (`docs/paper/`) — arXiv, cs.LG
- **`analysis/phase0_reward_analysis.py`** — the refutation, reproducible in under a second
- **`analysis/phase1_plateau_telemetry.py`** — budget and hyperparameter elimination
- **`analysis/phase2_testbed_results.py`** — the controlled mechanism evidence
- **`analysis/phase3_ablation_results.py`** — the mechanical verdict on the confirmation cells
- **`testbed/`** — the environment, reusable by anyone testing an observability hypothesis
- **`deepracer/sweeps/`** — the raw T1–T5 grid output: 170 per-run JSON records and
  `verdict.txt`, the aggregated verdict against the pre-declared criteria
- **`README.md`** — results, the correction, and the method
- **`evaluations/`, `plots/`, `demos/`** — per-cell metrics, figures, recorded episodes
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

**The testbed grid has run; no DeepRacer confirmation cell has.** `deepracer/runs/`
contains only Part I/II run dirs and `evaluations/` only their outputs — cells C/A/B/D/E have
not executed `[observed]`. The testbed's T1–T5 grid, by contrast, completed in full: 170 runs
at 2,000,000 steps each, recorded under `deepracer/sweeps/` `[observed]`
(`deepracer/sweeps/verdict.txt`). Its result is not usable evidence about H_obs — see "The
testbed grid: void as evidence" below. It ran under the instrument's third configuration
(`max_episode_steps=500`); the environment now carries the corrected fourth configuration
(`max_episode_steps=400` `[observed]`, `testbed/env.py`), and a rerun on it is outstanding. The
DeepRacer runner, resume path, frame-count plumbing and verdict script for the C/A/B/D/E design
exist and are smoke-tested.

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
`MU_RANGE` and `SPEED_TIERS` were not widened to search for agreement.

**The testbed grid completed and is void as evidence about H_obs** `[observed]`
(`deepracer/sweeps/verdict.txt`). `crash_rate` was 0.00–0.01 in every cell of every
experiment; the pathology the testbed exists to manufacture — crashing at a corner the agent
could not slow for — did not occur once. `mean_len` sat at 483–499 against the then-current
500-step cap in every arm, so every cell was decided by whether the agent beat the clock, not
by whether it could anticipate a corner. Mechanism: the §5.0 hand-written gate crashes 20/20
because it drives flat out, but a **trained** policy found a third option the gate cannot
express — dawdle just under the corner's limit speed — and the 500-step cap against a 358-step
fastest traverse left 40% slack, enough for that to nearly finish without ever being at risk.

Consequence: **T1's null, T2's flat curve in `k`, and T5's absent effect are void as evidence
about H_obs** `[observed]` — they say only that in a task where nobody crashes, frame depth
does not matter. **T3's effects are real but off-target**: `explicit_velocity_k1` reaches IQM
finish rate 0.857 against a 0.288 blind baseline (`absolute_k1`, T1) — a genuine effect, but on
finishing in time, not on shedding speed for a corner — and it does **not** exclude H_capacity,
because `shuffled_k4` (0.672) escapes too, contradicting the pre-declared prediction that
shuffled stacking would not escape. **T4 is structurally untestable** at this configuration:
only one seed crashed at all (`first_corner_at=100`, crash position 102.0), with zero crashes
at 150 and 200, so there is not enough crash-position data to fit the predicted regression of
crash position on corner distance.

**Training-budget calibration** `[observed]` (spec §0 Revision 5): a 3-seed, 1.2M-step
calibration run found no arm converges under the pre-declared "three consecutive windows
moving < 0.05" criterion, and the slowest arm (a GRU policy) escaped to a 1.00 finish rate in
only one of three seeds, not before ~900K steps. The production budget was set to 2,000,000
steps on that evidence. A 500,000-step robustness check run alongside T1 agrees with the 2M
verdict — both PARTIAL against the pre-declared prediction `[observed]` — though per the
crash-rate finding above, neither budget's T1 verdict bears on H_obs.

**Fix, pre-registered** (spec §0 Revision 6): `max_episode_steps` moved 500 → 400 (12% slack
over the fastest traverse, against 40% before), the §5.0 gate was extended to require a trained
agent, and a non-zero blind-arm crash rate became an explicit precondition for reading any
T-arm verdict as evidence about H_obs. All three are part of the finished instrument (§8); the
grid above has not yet been rerun against them.

### Superseded

**Superseded (2026-09-08):** the 2026-08-29 design ran three cells (C/A/B) at a single seed
on a local Mac under Rosetta, on the reasoning that cloud cost and queueing were not worth
it and that internal consistency across cells substituted for statistical power. PACE ICE
access removed the cost argument, and single-seed cells cannot support the causal claim the
paper makes. Cells C/A/B survive unchanged inside a five-cell, five-seed design; the
pre-declared criteria survive verbatim.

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

**Superseded (2026-09-09, spec Revision 6):** the completed 170-run grid showed the instrument
had failed a third time — see "The testbed grid: void as evidence" above. `max_episode_steps`
moved 500→400 and the §5.0 gate was extended to require a trained agent, per that section.

### Expected

- Cell C **reproduces the plateau** under the pre-declared criteria `[expected]`. If it does
  not, the confirmation stage stops at the gate by design.
- Under H_obs, **A and D escape, E does not, B shows at most a small effect** `[expected]`.
- In the testbed, **the k=1→2 improvement is a step, not a smooth curve in k** `[expected]`.
  T2's completed run found neither pattern cleanly — a mixed, non-monotone set of per-transition
  CIs `[observed]` (`deepracer/sweeps/verdict.txt`) — but per "The testbed grid: void as
  evidence" above, that result does not bear on H_obs, and the prediction remains open pending a
  rerun on the corrected instrument.
- The plateau's *value* tracks the distance to the first deceleration-requiring corner
  `[expected]` — live for the testbed tier, where the crash model is defined by construction.
  Its DeepRacer-geometry operationalization has already been tested and did not hold: the
  friction/curvature sweep on `reInvent2019_wide` (see "Observed — the investigation" above)
  found no limiting corner at all for any swept (cruise, mu), so that specific operationalization
  found no value to compare against the observed 34 steps. Its testbed-tier operationalization
  (T4) ran in the completed grid but was **structurally untestable**: with crash rate near zero
  there was no crash-position data to regress `[observed]`, and the prediction remains open
  pending a rerun on the corrected instrument.

## 13. Failure modes and limitations

- **The testbed may not reproduce the pathology.** Then H_obs is wrong, and the paper reports
  that — the discipline it argues for, applied to itself.
- **Three testbed redesigns, each caught only by measurement, not reasoning** `[observed]`
  (`docs/findings/2026-09-08-testbed-validity.md`, spec §0 Revisions 2/3/6). Revision 1's
  design reasoned about braking distance at inertia 0.75 and missed that 1.92 of 8
  sensor-horizon cells left velocity hidden but irrelevant — a memoryless policy survived
  everything. Revision 2 raised inertia to 0.96 on the same kind of reasoning and missed that
  the corner (cell 40) arrived before the car was up to speed — braking from 1.07 m/s was still
  easy (found writing Revision 3). Revision 3's own gate tested only a hand-written, flat-out
  reference policy and missed that a trained policy could dawdle just under the corner's limit
  speed rather than crash (found writing Revision 6). Each check tested a property the designer
  reasoned about rather than what a trained agent actually does, and each gap surfaced only when
  something measured it — the same class of error the paper's central claim describes, found
  inside the instrument built to demonstrate it. It belongs in the write-up as a finding, not
  smoothed over.
- **Cell C may not reproduce.** The gate stops the confirmation stage; reportable as a
  platform- or configuration-dependent plateau.
- **Five seeds is still few.** IQM with bootstrap CIs is honest about interval width; it does
  not manufacture power.
- **A purpose-built environment invites the charge that it was built to give this answer.**
  T5 is the pre-declared answer to that charge, not a rebuttal written afterwards.
- **Frame stacking as a velocity fix is not novel** — DQN did it in 2015. The contribution is
  the diagnosis and the protocol, and the paper must say so plainly rather than oversell the
  mechanism.
- **The Phase-0 v2 column uses the no-racing-line fallback** and is not faithful to the
  trained configuration.
- **Original project results are n = 5 at one seed** `[observed]` and carry no interval.
- **Throughput drift across sessions** (queue, node, thermals). Logged per session; learning
  dynamics per step are unaffected by wall-clock speed.
- **DeepRacer is a simulator.** Nothing here transfers to a physical vehicle.

## 14. Reproducibility

```bash
python analysis/phase0_reward_analysis.py      # refutation; no simulator, <1s
python analysis/phase1_plateau_telemetry.py    # budget/hyperparameter elimination

python -m testbed.sweep --experiment T1        # testbed; CPU only, no simulator
                                                # (--experiment all runs T1-T5; --tag
                                                # names the T1 budget-robustness variant)
python analysis/phase2_testbed_results.py

# DeepRacer tier — PACE ICE, Apptainer
sbatch slurm/ablation_array.sbatch             # cells × seeds as an array job
python analysis/phase3_ablation_results.py     # verdict vs. pre-declared criteria
```

Every figure in the preprint rebuilds from committed configs and seeds. The analysis and
testbed tiers reproduce on any machine with Python; only the DeepRacer tier needs the
simulator container and an x86 host.

## 15. Operationalization

None, and none is appropriate. The transferable output is the **protocol**, not the agent:

1. When a fix works, state the explanation as a separate, testable claim.
2. Try to refute it with the cheapest instrument that could — analysis before simulation.
3. Eliminate the obvious alternatives before designing an expensive experiment.
4. Where the mechanism can be controlled, control it; where it originally failed, confirm it.
5. Write the predictions down, with the seed count and the endpoint, *before* running.

## 16. Definition of done

- [x] Part I curriculum trained and evaluated across three tracks `[observed]`
- [x] Part II adaptation across two race types × three tracks, with baselines `[observed]`
- [x] The original reward diagnosis tested and its refutation published (Phase 0) `[observed]`
- [x] Training budget and hyperparameters eliminated (Phase 1) `[observed]`
- [x] Study pre-registered with hypotheses, predictions, seed counts and endpoints fixed in
      advance `[observed]` (`docs/specs/2026-09-08-...`)
- [x] Zero-compute geometry check run and reported, whichever way it comes out `[observed]`
- [ ] Native ICE throughput measured; job-unique port and SLURM array infrastructure working
- [x] Shared PPO core extracted; testbed built against it `[observed]`
      (`docs/findings/2026-09-08-testbed-validity.md`: PPO extraction bit-for-bit
      behaviour-preserving, `tests/test_ppo_core.py`)
- [x] Testbed grid T1–T5 executed at declared seed counts `[observed]` — 170 runs at
      2,000,000 steps, run on the instrument's third configuration
      (`max_episode_steps=500`); **void as evidence about H_obs** (§12) and must be rerun
      on the corrected fourth configuration (`max_episode_steps=400`, now in place
      `[observed]`, `testbed/env.py`) before any verdict counts
- [ ] **Instrument-validity gate (§5.0) passes on a *trained* agent**, not merely the
      hand-written reference policy — the hand-written check alone passed while a trained
      blind policy still avoided crashing across the whole completed grid (§12)
- [ ] **Non-zero blind-arm crash rate confirmed** as a precondition before any T-arm verdict
      is read as evidence about H_obs — not yet met (`crash_rate` 0.00–0.01 `[observed]` in
      every cell of the completed grid)
- [ ] Cell C run at 5 seeds; plateau reproduced, or the confirmation stage abandoned at the gate
- [ ] Cells A, B, D, E run at 5 seeds each (only if C reproduces)
- [ ] Analysis returns a verdict against §8's criteria with no post-hoc endpoint changes
- [ ] Preprint states which pre-declared outcome occurred, including outcomes refuting H_obs
- [ ] Artifact reproduces every figure from committed configs and seeds

Done is a stated verdict, not a confirmation. "The testbed shows no observability effect",
"cell C fails to reproduce", and "no cell escapes" are all complete outcomes, and this
document says so before any of them has run.

## Assumptions

- `[assumption]` Native x86 throughput on PACE ICE is materially higher than the 4–5 SPS
  measured under Rosetta, but it is **unmeasured**. Cell walltimes, requeue counts and the
  feasibility of 25 concurrent DeepRacer runs all depend on it. First task in the plan.
- `[assumption]` ICE's concurrent-job cap and per-job memory allow enough simultaneous
  simulator instances for seeds to run in parallel. Not yet checked against `qlimits`.
- `[assumption]` `README.md` is the report of record for Part I/II results. It is not a
  planning document and is not stamped.
- `[assumption]` `docs/report.pdf` has not been read; the description of what it claimed comes
  from the README's correction section.

---

*Resolved since v1:* that no ablation cell had completed was an `[assumption]` inferred from
`evaluations/`; it is now `[observed]` against the full `runs/` listing.

*Resolved since v2:* whether the testbed grid had run was `[expected]` (§8's design existed,
nothing had executed); it is now `[observed]` — 170 runs completed at `deepracer/sweeps/` —
but the completed grid turned out to be void as evidence about H_obs (§12), which is itself
the headline finding this sync exists to record.
