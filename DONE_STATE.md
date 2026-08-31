# DONE_STATE — DeepRacer PPO

> **Done-state version:** 1 · **Last synchronized:** 2026-08-30
> **Plan of record:** `docs/specs/2026-08-29-plateau-ablation-design.md` (external, read-only).
> `README.md` carries the completed Part I/II results and the reward correction.

<!-- done-state-sync
docs/specs/2026-08-29-plateau-ablation-design.md b37c7824254cbc4e
-->

**Evidence tags.** `[observed]` = measured in this repository, source named. `[expected]` =
a prediction not yet tested. `[hypothesis]` = the open question under test. `[assumption]` =
inferred while writing this document; all listed at the end. No number here is untagged.

---

## 1. Project summary

A vision-based reinforcement-learning agent — PPO trained end to end from stereo cameras and
LIDAR in the AWS DeepRacer simulator — across three race types (Time-Trial, Object-Avoidance,
Head-to-Bot) and three tracks, plus a curriculum-transfer study of how well a Time-Trial
policy adapts to the other two.

It began as an earlier DeepRacer project and has become something more useful: **a documented
investigation into why the original agent plateaued, in which the original report's own
explanation is refuted by reproducible analysis.** The finished project is therefore two
things at once — a working PPO racing agent with honestly reported results, and a
pre-registered ablation that answers what actually caused the plateau.

The audience is anyone reading the write-up: a reviewer of the original project, or a reader
interested in how a plausible-sounding reward-shaping diagnosis can be wrong and how to find
out.

## 2. Problem and motivation

Three problems stack.

**The racing problem.** Learn a control policy from a 153,856-element raw observation with no
state estimator, selecting among 15 discrete steering/throttle actions, on tracks that punish
carrying too much speed into a corner.

**The transfer problem.** Time-Trial, Object-Avoidance and Head-to-Bot share dynamics but not
objectives. Does a Time-Trial policy warm-start the others, or does fine-tuning destroy what
it learned?

**The diagnosis problem, which is the interesting one.** v1 training plateaued at ~12.7%
progress with episodes pinned near 34 steps. The original report attributed this to reward
misspecification — a progress-per-step ratio that "silently rewards crashing." Changing the
reward did fix it, which made the explanation feel confirmed. It is wrong, and the project
exists in its current form because *a fix working is not evidence that the explanation was
right.*

## 3. Final system architecture

```
  ┌──────────────────────── SIMULATOR (separate container, ZMQ) ───────┐
  │  AWS DeepRacer sim · linux/amd64 · crashes often under emulation   │
  └───────────────┬───────────────────────────────────────────────────┘
                  │  env.step / env.reset wrapped in retry + restart
                  ▼
  OBSERVATION  4 stacked frames × [ stereo 2×120×160 grayscale | LIDAR 64 beams ]
               = 153,856 elements        (1-frame variant = 38,464, for the ablation)
                  │
                  ▼
  ┌─────────────────── EncodeObservation (asymmetric by design) ───────┐
  │  LIDAR  ──► 1D conv ×2 (16 filters, k=4, s=2) ──► linear ──► 32-d  │
  │                                                                    │
  │  camera ──► 2D conv ×2 (8 filters, k=4, s=2)                       │
  │   (L,R)     WEIGHTS SHARED between eyes                            │
  │         ──► conv over channel-concatenated maps (64) ──► 96-d      │
  │                                                                    │
  │  concat ──► 128-d joint latent ──► 256 hidden                      │
  └──────────────────┬──────────────────────────┬──────────────────────┘
                     ▼                          ▼
                ACTOR (15 logits)          CRITIC (value)
                     │
                     ▼
  PPO  lr 1e-4 annealed · γ 0.99 · λ 0.95 · clip 0.2 · 512-step rollouts
       4 epochs · minibatch 128 · grad-norm 0.5 · ent_coef 0.015 → 0.02 (Part II)
       checkpoint every 5 updates
                     │
        ┌────────────┴────────────┐
        ▼                         ▼
  PART I  curriculum        PART II  adaptation
  wide → track → Vegas      warm-start from Part I, swap reward, fine-tune
  (Time-Trial)              Object-Avoidance · Head-to-Bot
        │                         │
        └────────────┬────────────┘
                     ▼
              evaluations/*.json → plots/ → README

  ══════════════ the investigation, running alongside ══════════════
   Phase 0  reward-behaviour ranking, NO SIMULATOR, <1s   → refuted the report
   Phase 1  plateau telemetry                             → ruled out budget + hypers
   Phase 2  three-cell ablation (C/A/B), pre-registered   → the remaining answer
```

The investigation branch is deliberately cheap where it can be. Phase 0 needs no simulator at
all: it enumerates hand-specified driving behaviours, rolls each out as a sequence of
reward-parameter dicts, and ranks them by return. That a one-second script overturned the
report's central claim is the project's methodological point.

## 4. Technical inventory

| Layer | Choice | Why |
|---|---|---|
| RL algorithm | PPO with GAE, implemented in `src/run.py` | on-policy, stable, standard for this task |
| Framework | PyTorch | |
| Encoder | custom asymmetric CNN (`transforms.py`) | cameras carry texture, LIDAR carries geometry; one MLP learning that split from data wastes capacity |
| Simulator | AWS DeepRacer sim, containerized, ZMQ transport | Intel-only image |
| Containers | Docker (or Apptainer); `deepracer.def`, `Dockerfile` | |
| Env mgmt | conda (`environment.yaml`) + local `packages/` | |
| Config | `configs/hyper_params.yaml`, per-race-type reward modules | |
| Racing lines | precomputed apex/inside/outside waypoint labels | `scripts/compute_racing_lines.py` |
| Compute | M2 Pro MacBook (12 cores, 16 GB), Docker Desktop Rosetta; archived runs on PACE | see §6 |
| Logging | TensorBoard run dirs; per-session SPS recorded | |
| Analysis | `analysis/phase{0,1,2}_*.py`, pure Python | |

## 5. Repository and code organization

```
deepracer/
  src/run.py           PPO loop, GAE, ZMQ crash recovery, full-state resume
  src/agents.py        PPOAgent — actor/critic over the shared encoder
  src/transforms.py    EncodeObservation, frame stacking (DR_NUM_FRAMES-driven)
  src/utils.py         env construction, seeding, eval, demo recording
  configs/             reward_function.py (TT v2) · _oa.py · _h2b.py ·
                       racing_lines/ · hyper_params.yaml
  part1_train.py       curriculum: wide → track → Vegas
  part2_train.py       warm-start + reward swap + fine-tune
  run_ablation_cell.sh the ablation runner (reward swap, world, sim, caffeinate)
  evaluations/         per-cell progress and lap-time JSON
  plots/ demos/ checkpoints/ logs/
analysis/
  phase0_reward_analysis.py   behaviour ranking; no simulator, <1s
  phase1_plateau_telemetry.py binned episode-length / progress trajectories
  phase2_ablation_results.py  verdict against the pre-declared criteria
  reward_v1.py                the original reward, recovered from git history
docs/
  specs/2026-08-29-plateau-ablation-design.md   the plan of record
  report.pdf · slides.pptx · demo-video.mp4     original write-up (see correction)
```

`analysis/reward_v1.py` being *recovered from git history* rather than reconstructed matters:
the whole Phase 0 argument depends on ranking behaviours under the reward that actually
trained, not a paraphrase of it.

## 6. Development and runtime environment

The training pipeline needs Docker or Apptainer and an **x86 CPU** — the simulator container
is Intel-only. On the M2 Pro it runs under Docker Desktop's Rosetta translation at a measured
**4–5 SPS** `[observed]` (ablation design §Infrastructure). Cloud execution was considered
and **abandoned on 2026-08-29** in favour of the local Mac.

That decision forces an important methodological choice. The archived runs were on PACE;
the new cells run on a Mac with MPS numerics and an emulated simulator. Rather than chase
platform parity, the design makes **cell C an in-experiment control**: all three cells share
identical resources (`-C 6 -M 6g`, seed 42, v2 hyperparameters), and every conclusion rests
on C vs A vs B on the same hardware — never on new-versus-archived comparison. The archived
PACE runs are reference context, not controls.

Multi-night cells resume from full state (agent, optimizer, step counters, LR-anneal
position) into the original TensorBoard run dir, with guards that **refuse** to resume across
a `DR_NUM_FRAMES` or step-budget change. Training runs under `caffeinate`. Estimated ~5
nights total at $0.

## 7. Core logic — the reward investigation

This is the part of the project worth reading.

**What the report claimed.** The v1 reward used progress *per step*:

```python
progress_rate   = (progress / 100.0) / max(steps, 1)
progress_reward = min(1.0, progress_rate * 200.0)      # = min(1, 2p/t)
```

and the report said this "silently rewards crashing", because `p/t → 0` as episodes lengthen,
making early termination optimal.

**Why that is wrong.** For an agent progressing at a steady rate, `p` is proportional to `t`,
so `p/t` is **constant** — an agent at step 10 with 5% progress and one at step 100 with 50%
receive identical reward. The ratio only decays once progress *stalls*. And every on-track
reward is positive (floor `1e-3`), so ending an episode forfeits all remaining reward.
Crashing was never optimal.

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

Both rewards rank degenerate non-finishing behaviour above competent driving as γ → 1, and
both flip to the correct ranking between 0.995 and 0.99. Changing the progress term barely
moves it.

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
leaving **frame stacking and the reward changes confounded**. That is what Phase 2 separates.

## 8. The Phase 2 ablation

**Working hypothesis** `[hypothesis]`: the plateau is a **partial-observability failure**.
The per-frame observation contains no velocity signal, and v1 fed the policy a single frame.
The agent selects among three speed tiers while structurally unable to observe its own speed.
Predicted consequence: it cannot regulate speed into corners, and episodes end at the first
corner requiring it — matching the observed fixed ~34-step episode length.

Three cells on `reInvent2019_wide`, seed 42, v2 hyperparameters held constant:

| Cell | Reward | Frames | Isolates | Budget |
|---|---|---|---|---|
| **C** (control) | v1 ratio | 1 | reproduces the plateau on the new hardware | 153,600 steps (300 updates) |
| **A** | v1 ratio | 4 | frame stacking | 307,200 steps (600 updates) |
| **B** | v2 absolute + racing line | 1 | reward changes | 307,200 steps (600 updates) |

**Pre-declared predictions**, written before any cell ran:

- C must pin at ~34-step episodes / ~12% progress. If it does not, the hypothesis is refuted
  at the first hurdle and neither A nor B is interpretable as planned.
- A escapes, B does not → frame stacking caused the recovery; the report's reward attribution
  is wrong.
- B escapes, A does not → the reward changes caused it; the partial-observability hypothesis
  is wrong.
- Both escape → jointly sufficient; the report was partially right.
- Neither escapes → both hypotheses wrong; the cause is an interaction or an untested
  component.

**Pre-declared success metrics**, evaluated mechanically by
`analysis/phase2_ablation_results.py` over 30K-step bins:

- **Plateau reproduced (C):** every bin's mean episodic length in [28, 42], and last-bin minus
  first-bin < 5 steps. The archived v1 run sat at 34.1 → 35.3 over 300K `[observed]`.
- **Escape, primary:** two consecutive bins with mean episodic length > 50. The archived v1
  run never exceeded ~36 in any bin `[observed]`.
- **Escape, secondary (trend):** last-bin mean exceeds first-bin mean by > 15 steps (~45%);
  the archived v2 run met this by ~200K `[observed]`.
- **No-escape:** neither met by 307,200 steps.

**Staged rollout:** cell C alone first — *no reproduction, no ablation*. A and B follow on
subsequent nights only after C reproduces.

## 9. Trade-offs

- **Discrete 15-action space over continuous control.** Simpler and stable for PPO; costs
  fine-grained throttle control.
- **Asymmetric encoder over one shared MLP.** Encodes the texture/geometry prior explicitly;
  costs generality and adds hand-design.
- **Local Mac over cloud.** $0 and no queue; costs throughput (4–5 SPS) and platform parity
  with archived runs — bought back by making C an in-experiment control.
- **n = 5 evaluation episodes at a single seed.** Cheap and enough to see a 30-point lift;
  nowhere near enough for an interval, and the README says so.
- **Phase 0 with no simulator.** Refutes a claim in one second; can only rank hand-specified
  behaviours, not discover the policy's actual failure mode.
- **Three cells, not a full factorial.** Isolates the two confounded factors on a 5-night
  budget; cannot detect a reward × frame-stacking interaction, which is explicitly one of the
  possible verdicts.

## 10. Testing and quality control

An end-to-end **smoke test before night 1**: a short cell-C run, SIGINT mid-run, resume to
completion — verifying reward swap, sim boot, training, graceful stop, and counter-continuous
resume. It has been run and surfaced two issues, both fixed `[observed]` (commit `f868ea5`).

Robustness machinery, all of it load-bearing under an emulated simulator that fails often:
ZMQ retry-plus-restart around `env.step`/`env.reset`; checkpoints every five PPO updates so a
crash costs minutes rather than hours; full-state resume; guards refusing resume across a
frame-count or budget change; one Ctrl+C stopping cleanly at the next update boundary.

The encoder input-dim risk is closed rather than mitigated: `DR_NUM_FRAMES` drives every
derived shape at import, verified at 1 and 4 frames (observation 38,464 vs 153,856) with
tests passing `[observed]` (design §Risks).

## 11. Outputs and artifacts

- **`README.md`** — results, the correction, and the method, as the primary write-up
- **`analysis/phase0_reward_analysis.py`** — the refutation, reproducible in under a second
- **`analysis/phase1_plateau_telemetry.py`** — budget and hyperparameter elimination
- **`analysis/phase2_ablation_results.py`** — the mechanical verdict
- **`evaluations/*.json`** — per-cell progress and lap times
- **`plots/`** — evaluation matrix, adaptation lift, Part I training curves
- **`demos/`** — recorded episodes per race type
- **`docs/report.pdf`, `slides.pptx`, `demo-video.mp4`** — the original write-up, retained
  with its error documented rather than quietly corrected

## 12. Results

### Observed

**Part I — Time-Trial**, final policy, mean progress over 5 evaluation episodes
(`README.md`, `evaluations/`):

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

Positive lift on 4 of 6 cells. Head-to-Bot on `track` gained 30 percentage points and
completed a lap (59.0 s).

**The −14.8 regression is catastrophic forgetting.** `wide` is the track the Part I agent
trained on longest, so it had the most task-specific racing line to lose, and fine-tuning on
the head-to-bot reward overwrote it. The cells that gained most are those where the Part I
policy had least to forget.

**The strict success criterion was not met.** Five consecutive 100% laps on every track for
every race type was achieved on **no combination**. Lap completions were 2/5 on
Time-Trial/wide and 1/5 on Head-to-Bot/track; every other cell completed zero. Each cell is
**n = 5 at a single seed** — enough to see a 30-point lift, nowhere near enough to put an
interval on it.

**The plateau signature** `[observed]`: v1 episodes pinned at ~34 steps with a progress
asymptote of ~12.7%; the archived v1 run moved only 34.1 → 35.3 over 300K steps and never
exceeded ~36 in any 30K bin.

**Phase 0 and Phase 1 findings** as in §7: the report's reward diagnosis is refuted, the
discount factor governs behaviour ranking, and training budget and hyperparameters are ruled
out.

**No Phase 2 ablation cell has produced results.** The runner, the resume path, the
frame-count plumbing and the verdict script exist and the smoke test passes; no cell has been
run to completion `[observed]` (no ablation outputs under `evaluations/`).

### Expected

- Cell C is **expected to reproduce the plateau** under the pre-declared criteria
  `[expected]`. If it does not, the experiment stops there by design.
- Under the partial-observability hypothesis, **A escapes and B does not** `[expected]`.
- The 6% plateau's true cause remains **unexplained** — the honest current state. Remaining
  candidates named in the README: exploration failure, credit assignment through a
  153,856-element observation, value-function fit, or training budget; the first three
  survive Phase 1.

## 13. Failure modes and limitations

- **n = 5, single seed, everywhere.** No interval on any reported number.
- **Platform confound.** New cells run on Mac/MPS with an emulated sim; archived runs on
  PACE/CPU. Cell C exists precisely so no conclusion rests on that comparison.
- **Emulated-sim instability.** Mitigated by restart, checkpointing and resume, not
  eliminated.
- **Throughput drift across nights** (thermals, background load). Logged per session;
  learning dynamics per step are unaffected by wall-clock speed.
- **Phase 0 ranks hand-specified behaviours**, not the policy's actual trajectory
  distribution. It can refute a claim about the reward's ordering; it cannot say what the
  agent did.
- **The v2 Phase-0 column uses the no-racing-line fallback** and is not faithful to the
  trained configuration.
- **Three cells cannot detect an interaction**, which is one of the five pre-declared
  outcomes.
- **DeepRacer is a simulator.** Nothing here transfers to a physical vehicle.

## 14. Reproducibility

```bash
python analysis/phase0_reward_analysis.py      # refutation; no simulator, <1s

cd deepracer                                 # training needs Docker + x86
conda env create -f environment.yaml && conda activate deepracer
pip install -e ./packages/
bash scripts/start_deepracer.sh
python part1_train.py                           # curriculum
python part2_train.py                           # adaptation
bash run_ablation_cell.sh C                     # ablation, one cell at a time
python analysis/phase2_ablation_results.py      # verdict
```

Environment notes are in `deepracer/SETUP.md`. The analysis layer reproduces on any
machine with Python; only the training layer needs the simulator container.

## 15. Operationalization

None, and none is appropriate. This is a original project project turned methodological
investigation. The transferable output is the practice it demonstrates: **when a fix works,
test the explanation separately from the fix**, and prefer a cheap analysis that can refute a
claim over an expensive run that can only illustrate it.

## 16. Definition of done

The racing work is complete and reported. The project is done when the investigation is:

- [x] Part I curriculum trained and evaluated across three tracks `[observed]`
- [x] Part II adaptation across two race types × three tracks, with baselines `[observed]`
- [x] The original reward diagnosis tested and its refutation published (Phase 0) `[observed]`
- [x] Training budget and hyperparameters eliminated (Phase 1) `[observed]`
- [x] Ablation pre-registered with predictions and mechanical criteria fixed in advance
      `[observed]`
- [x] Ablation infrastructure built and smoke-tested end to end `[observed]`
- [ ] **Cell C run; plateau reproduced or the hypothesis abandoned at the first hurdle**
- [ ] Cells A and B run (only if C reproduces)
- [ ] `phase2_ablation_results.py` returns a verdict against the pre-declared criteria
- [ ] The write-up states which of the five pre-declared outcomes occurred — including
      "neither escapes", which would mean both hypotheses are wrong

Done is a stated verdict, not a confirmation. "Neither escapes" and "C fails to reproduce"
are both complete outcomes, and the design says so before any cell has run.

## Assumptions

- `[assumption]` That no ablation cell has completed. Inferred from `evaluations/` containing
  only the Part I/II cells and from the most recent commits being smoke-test fixes; I did not
  inspect TensorBoard run directories or `logs/`.
- `[assumption]` `README.md` is treated here as the report of record for Part I/II results.
  It is not a planning document and is not stamped.
- `[assumption]` I did not read `docs/report.pdf`; the description of what it claimed comes
  from the README's correction section.
