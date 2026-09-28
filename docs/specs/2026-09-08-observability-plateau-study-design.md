# Observability and the Plateau — Study Design

**Date:** 2026-09-08 · **Status:** approved, pre-registration · **Revision 7** (2026-09-09)

> **Superseded by Revision 8:** `docs/specs/2026-09-27-observability-study-rev8-design.md`.
> This document is kept unedited below as the record of Revisions 1-7.

> **Revision 2 changes the instrument after measuring that Revision 1's instrument could not
> detect its own effect.** That is a move this study exists to be suspicious of, so what
> changed, why, and on what evidence is recorded in §0 rather than folded silently into the
> text. No cell had been run when this revision was written; the evidence is entirely from
> the testbed's own construction, not from any experimental result.

**Supersedes:** `docs/specs/2026-08-29-plateau-ablation-design.md`, whose three-cell
single-seed ablation is absorbed here as cells C/A/B of a larger, multi-seed
confirmation stage. The pre-declared criteria in that document carry forward
**unchanged**; they were written before any data existed and are not revised here.

**Target output:** an arXiv preprint (cs.LG), plus a reproducible artifact repository.

---

## 0. Revision 2 — why the instrument changed

Revision 1's testbed was built, tested and behaves exactly as specified. It does not
instantiate the pathology. Three measurements, all `[observed]` and recorded in full at
`docs/findings/2026-09-08-testbed-validity.md`:

1. **A velocity-blind, single-frame, memoryless policy survives every configured cell.**
   "Brake if any ray shows the corner, else full speed" completes `corner@40/inertia 0.75`
   (179 steps), `corner@60` (261), and `corner@120/inertia 0.90` (182), never crashing.
   Cause: braking from 1.2 m/s below the 0.990 m/s limit costs **1.92 cells** at inertia 0.75,
   against a **sensor horizon of 8 cells**. Velocity was hidden but irrelevant, so T1-T3 had
   no effect to detect and T5's falsification condition was vacuous.

2. **Both reward forms made the slowest tier optimal.** Constant-tier returns under
   `absolute`: 198.0 / 124.0 / 3.3 for tiers 0.5 / 0.8 / 1.2. The endpoint's global maximum
   (401 steps) was attained by *always slowest* — a constant policy needing no observation.
   Under `ratio` the returns were 190.7 / 187.8 / 30.5, i.e. **the v1 rate form was already
   speed-neutral**; only the cumulative `absolute` form penalised speed.

3. **The acceptance gate passed with velocity hidden.** Same config, seed and budget,
   flipping only `include_velocity`: observable Δ +64.1, blind **Δ +73.8**. The blind agent
   did better. The gate was detecting (2)'s slowdown, not learning.

### What changed, and the reasoning

| Change | Addresses | Reasoning |
|---|---|---|
| `inertia` 0.75 → **0.96** | (1) | Braking then costs ~7.5 cells against the 8-ray horizon, so the margin nearly vanishes and velocity becomes load-bearing. Chosen over shrinking `NUM_RAYS` because a 2-element observation would leave frame stacking almost nothing to stack, weakening precisely the T2/T3 arms the study needs. |
| Add **`max_episode_steps`** and truncate there | (2) | DeepRacer caps episodes; the testbed did not, and that absence — not the reward functions — created the dawdling optimum. At `length=300, cap=350` a crawler truncates at 58% progress (cumulative return ≈ 102) while a fast-safe policy finishes in ~270 steps (≈ 134). **Both reward forms are left verbatim**, so T1's contrast survives. |
| **Instrument-validity gate** (§5.0) | (3) | The absence of any check that the testbed manufactures its pathology is what let Revision 1 reach completion. Making it a gate converts a design intention into a checked invariant. |
| T5 reworked as a margin dose-response | (1) | The predictor is not inertia but the *margin*: the effect should exist only where `braking_distance > NUM_RAYS`. See §5.1. |

### What did not change

The reward functions, the speed tiers, the corner geometry, `NUM_RAYS`, the primary endpoint,
the DeepRacer confirmation cells of §5.2, and every pre-declared criterion in §6. The
hypotheses of §3 are untouched. This revision changes the instrument's sensitivity, not what
is being asked of it.

### Revision 3 — the invariant was wrong, not just its value

Revision 2 raised `inertia` to 0.96 and predicted the blind reference policy would then fail.
It did not: **0 crashes in 20 seeds** `[observed]`. The invariant itself was mis-stated.

`braking_distance > NUM_RAYS` was computed at *top speed*, but at `inertia = 0.96` the time
constant is 25 steps, so reaching ~95% of the top tier takes ~73 steps covering **~60 cells** —
and the corner sat at cell **40**. The car was still accelerating when it arrived, reaching the
corner at 1.07 m/s rather than 1.2, and braking from 1.07 costs only ~4 cells against the 8-ray
horizon. It stopped comfortably in time.

Derived, and matching the measured crossover between `first_corner_at` 60 and 80 `[observed]`:

| `first_corner_at` | steps to arrive | speed on arrival | braking cells | exceeds 8-ray horizon |
|---|---|---|---|---|
| 40 | 55 | 1.073 | 4.07 | no |
| 60 | 73 | 1.139 | 7.31 | no |
| **80** | 91 | 1.171 | 8.49 | **yes** |
| **100** | 108 | 1.185 | 9.56 | **yes** |
| 120 | 124 | 1.192 | 9.61 | yes |

**Corrected invariant (§4).** Both conditions must hold:

```
braking_distance(v_attained_at_corner) > NUM_RAYS
first_corner_at  >=  distance_to_reach_top_speed(inertia)     # ~60 cells at inertia 0.96
```

The second was missing. A corner the agent reaches before it is up to speed cannot test whether
the agent can shed speed.

**Configuration change:** `length` 300 → **400**, `first_corner_at` 40 → **100**,
`max_episode_steps` 400 → **500**. The cap sits between the fastest feasible traverse (~358
steps) and a slowest-tier traverse (~824 steps), so a crawler truncates unfinished while a
fast-but-safe policy finishes.

### Revision 3 — the testbed gets its own primary endpoint

Revision 2's step cap fixed the dawdling optimum and, in doing so, **inverted the meaning of
episode length**. Measured at 300k steps `[observed]`: the observable agent improved by getting
*shorter* (380.9 → 345.5, finishing below the cap) while the blind agent converged to *idling at
the cap* (381.9 → 400.0). Longer now means worse — the opposite of the DeepRacer tier, where
episodes end on crash and length tracks progress.

So the two tiers need different endpoints, declared here in advance:

- **Testbed tier primary endpoint: finish rate** — the fraction of episodes reaching the end of
  the track within `max_episode_steps`. Monotone in performance, immune to the length inversion,
  and ungameable by either dawdling or crashing early. Measured to separate the conditions
  completely at 20/20 observable versus 0/20 blind `[observed]`.
- **DeepRacer tier primary endpoint: unchanged** — mean episodic length over the final 10% of
  training steps. Every pre-declared criterion in §6 for cells C/A/B/D/E stands as written.

Mean episodic length remains *reported* for the testbed as a descriptive statistic; it no longer
decides anything there.

### Revision 4 — pre-registering what the sweep was still free to choose

Two things the T1-T5 grid needed before it could run, both fixed here **before any cell is
executed**.

**Per-run training budget: 300,000 steps.** Revisions 1-3 fixed the seed counts but never the
budget, leaving it free to be chosen after seeing results. It is set to 300,000 because that is
the budget at which **both instrument gates were validated** (§5.0 and the learning gate) — so
the sweep measures the same regime the instrument was shown to work in, rather than a regime
nobody has checked. Measured cost: ~77 s per run single-threaded, ~3.6 CPU-hours for all 170
runs `[observed]`. An observable run already reaches ~0.95 finish rate by 150k `[observed]`, so
300k is generous rather than marginal; the binding question is whether *blind* arms have time to
degrade, and the learning gate shows they do.

**The grid is decided on finish rate.** Revision 3 made finish rate the testbed tier's primary
endpoint; T1, T2, T3 and T5 are therefore decided on it, with mean episodic length and crash
rate reported alongside as descriptive statistics. The §6 analysis plan — IQM with stratified
bootstrap 95% CIs, probability of improvement, and a permutation test on the T1 interaction
contrast — applies to finish rate unchanged.

**T4 is restated** (see §5.1). Its Revision 1 form predicted the *plateau in episode length*
would equal steps-to-first-corner. Episode length no longer carries that meaning under a step
cap, so the prediction is restated in the quantity that does: **the mean track position at which
a blind agent crashes should equal the corner's position, and move with it.** This is the same
mechanism claim — the hypothesis predicts *where* failure occurs, not merely that it does — in
the variable the instrument now measures.

### Revision 5 — the budget, measured rather than asserted

Revision 4 set 300,000 steps on a validity argument. A calibration run — 4 arms x 3 seeds x
1,200,000 steps, finish rate in 100k windows `[observed]` — shows that was too low, and shows
something else besides.

| arm | first-half mean (0-600k) | second-half mean (600k-1.2M) |
|---|---|---|
| `k=1` + explicit velocity | 0.803 | 0.888 |
| `k=1` blind | 0.496 | 0.520 |
| `k=4` ordered stacking | 0.568 | **0.450** |
| GRU at `k=1` | 0.440 | 0.499 |

**No arm converges** under the pre-declared criterion (three consecutive windows moving < 0.05);
window-to-window swings of 0.15-0.40 are routine in every arm. The **GRU is decisive for the
budget**: one seed of three escapes to a 1.00 finish rate, and only from ~900k onward; the other
two have not clearly escaped by 1.2M `[observed]`. An arm the design expects to be slowest was
being given a budget at which it had not started.

**Production budget: 2,000,000 steps** — roughly twice the only escape signal observed. Measured
cost ~510 s per run, ~24 CPU-hours for the grid, ~3 hours wall-clock at 8 workers. Compute is
not a binding constraint here and under-budgeting is a known confound of this project's own
history, so the budget is set generously rather than tightly.

**Budget-robustness check, pre-registered.** T1 is additionally run at **500,000** steps. The
conclusions must not depend on the budget; if the T1 verdict differs between 500k and 2M, that
divergence is itself the finding and is reported as such rather than resolved by preferring one.

**Two caveats recorded rather than resolved.** (a) The calibration sliced a *single* run whose
learning rate anneals across its whole 1.2M-step span, so a window at 600k trains under a
half-annealed LR and is **not** equivalent to a dedicated 600k run's end state. The windows are
a lower bound on how quickly a dedicated shorter run settles, not a readout of it. (b) At n=3,
100k-window finish rate is too noisy to resolve a 0.05 threshold; the production endpoint (final
10% of *steps*, pooling far more episodes, at 10 seeds) is materially more robust, and the grid
uses it.

### Revision 5 — a signal that may refute H_obs, flagged before the grid runs

The calibration's most consequential number is not the budget. **Frame stacking performed worse
than no stacking**: `k=4` ordered fell to 0.450 while `k=1` blind sat at 0.520, and explicit
velocity reached 0.888 `[observed]`.

If that survives the grid at 10 seeds, it means velocity information *does* govern performance —
supplied directly it nearly doubles finish rate — while **frame stacking fails to recover it**.
That is not the study's predicted outcome. H_obs as stated in §3 holds that stacking resolves
the failure "by making velocity recoverable as a finite difference of positions"; this would say
the finite difference is available in principle and the network does not extract it.

It is recorded here, before the grid runs, so that if the sweep reproduces it the result cannot
be presented as anything other than what it is: a pre-registered prediction that failed. n=3 and
noisy, so it is a flag, not a finding. T2 and T3 are the arms that decide it.

### Revision 6 — the grid tested the instrument, not the hypothesis

The 170-run grid ran to completion at 2M steps. **`crash_rate` was 0.00-0.01 in every cell of
every experiment** `[observed]` (`deepracer/sweeps/verdict.txt`). The pathology this testbed
exists to manufacture — crashing at a corner the agent could not slow for — did not occur once.

`mean_len` was 483-499 against a 500-step cap in every arm, so each cell was decided by whether
the agent beat the clock, not by whether it could anticipate a corner.

**Mechanism.** §5.0's gate passed because the hand-written reference policy drives flat out and
crashes 20/20. Learned policies found a third option the gate cannot express: **dawdle just below
the corner's limit speed**. They never crash, they mostly run out of clock, and frame depth is
irrelevant to a task nobody is failing for the reason under study. The cap of 500 against a
358-step fastest traverse left 40% slack — enough that a middling constant speed nearly finishes
while never being fast enough to be at risk.

**Consequence for the results already obtained.** T1's null, T2's flat curve in `k`, and T5's
absent effect are **void as evidence about H_obs**. They say that in a task where nobody crashes,
frame depth does not matter. T3's effects are real but are about finishing in time, not about
shedding speed for a corner — which also explains why the shuffled capacity control fired:
additional input width helps a speed-regulation race irrespective of temporal order. None of
these verdicts may be reported as bearing on H_obs.

**Changes.**

| Change | Reasoning |
|---|---|
| `max_episode_steps` 500 → **400** | 12% slack over the 358-step fastest traverse, against 40% now. The agent must then average ~1.0 cells/step against a 1.2 top tier, so it must arrive at the corner fast and brake — restoring crashing as the failure mode. |
| **§5.0's gate must run a *trained* agent** | A gate that exercises only a hand-written policy cannot detect a degenerate strategy that *learning* discovers. A blind policy trained to convergence must still crash at a materially non-zero rate. The reference-policy check is retained as a necessary but insufficient precondition. |
| **Crash rate becomes an interpretation precondition** | Every grid reports `crash_rate` per cell, and a non-zero crash rate in the blind arms is required before any T-arm verdict may be read as evidence about H_obs. A null from a grid where nothing crashed is a statement about the instrument. |

**The pattern across three failures, which belongs in the write-up.** Revision 1: velocity hidden
but irrelevant. Revision 3: the corner too close for the agent to have reached speed. Revision 6:
crashes avoidable by dawdling. Each time the validity check tested *a property the designer
reasoned about* rather than *what a trained agent actually does*, and each time the gap was found
only by measurement. That is a sharper methodological finding than any individual fix, and it is
the same class of error as the one the paper's central claim describes.

### Revision 7 — retracting Revision 6's gate: dawdling is correct play, not evasion

Revision 6 required a *trained* blind policy to crash at a rate >= 0.10. At `max_episode_steps`
400 it crashed **0.000 across 5 seeds** and also finished 0.000 `[observed]`
(`deepracer/sweeps/validity_gate_trained/`). Revision 6 read that as a fourth instrument
failure. **It is not. The requirement was wrong.**

Return under the `absolute` reward at the Revision 6 configuration, computed directly:

| policy | return | outcome |
|---|---|---|
| fast, braking at the corner | **170.8** | finishes in 367 steps |
| always-slowest | 89.0 | reaches the cap, never finishes |
| flat out | 11.3 | crashes at the corner |

A blind agent sees the corner in its rays but cannot stop from full speed — braking needs ~9.6
cells and only 8 are visible — so its available choices are to crash for 11.3 or cruise for 89.0.
Choosing 89.0 is **correct play**. A sighted agent, knowing its speed, brakes early and takes
170.8. Revision 6's gate therefore demanded that a competent agent behave incompetently, and no
correct policy will ever satisfy it.

**The instrument was working.** Blind finish rate 0.00 against a sighted policy that needs 367
steps under a 400-step cap is not a floor effect — it is the sharpest separation this instrument
has produced. What Revision 6 diagnosed as evasion is the pathology itself: **an agent that
cannot observe its speed cannot go fast safely, so it goes slowly and fails to finish.**

**Corrected gate (replaces Revision 6's crash-rate requirement).** The instrument must
*discriminate the control contrast*, which is the property that actually matters:

1. A **blind** policy trained to convergence must **fail** — finish rate <= 0.15.
2. A **sighted** policy (velocity in the observation), same config, budget and seeds, must
   **succeed** — finish rate >= 0.70.
3. The hand-written reference-policy check of §5.0 is retained as a cheap precondition.

Crash rate is **reported per cell and no longer gated on**. A blind agent that avoids crashing by
driving slowly is exhibiting the failure under study, not escaping it.

**What Revision 6 got right and what it got wrong.** Right: the 500-step cap left 40% slack, blind
arms drifted to 0.29-0.37 finish rate, and the T-arms had little dynamic range — tightening to 400
was correct and stands. Wrong: attributing that to crash avoidance, and voiding the grid on a
crash-rate criterion. The grid's nulls remain suspect for the **dynamic-range** reason, not the
crash-rate one, and are re-run under the corrected gate.

**A limitation of the analogy, recorded rather than fixed.** In this testbed the slowest action is
*always* risk-free: both lower speed tiers sit below the corner's 0.990 m/s limit, so a safe
strategy always exists. In DeepRacer no such strategy exists — a slow car still leaves the track
through steering error, which is why v1 crashed at ~34 steps rather than dawdling. The testbed
therefore reproduces *velocity-blindness*, but expresses it as **failure to finish** rather than
as DeepRacer's **crashing**. Any cross-tier claim must be stated in those terms. This is a genuine
limit on the analogy and belongs in the write-up's limitations, not in a future revision.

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

- **Speed carries inertia, `inertia = 0.96`.** `v[t+1] = clip(v[t] + a(action))`. If the
  commanded tier were the speed, velocity would be fully determined by the last action and
  there would be no hidden state. Inertia is what makes velocity genuinely unobservable —
  but only if it is large enough that stopping in time needs more distance than the sensors
  can see, **and** the corner is far enough away that the agent is actually at speed when it
  arrives. **The binding invariant has two parts** (corrected in Revision 3):
  `braking_distance(v_attained_at_corner) > NUM_RAYS` **and**
  `first_corner_at >= distance_to_reach_top_speed(inertia)`. At `inertia = 0.96` the second
  requires `first_corner_at` of at least ~60 cells; the study uses **100**, where braking
  costs 9.56 cells against an 8-cell horizon. Violating either part produces an environment
  where velocity is hidden and irrelevant — which is what Revisions 1 and 2 each did, in
  different ways.
- **Observation is geometry only** — rays to the track boundary ahead, a function of
  position. This mirrors DeepRacer, where cameras and LIDAR report where the car is and
  never how fast it is going.
- **Termination is velocity-dependent** — exceeding a curvature-derived speed limit ends
  the episode, so a corner is survivable only if deceleration began earlier.
- **Actions are discrete speed tiers x steering**, mirroring the 15-action space.
- **Episodes are capped at `max_episode_steps` and truncate there.** DeepRacer caps episodes;
  without a cap, a reward paid per step makes crawling optimal and the primary endpoint is
  maximised by a constant, observation-free policy (Revision 2). The cap restores the
  trade-off — finishing must beat dawdling — without editing either reward form.
- **Observability, frame depth, inertia and the step cap are configuration, not code paths.**

**One trainer for both environments.** The testbed uses the same PPO implementation as
DeepRacer (`src/run.py` core, extracted for shared import). A different algorithm in the
toy would confound every cross-environment comparison the paper makes.

**Ordering guard:** the DeepRacer confirmation cells and their predicted outcomes (§5) are
fixed in this document before the testbed sweep runs. The testbed may explain results; it
may not select which confirmations are attempted.

## 5. Experiments

### 5.0 Instrument-validity gate (Revision 2)

**No testbed cell runs until this passes**, and it is re-checked whenever any environment
parameter changes.

A **blind reference policy** — velocity excluded from the observation, single frame, no
memory, acting only on the current rays ("brake if any ray shows the corner, else full
speed") — **must fail** in the configured environment: it must crash on a majority of
episodes across 20 seeds, and its **finish rate must be near zero**. Its survival is what made Revision 1's instrument inert, and no
result from an environment it can beat carries information about H_obs.

This is a gate, not a result. It says the instrument can register the effect; it says nothing
about whether the effect is there.

### 5.1 Testbed grid

| # | Design | Seeds | Runs | What it decides |
|---|---|---|---|---|
| T1 | reward {v1 ratio, v2 absolute} x obs {k=1, k=4} | 10 | 40 | **The confound.** The exact 2x2 that commit `af4ee8b` changed jointly. Predicts a large observability main effect, a small reward main effect, no interaction. |
| T2 | k in {1,2,3,4}, v1 reward held | 10 | 40 | **Step vs. smooth.** A step at k=1→2 indicates information (one finite difference = velocity). A smooth curve in k indicates capacity, and refutes H_obs as stated. |
| T3 | k=1 + explicit velocity · k=4 shuffled · GRU at k=1 | 10 | 30 | **Mechanism vs. capacity.** Three routes to recovering velocity should all escape; shuffled stacking — identical input dimension and parameter count, temporal order destroyed — should not. Excludes H_capacity. |
| T4 | `first_corner_at` in {100, 150, 200}, k=1 | 10 | 30 | **The quantitative prediction** (restated, Revision 4). The mean track position at which a blind agent crashes must equal the corner's position and move with it; a regression of mean crash position on `first_corner_at` should have slope ~1. Predicting *where* failure occurs is what makes this a mechanism claim rather than a comparison. Finish rate reported alongside. |
| T5 | inertia in {0, 0.75, 0.96} x k in {1,4} | 5 | 30 | **Falsification, as a margin dose-response** (revised). The predictor is not inertia but the braking-to-horizon margin. At inertia 0 velocity is not hidden at all, and at 0.75 braking costs 1.92 cells against an 8-cell horizon so it is hidden but irrelevant `[observed]` — the effect **must be absent at both**, and present only at 0.96 where braking (~7.5 cells) approaches the horizon. An effect at 0 or 0.75 means the environment is rigged or the effect is an artifact. Strictly stronger than Revision 1's single-point condition. |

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

**Run, and reported here** `[observed]` (`analysis/phase2a_geometry_check.py`,
`docs/geometry_check_result.txt`). Using waypoint geometry in `configs/racing_lines/`, the step
index of the first curvature-limited corner on `reInvent2019_wide` was computed at v1's observed
speeds and compared with the observed ~34-step ceiling.

**Result: no limiting corner exists**, for any of the 12 swept (cruise speed, friction)
combinations. The tightest corner on the track is waypoint 102 at radius 0.609 m, permitting
1.89-2.68 m/s across the swept friction range — above every v1 speed tier. There is no
predicted-steps figure to compare against, and the friction operationalisation is refuted.

**The friction model was the wrong failure model.** DeepRacer terminates on
`is_offtrack or not all_wheels_on_track` (`configs/reward_function.py:38`) — a geometric
off-track event, not lateral slip — and the action space couples speed to steering authority
(±30° at 0.5 m/s, ±10° at 1.2 m/s, `configs/agent_params.json`). Recomputed under a kinematic
bicycle limit (`R = L/tan(δ_max)`, `L = 0.165 m` **assumed, not measured**): the 0.5 and 0.8 m/s
tiers can negotiate every corner, while the 1.2 m/s tier's 0.936 m minimum radius is exceeded
from **waypoint 25** onward — 22.5% of the lap, ~60 steps at the observed progress rate, against
an observed plateau of 34 steps. Right order of magnitude, ~1.8x late.

**Status: the quantitative prediction is not confirmed on the DeepRacer tier.** Whether to drop
it there and retain it only in the testbed (where the crash model is defined by construction), or
to re-pre-register the kinematic form with wheelbase and simulator timestep *measured* rather than
assumed, is an open decision. It is recorded here rather than resolved, because restating a
prediction after seeing the data is the error this study exists to name.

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
- [ ] **Instrument-validity gate (§5.0) passes** — the blind reference policy fails in the
      configured environment. No testbed cell runs before this.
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
