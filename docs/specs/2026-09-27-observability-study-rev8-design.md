# Observability and the Plateau — Study Design, Revision 8

**Date:** 2026-09-27 · **Status:** draft for review, becomes the pre-registration when tagged
`prereg-v8` · **Supersedes:** `docs/specs/2026-09-08-observability-plateau-study-design.md`
(Revisions 1-7). That document stays as the record of how the study got here. Its §1 claim and
§3 hypotheses carry forward. Everything about the instrument, the budgets and the cells is
replaced by this document.

**Target output:** the code and numbers for an arXiv preprint (cs.LG). This revision covers
producing every result. Writing the paper is out of scope until the results exist.

Evidence tags as before: `[observed]` measured in this repository, `[theoretical]` derived,
`[expected]` predicted and not yet tested. Every observation in §0 came from scratch
computations in the session that produced this document. §4.2 turns each one into a committed,
tested gate.

---

## 0. Why Revision 8 exists

Revision 7 ended BLOCKED: blind and sighted testbed agents both finished 0/5 seeds at the
400-step cap. Investigating that block found that the testbed could not test H_obs at any
setting of the parameters Revisions 1-7 varied, that the capacity control does not control
capacity, and that the DeepRacer budget cannot register an escape even for the configuration
known to escape.

### 0.1 A blind policy matches a sighted one in the Revision 7 testbed

Best policies at the Revision 7 configuration, 300 rollouts each, cap 400 `[observed]`:

| policy | finish rate | steps | return |
|---|---|---|---|
| blind, memoryless: on the straight, 1.2 m/s w.p. 0.6-0.75, else 0.8; brake once the corner is in view | **1.00** | 372-378 | **~171** |
| sighted: bang-bang hold of v* in [1.0, 1.15], brake once the corner is in view | 1.00 | 364-374 | ~170 |

A stochastic mixture of speed tiers holds a safe *expected* speed, because inertia averages
out the sampling noise. Revision 7's gate argument compared only constant policies (always
fast, which crashes, and always slow, which times out) and missed this. The two trained arms
finishing 0% is therefore a PPO optimization failure, not an information gap.

### 0.2 Frame stacking carries no information on the straight

Driving the first 80 steps at full speed with k=4 produces **1 distinct observation**
`[observed]`. The rays read zero curvature on a featureless straight, so stacked frames are
identical. Velocity only becomes recoverable from frame differences once the corner is in view
(8 cells). By then braking from 1.2 m/s is impossible: it needs 9.67 cells `[observed]`.
Revision 3's invariant, braking distance greater than the ray horizon, therefore guaranteed
that stacking could not help. The T1, T2 and T5 nulls of the voided Revision 5 grid are
explained by this structure, not by dynamic range.

### 0.3 Shuffled stacking keeps most of the velocity information

The car only moves forward, so an unordered set of frames still encodes how far it moved
between them. Nearest-neighbour speed decoding in corner-visible states of the Revision 7
testbed (5-fold CV) `[observed]`:

| observation | speed-decoding R² |
|---|---|
| k=1 | -0.07 |
| k=4, current frame repeated 4x | -0.07 |
| k=4 shuffled | 0.17 |
| k=4 ordered | 0.24 |

The shuffled control keeps about 70% of the ordered stack's information. This explains why it
"fired" in the voided grid (T3, 0.672). The argument does not depend on the testbed, so it
applies equally to DeepRacer cell E. **The capacity control becomes the repeated-frame stack**:
the current frame copied k times, with identical input dimension and parameter count and zero
temporal information. Shuffled stacking is kept in the testbed only, as a secondary
partial-information arm.

### 0.4 The DeepRacer budget cannot register v2's escape

Archived v2 run on `reInvent2019_wide`, mean episodic length per 30K-step bin `[observed]`:

| steps | 0-150K | 150-300K | 300-420K | 420-450K | 450-480K | 480-560K |
|---|---|---|---|---|---|---|
| mean length | 31-36 | 37-44 | 43-47 | **59.1** | **89.0** | 108-117 |

The primary escape criterion (two consecutive bins > 50) is first met at **480K**. At 307,200
steps, v2 sits near 45: not escaped, and not a plateau either. Its logged learning rate implies
a **700K** annealing budget (1.0e-4 at step 512, 6.01e-5 at 280,064, 2.01e-5 at 559,616)
`[observed]`. Truncating the run to 307K steps therefore also changes the optimization,
because the rate reaches zero before the point where v2 escaped. v1's archived run used a 300K
budget (1.5e-4 annealed to 3e-7) and is unaffected.

**Correction to the carried-forward text:** the 2026-08-29 spec states that "the archived v2
run met [the secondary criterion] by ~200K". It did not: the bin mean was 40.0 at 180-210K,
against 51.1 required. The first bin above 51.1 is 420-450K `[observed]`.

### 0.5 The pattern, now four instances

| revision | flaw | what the check tested | what was true |
|---|---|---|---|
| 1 | velocity hidden but irrelevant | designer's braking arithmetic | memoryless policy survived |
| 3 | corner too close to reach speed | braking from *top* speed | agent arrived at 1.07 m/s |
| 6 | crashes avoidable by dawdling | a hand-written flat-out policy | learned policies idled below the limit |
| 7 | blind mixing matches sighted play | two constant policies | a stochastic blind policy finishes 100% |

In every case the check covered a hand-picked set of policies, never the whole policy class.
Revision 8's gate (§4.2) covers the policy class: it computes each observation class's
achievable ceiling before anything trains. Trained-agent checks (§4.3) remain as a separate
learnability gate.

### 0.6 Pre-freeze amendments (2026-09-28)

Made while planning the implementation, before `prereg-v8` and before any instrument or outcome
data existed, unless the row says otherwise. Each replaces text that could not be implemented as
written.

| where | was | now | why |
|---|---|---|---|
| §4.2 item 1 | exact DP over (position, speed) per track | **speed-envelope reference**: the braking-feasibility envelope (max speed from which full braking never exceeds a downstream corner limit) plus the greedy fastest-admissible-tier policy, best of safety margins m·σ/√(1−inertia²), m ∈ {0, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 10}, averaged over 16 noise draws per track | exact DP over (t, x, v) is ~10⁹ states per track × 1,024 tracks × 12 configurations. The envelope method is the standard minimum-time construction. It is checked by requiring that no best-found class policy beats it by more than 2% (reported with the gate). Margins are scaled to the stationary noise spread because at inertia 0.96 braking sheds only ~4% of excess speed per step; a {0..3}σ grid left the reference crashing on most noisy tracks (found in review, before any gate data). |
| §4.2 item 2 | cross-entropy method, ≥100× PPO's steps | **vectorised PPO** (1,024 environments, 100M steps ≥ 25× the largest production budget, 2 optimiser seeds; the ceiling is the max over seeds and over sampled/greedy action selection), evaluated on 1,024 held-out tracks | CEM over ~10³-parameter policies is too weak and would *underestimate* the blind ceiling, biasing G1 toward a false pass. The optimiser's adequacy is shown by the same optimiser clearing G2 and G3 on the neighbouring classes |
| §4.1 | ray values unspecified | rays report curvature × `ray_scale` = 0.1 | raw corner curvatures reach ~32, which saturates tanh inputs |
| §4.1 | "long enough never to finish" | `length = ceil(1.2 · max_episode_steps) + num_rays + 2` | the smallest length the fastest car cannot finish |
| §4.1 | T4: "the rest stay random" | corners before the severe corner have limits drawn from [0.80, 1.15], after it from the full range | makes "first severe corner" well defined |
| §4.1 | distance | the credited distance excludes the crashing step's movement (the delta reward is 0 on that step) | endpoint = return |
| §4.5 | "Holm-adjusted α" | α = 0.05 / 5, the largest testbed family (T3) | makes the power calculation reproducible |
| §4.4 T5 | "ceiling gap" | gap = ordered-k4 ceiling − blind-k1 ceiling at that inertia, computed for the adopted configuration | names the two classes |
| §4.2 search grid | `num_rays` ∈ {12, 16} | `num_rays` ∈ {**52, 64**} | §4.1 requires the horizon to let a sighted agent brake from top speed; braking 1.2 → 0.55 m/s at inertia 0.96 takes ≈ 48 cells, so 12-16 rays violated the spec's own requirement and capped even a sighted agent at 0.62-0.87 of the reference (measured before any gate run). 52 = 48 + noise headroom; 64 the next step. A fifth instance of the §0.5 pattern |
| §4.1 reward | progress per step in cells | progress per step × `reward_scale` = **0.01**; credited distance and endpoint stay in cells | with values ~64 the value gradient swamps the policy gradient under PPO's shared gradient clip; on the sighted positive control only, study PPO at 1M steps reached 0.475 unscaled vs 0.548 scaled. Positive scaling leaves optimal policies unchanged |
| §4.2 item 2 | optimiser defaults | vectorised PPO trains on rewards at an effective 0.01 × cells, hidden width 256 | same gradient-starvation cause (0.36 → 0.63 at 10M steps); width helps with the longer ray horizon |
| §4.2 item 2 | ceilings for every class on each candidate configuration | gate classes (blind, repeated, ordered k=2, sighted, and blind at inertia 0) on each candidate; shuffled, ordered k=3/k=4 and the T5 inertia ceilings only on the adopted configuration | the extra classes enter no gate decision; computing them per candidate would triple the search cost |
| §5 environments | LunarLander (version unstated) | **LunarLander-v3** (rl-baselines3-zoo's current key); reference score taken from the zoo's LunarLander-v2 benchmark (242.119), the only one published | v3 fixes a v2 physics bug; the gate tolerance absorbs the version difference or the environment is dropped |
| §5 algorithm | "the shared PPO core" with zoo hyperparameters | the shared `ppo_update`/`compute_gae` with zoo hyperparameters, SB3-default separate 64-64 tanh actor and critic, **value-loss clipping off**, `vf_coef` passed as 2× the zoo value (ppo_core's value loss carries ½, SB3's `mse_loss` does not), and **per-minibatch advantage normalisation** (opt-in `PPOConfig` flag, as SB3). The GRU arm uses a RecurrentPPO-style chunked update: rollout hidden states are stored, each env column is cut at episode starts and every ≤ `batch_size` steps, and minibatches of about `batch_size` steps are taken, so optimiser steps match the MLP arms within ±10%. Its trunk is a shared 64-unit encoder and GRU. Per-run env seeds are spaced by 1,000,003. | the core's clipped value loss is not what the zoo scores were obtained with, and it starves learning when returns are large (testbed diagnosis, §0.6) |
| §5 normalisation | unstated | Acrobot uses running observation and reward normalisation as the zoo's `normalize: true` does; the others use none | the zoo recipe |
| §5 gate | "within 10%" | Superseded by the rows '§5 gate metric' and '§5 gate fallback' below. seed-mean final-window return ≥ zoo − 0.10·\|zoo\| (450.0, −80.857, 217.907); on failure, **one** re-run with reward normalisation added, then drop | makes the negative-score case and the only permitted adjustment explicit before any run |
| §5 arms before the freeze | unstated | only the full-observation arm (the gate) may train before `prereg-v8` | the masked arms are outcome runs |
| §5 gate metric | seed-mean final-window training return | seed-mean return of the **final policy evaluated deterministically over 50 episodes** per seed (eval-only env seeds; observation statistics frozen at training values), threshold unchanged | the zoo's `benchmark.md` score is an evaluation of the trained model. An SB3 reference run of the zoo recipe on LunarLander-v3 (reviewer probe, one seed; not study data) scored 139 on the training metric vs 218 threshold, so the training metric would fail even SB3. The study endpoint (final-window training return) is unchanged |
| §5 gate fallback | "one re-run with reward normalisation" | the fallback is the zoo's `normalize: true` (observation + reward normalisation); where the zoo recipe already normalises (Acrobot) it is not applicable and is skipped | the only permitted adjustment must be exactly defined; re-running an identical configuration is not a second attempt |
| §5 descriptive | — | the grid also records each run's deterministic evaluation return, descriptively | same measure the gate uses; the pre-registered endpoint is unchanged |
| §6 DeepRacer geometry prediction | a number, restated from measurement before any cell runs | a **registered procedure** (`analysis/geometry_prediction.py`, frozen at `prereg-v8`): the mean over every start waypoint and both driving directions of the steps a top-tier car needs to reach the first waypoint whose radius is below the measured top-tier minimum turning radius, with step distance measured; the number is computed from the ICE probe before any DeepRacer cell runs and recorded in `protocol/deviations.yaml` as "input arrived", not as a deviation | the probe runs on ICE after the freeze; registering the procedure fixes the prediction's form while the input is still unknown |
| §3 protocol inputs | unstated | `protocol.yaml` is generated by `protocol/build_protocol.py` from committed gate outputs, `pace/cells.yaml` and `protocol/predictions.yaml`; it refuses to build if any gate is missing or blocked | the frozen file must be reproducible, not hand-edited |
| §6 DeepRacer decisions | "Holm family: A−C, D−C, E−C, B−C, F−C, and the D−A equivalence test"; hypothesis clauses in prose | Holm over one-sided bootstrap p-values for {A,D,E,B,F}−C at family α = 0.05; D−A equivalence judged separately by its own ±10-step 95% CI rule; H_obs's "B at most a small effect" = B does not escape; H_capacity's "D between C and A" = D's endpoint IQM strictly between C's and A's (bootstrap CIs); runs ending before 690,000 steps or cells without 5 seeds are refused and recorded as deviations; the power statement's MDE is computed at the strictest Holm step (one-sided 0.01) and reported for seed-SD brackets 1×/3×/10× of the archived within-seed noise | makes every decision rule executable and identical to the code before the freeze |
| §4.2 ceilings | each configuration's class ceilings from its own optimiser runs | **nested-observation dominance**: every class ceiling at (σ, spacing, R) is the max of the raw ceilings over evaluated configurations with the same σ and spacing and `num_rays` ≤ R. G1–G5, the T5 predictions, the reference check and the §4.3 learnability threshold (0.70 × the dominated sighted ceiling) use the dominated values; raw values are logged beside them. The search decision is re-evaluated from the start of the declared order | ceilings are best-found lower bounds, and the rays are the curvature of the next N cells on prefix-identical tracks, so an R-ray observation contains every smaller one and the smaller-ray ceiling is a valid lower bound at R. Nesting holds within reach: `length = ceil(vmax·T) + R + 2`, so the fastest (noise-free) car cannot pass the point where the smaller-ray track and observation diverge; were that violated, dominance could only overstate a smaller-ray ceiling (the max ignores understatements), which for the blind class makes G1 harder (conservative). Found by the final code review after the first search run (which adopted σ 0.02 / spacing 40 / rays 64 on raw blind 0.746, below rays 52's 0.769); approved by the user before the freeze. Conservative for G1; for G2, G3 and G5 it carries over a smaller-ray ceiling the larger-ray observation can also achieve (a valid lower bound); instrument data only, no study arm seen. `ceiling.py` is unchanged for the whole search, so every configuration is evaluated by identical optimiser code; its bootstrap-on-cap-only fix (applied to env/train) and the cache-provenance extension wait until the search ends |
| §4.2 item 3 | speed-decoding R² as the information measure | R² values are descriptive kNN statistics: never dominated, and not comparable across observation dimensionalities (sighted k=1 decoded 0.57 although speed is an input). G4's R² clause stands: repeated k=4 equals blind k=1 by construction, the correct answer for a zero-information control | final code review, same run as above |
| §5 normalisation | returns ÷ IQM(full) | returns ÷ **\|IQM(full)\|**; refused if \|IQM(full)\| < 10⁻⁹ | Acrobot's returns are negative, so dividing by IQM(full) flipped every direction (final review, no outcome data) |
| §4.4, §5, §6 clause labels | a clause holds or does not | three-way labels. Superiority: confirmed if the lower bound > 0, refuted if the upper bound ≤ 0, else inconclusive. Equivalence: confirmed if the CI lies inside (−m, m), refuted if it misses [−m, m], else inconclusive. A prediction is refuted if any clause is refuted, confirmed if all are, not testable if none is testable, else inconclusive; every clause is reported. Equivalence power, P(declared equivalent \| true difference 0), is reported: DeepRacer D−A at ±10 steps 1.00 / 1.00 / 0.50 for the 1×/3×/10× seed-SD brackets; testbed at ±0.05 with the learnability SD (`testbed_power.json`) | an underpowered equivalence test read as "refuted" (final review) |
| §4.4, §4.5, §6 multiplicity | "Holm within each experiment's superiority family"; a 95% CI reported beside the Holm decision | the only Holm families are DeepRacer {A,D,E,B,F}−C (one-sided α = 0.05) and testbed T3 {ordered k=4, sighted, GRU}−k1 (one-sided α = 0.025). The step-down is the decision; the member at step i of m reports one-sided bounds at 1 − α/(m − i). Every other prediction is an intersection-union conjunction of single comparisons with the 95% two-sided CI; "D between C and A" uses D's family result for D > C. The testbed seed count stays sized at family 5, conservative for T3's 3 | the Holm decision and a separately computed 95% CI could disagree, and `protocol.yaml` misdescribed the families (final review) |
| §6 incomplete runs | refines '§6 DeepRacer decisions': short runs and cells without 5 seeds are refused | a run recorded in `deviations.yaml` as `kind: run failed` (cell, seed, reason) leaves its cell descriptive on its remaining seeds and every clause depending on it not testable; an entry for a run that finished is refused. Refusals are per tier: every tier is analysed, refused tiers are listed in `summary.md`, and the command exits 1 | one failed run, or one refused tier, blocked all analysis (final review) |
| §3 DeepRacer runs | unstated | the analysis refuses a run whose manifest session `git_sha` is `unknown` or not a descendant of `prereg-v8`; `pace/submit.sh` (the array, not the probe) refuses unless the tag exists and HEAD descends from it | runs launched before the freeze were accepted (final review) |
| §4.4 T5 | unstated | not testable when no inertia is predicted present or absent | T5 read "confirmed" with nothing tested (final review) |
| §4.5 seed count | the smallest n in [10, 20] giving 80% power for a 0.10 superiority difference | **20, the cap** | the superiority-only rule gave 10 but ignores the ±0.05 equivalence predictions (T2, T3, T5), whose power at 10 is 0.48; at 20 both kinds have ≥ 0.80. The SD comes from 5 seeds, so tight sizing is fragile. Decided by the user on 2026-09-30, before the freeze, on instrument data only |

---

## 1. Hypotheses

Four explanations of the v1 plateau, each paired with an experiment that can separate it from
the others (strong inference, Platt 1964). They are not mutually exclusive.

- **H_obs:** velocity is unobservable in a single frame under an action space that commands
  speed. Two or more ordered frames recover it.
- **H_reward:** the v1 progress-rate reward caused the plateau. Its stated mechanism is already
  refuted (Phase 0). The factor stays in the study.
- **H_capacity:** stacking helps because it enlarges the input and the network.
- **H_dones (new):** finding I3. `src/run.py` overwrites `next_done` after `env.reset()`, which
  flips the sign of the terminal advantage on crash transitions (−6.00 → +1.47 on the 6-step
  fixture) `[observed]`.

## 2. Structure

| tier | role | where it runs |
|---|---|---|
| Testbed (§4) | the mechanism is sufficient and has the predicted signatures, under a validated instrument | local |
| Benchmarks (§5) | the stacking and capacity signatures hold in standard environments nobody here designed | local |
| DeepRacer (§6) | which hypothesis explains the actual plateau | PACE ICE |

Phase 0 (analytic refutation) and Phase 1 (budget and hyperparameter elimination) are complete
and are not re-run.

---

## 3. Shared protocol machinery

- **`protocol/protocol.yaml`**: every cell, seed, budget, endpoint, threshold and prediction in
  §4-§6, in machine-readable form. Each cell has a config hash.
- **Freeze:** `protocol.yaml` and this document are committed and tagged **`prereg-v8`** after
  the §4.2 and §4.3 gates pass and before any outcome run. Outcome runs are the testbed blind
  and stacking arms, all benchmark arms except full observation, and every DeepRacer cell.
- **`protocol/deviations.yaml`**: every change after the freeze, with date, reason, and whether
  outcome data had been seen. It starts empty.
- **Analysis gate:** the analysis refuses any run whose config hash does not match
  `protocol.yaml`.
- **Revision audit as data:** `results/revision_audit.csv`, generated from git history plus a
  hand-maintained `protocol/revision_classification.yaml`. It has one row per revision 1-8:
  date, commit, what changed, and whether outcome data had been seen when it changed.
- **One command:** `python -m analysis.all` regenerates every table, CSV and figure in
  `results/` from raw run files. No number reaches `results/` by hand.

---

## 4. Testbed

### 4.1 Environment changes

All new behaviour is configuration on `TestbedConfig`, with defaults that reproduce Revisions
1-7 exactly, so the voided configurations stay runnable for the audit.

| switch | Revision 8 value | why |
|---|---|---|
| `texture_period` | 4 cells. The observation gains `sin`, `cos` of `2π·x/P` at the continuous position `x`. | Every step changes the observation, as a camera image does. Two ordered frames give displacement, which is speed (unaliased because speed ≤ 1.2 < P/2). One frame gives neither. |
| `random_track` | a new track per episode, with corners at spacing drawn from a distribution and limit speeds `U[0.55, 1.15]` m/s | No timing can be memorised, and speed knowledge is needed at every corner, so the observability gap compounds. |
| `speed_noise_sigma` | from the §4.2 grid | Additive Gaussian noise on speed each step. Without speed feedback, the blind agent's speed spreads (stationary sd ≈ σ/√(1−inertia²) `[theoretical]`), which closes the §0.1 loophole. |
| `num_rays` (horizon) | from the §4.2 grid | Revision 3's "braking > horizon" invariant is **retracted** (§0.2). The horizon must allow a sighted agent to brake from top speed. |
| `reward` | `'delta'`: progress made this step; a crash terminates with no further reward | Makes "go far without crashing" the objective, with no crawling optimum (finding C2). |
| `cap_mode` | `'timeout'`: the cap is a truncation and the learner bootstraps through it (Pardo et al. 2018) | The cap stops defining the task. The objective becomes distance covered in `max_episode_steps`. |
| `max_episode_steps` | 400, track long enough never to finish | |
| `stack_mode` | `'ordered'` / `'shuffled'` / **`'repeated'`** | §0.3 |
| `inertia` | 0.96 default, varied in T5 | unchanged |
| `first_severe_corner_at` | unset, or {100, 150, 200} for T4 | places one corner with limit 0.6 m/s; the rest stay random |

**Primary endpoint (testbed):** *normalized distance*, the distance covered in the episode
divided by the full-information optimum's distance on the same track (§4.2). Per run, the
endpoint is the mean over episodes ending in the final 10% of training steps. Crash rate and
episode length are descriptive only.

### 4.2 Ceiling gate (before any training)

For each candidate configuration:

1. **Full-information optimum:** the speed-envelope reference of §0.6, per track, on 1,024 held-out tracks. For each track this is the best achievable distance and the denominator of the endpoint.
2. **Observation-class ceilings:** for blind k=1, repeated k=4, shuffled k=4, ordered k∈{2,3,4}
   and sighted k=1, the best stochastic policy found by the vectorised PPO optimiser of §0.6. These are **best-found lower bounds**, and are reported as such.
3. **Information measure:** speed-decoding R² for each class, as in §0.3.

**Pass criteria (all must hold):**

- **G1** blind k=1 ceiling ≤ **0.75**, so there is a gap to detect.
- **G2** ordered k=2 ceiling ≥ **0.90**, so one finite difference closes it.
- **G3** sighted k=1 ceiling ≥ **0.90**, so the horizon allows competent play.
- **G4** repeated k=4 within **0.03** of blind k=1, and decoding R² within 0.05 of it, so the
  capacity control has no information.
- **G5** at `inertia = 0`, blind k=1 ceiling ≥ **0.90**, so the gap vanishes when speed is not
  hidden.

**Configuration search, declared in full:** `speed_noise_sigma` ∈ {0.01, 0.02, 0.04} ×
mean corner spacing ∈ {40, 80} cells × `num_rays` ∈ {52, 64}, searched in lexicographic order
(smallest σ, then widest spacing, then fewest rays). The first configuration passing G1-G5 is
adopted, and every configuration evaluated is logged to `results/ceiling_search.csv`. **If
none passes, STOP and report BLOCKED.** The grid is not extended without a new revision.

The ceilings also fix the T5 predictions (§4.4). Computing them is part of the instrument and
involves no trained agent.

### 4.3 Learnability gate (sighted arm only)

PPO with the shared core and v2 hyperparameters trains the **sighted k=1** arm at budgets
{1M, 2M, 4M} steps, 5 seeds each, in that order. The smallest budget at which the seed-mean
endpoint is ≥ **0.70 × the sighted ceiling** becomes the production budget for every testbed
arm. If 4M fails, STOP and report BLOCKED. No blind, stacked, repeated or shuffled arm trains
before `prereg-v8`.

The between-seed variance of the passing sighted runs feeds the §4.5 power analysis.

### 4.4 Grid

| # | arms | prediction under H_obs |
|---|---|---|
| T2 | k ∈ {1, 2, 3, 4}, ordered | k=2 > k=1 (superiority); k=3 and k=4 equivalent to k=2 within ±0.05 |
| T3 | sighted k=1 · GRU k=1 · ordered k=4 · **repeated k=4** · shuffled k=4 (secondary) | repeated equivalent to k=1 within ±0.05; ordered k=4, sighted and GRU each > k=1; shuffled between k=1 and ordered k=4 |
| T4 | k=1, `first_severe_corner_at` ∈ {100, 150, 200} | on crash episodes, regressing mean crash distance on corner position gives a slope in [0.8, 1.2]. If blind crash rate < 5% in any arm, T4 is reported as **not testable**. It is not a gate. |
| T5 | inertia ∈ {0, 0.75, 0.96} × k ∈ {1, 4} | the (k=4 − k=1) effect is present (CI excludes 0) where the §4.2 ceiling gap ≥ 0.10, and equivalent to 0 within ±0.05 where the gap < 0.03. Inertia values whose gap falls between are reported descriptively. |

T1 (reward × observability) is **dropped** from the testbed. The reward question is answered
where it matters, in DeepRacer cells A, B and C.

### 4.5 Seeds

A power analysis on the §4.3 sighted between-seed variance, for 80% power to detect a 0.10
endpoint difference at the Holm-adjusted α. It is floored at 10 seeds and capped at 20. The
count is written into `protocol.yaml` before the freeze.

---

## 5. Standard benchmarks with velocity removed

| environment | observation kept | velocities removed |
|---|---|---|
| CartPole-v1 | x, θ | ẋ, θ̇ |
| Acrobot-v1 | cos/sin θ₁, θ₂ | θ̇₁, θ̇₂ |
| LunarLander-v3 | x, y, angle, leg contacts | vx, vy, angular velocity |

- **Arms per environment:** full observation (positive control) · masked k=1 · masked k=2 ·
  masked k=4 ordered · masked k=4 **repeated** · masked k=4 shuffled · masked GRU.
- **Algorithm:** the shared PPO core. Hyperparameters and budgets are the published
  rl-baselines3-zoo PPO settings for each environment, pinned in `protocol.yaml` and identical
  across arms.
- **Gate:** the full-observation arm must reach the zoo's reported score within 10% at the
  pinned budget, across 5 seeds. An environment that fails is dropped and recorded in
  `deviations.yaml` before its other arms run.
- **Endpoint:** mean episodic return over the final 10% of steps, normalized per environment
  by the full-observation arm's IQM.
- **Seeds:** 10 per arm.
- **Predictions:** k=1 < full; k=2 and k=4 equivalent to full within ±0.05 normalized; repeated
  equivalent to k=1 within ±0.05; shuffled strictly between k=1 and ordered k=4.

---

## 6. DeepRacer confirmation (PACE ICE)

`reInvent2019_wide`, seeds 0-4, **700,000 steps** (v2's annealing budget, §0.4). The v2
hyperparameters are held constant: lr 1.0e-4 annealed, ent_coef 0.015, γ 0.99, λ 0.95, clip
0.2, 512-step rollouts. **No early stopping:** the endpoint needs the full run.

| cell | reward | frames | dones | role |
|---|---|---|---|---|
| C | v1 ratio | 1 | as archived (bug) | control: reproduce the plateau. **Gate.** |
| P | v2 + racing line | 4 ordered | as archived (bug) | **positive control: reproduce v2's escape. Gate.** |
| A | v1 ratio | 4 ordered | bug | frame stacking alone |
| D | v1 ratio | 2 ordered | bug | the step: D should match A |
| E | v1 ratio | 4 **repeated** | bug | capacity control (§0.3) |
| B | v2 + racing line | 1 | bug | reward change alone |
| F | v1 ratio | 1 | **fixed** | H_dones |

35 runs, 24.5M simulator steps.

**Per-seed criteria** (carried forward, with the budget extended to 700K):

- *plateau*: every 30K-step bin's mean episodic length in [28, 42] and last-bin − first-bin
  < 5.
- *escape (primary)*: two consecutive bins > 50.
- *escape (secondary)*: last bin exceeds first bin by > 15.
- *no-escape*: neither escape criterion met by 700K.

**Cell verdicts:** a cell *escapes* if ≥ 3 of 5 seeds meet an escape criterion. C
*reproduces* if ≥ 4 of 5 seeds meet the plateau criterion. **If C does not reproduce, or P
does not escape, the other cells are reported descriptively and support no hypothesis.**

**Endpoint:** mean episodic length over the final 10% of steps. Cells are compared by IQM
difference with a stratified bootstrap 95% CI. **Holm family:** A−C, D−C, E−C, B−C, F−C, and
the D−A equivalence test (margin ±10 steps).

**Predictions:**

| hypothesis | predicted pattern |
|---|---|
| H_obs | C plateaus; A and D escape and are equivalent; E does not escape; B shows at most a small effect; F does not escape |
| H_reward | B escapes; A does not |
| H_capacity | E escapes with A; D falls between C and A |
| H_dones | F escapes |
| none | no cell other than P escapes: H_obs, H_reward and H_dones are all wrong for this environment, and that is the reported outcome |

**Power statement:** before launch, the minimum detectable IQM difference at n=5 is computed
from C-like variance, bootstrapped from the archived v1 run's per-episode lengths, and written
into `protocol.yaml`. A non-significant comparison is interpreted against that number.

**Geometry prediction, restated from measurement.** The throughput probe (§7) logs the car's
pose every step. From it we measure the simulator timestep and the minimum turning radius at
each speed tier, replacing the assumed 0.165 m wheelbase. The kinematic prediction of §5.3 in
the superseded spec is then recomputed and written into `protocol.yaml` **before any cell
runs**. It passes if cell C's final-window IQM episode length is within ±20% of the predicted
step.

---

## 7. DeepRacer infrastructure

1. **Per-run configuration, no shared mutable files.** `run.py` gains `--reward v1|v2`
   (computed client-side, `deepracer_gym.py:77`), `--seed`, and `--fix-dones` (default off).
   `DR_STACK_MODE=ordered|repeated` is added, with DeepRacer's frame stacking reusing
   `src/framestack.StackBuffer`. The resume guard, which already refuses a changed frame
   count, also refuses a changed reward, stack mode, dones mode, seed or budget.
2. **Job isolation:** gym, Gazebo and ROS ports derived from `SLURM_JOB_ID` and
   `SLURM_ARRAY_TASK_ID`; a unique Apptainer instance name and overlay directory per job; a
   per-job read-only copy of `configs/`.
3. **SLURM array** over a committed run manifest (array index → cell, seed). CPU-only, so
   ICE's GPU caps do not apply. `--requeue`, plus a signal before walltime that triggers a
   full-state checkpoint for resume.
4. **Throughput and geometry probe:** 2,000 steps of cell C on ICE, recording steps/s, CPU
   model, simulator restarts and per-step pose. **Must run before the 2026-10-05 maintenance.**
5. **Raw outputs per run:** `episodes.csv` (global step, length, progress, return, end reason)
   and `manifest.json` (git SHA, cell, seed, config hash, host, steps/s). The analysis reads
   only these.

**Tests:** manifest mapping; port uniqueness across array tasks; `--fix-dones` against the I3
fixture (fixed → terminal advantage −6.0000, archived → +1.4741); repeated-stack dimensions
and zero speed information; the resume guard; a 200-step local Docker smoke run.

---

## 8. Sequence

| when | work |
|---|---|
| now → 2026-10-04 | §7 infrastructure; probe on ICE; testbed §4.1 changes; §4.2 ceiling gate; §4.3 learnability gate; benchmark full-observation gates; power analyses; freeze `prereg-v8` |
| 2026-10-05 → 10-08 (ICE down) | testbed grid and benchmark arms, locally |
| 2026-10-09 → | DeepRacer array; analysis pipeline over results as they land |

If the gates are not passed by 2026-10-04, the DeepRacer array waits for them. The freeze is
what makes the DeepRacer predictions pre-registered.

## 9. Definition of done

- [ ] §4.2 ceiling gate passes, or BLOCKED is reported with `results/ceiling_search.csv`
- [ ] §4.3 learnability gate passes, and the production budget is set
- [ ] Benchmark full-observation gates pass, or drops are recorded
- [ ] Power analyses run and seed counts written to `protocol.yaml`
- [ ] Geometry prediction restated from measured probe values
- [ ] `prereg-v8` tagged before any outcome run
- [ ] T2-T5 and the benchmark arms run at the declared seed counts
- [ ] All 35 DeepRacer runs complete, or failures recorded in `deviations.yaml`
- [ ] `python -m analysis.all` regenerates every result, including the revision audit
- [ ] Each prediction in §4.4, §5 and §6 marked confirmed, refuted, or not testable, with no
      post-hoc endpoint changes

Done is a stated verdict. "The ceiling gate blocks", "C does not reproduce" and "no cell
escapes" are all complete outcomes.
