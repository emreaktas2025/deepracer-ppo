# Testbed validity — findings that block the T1–T5 sweep

**Date:** 2026-09-08, updated 2026-09-09 · **Status:** C1-C3 resolved (spec Revisions 2-3); a third failure of the same family found after the grid ran (F4, below)
**Branch:** `testbed-foundations` · **Plan:** `docs/plans/2026-09-08-testbed-foundations.md` (in the history at the tag `results-v8`)
**Spec:** `docs/specs/2026-09-08-observability-plateau-study-design.md`

The testbed described in spec §4 is built, tested and behaves as its plan specified. **It does
not, as configured, model the pathology the study exists to measure.** Every finding below
traces to the spec and plan, not to the implementation: `testbed/env.py` is verbatim the plan's
Task 7 code block.

All numbers here are `[observed]`, measured during the final whole-branch review of commit
`335aae4`, and reproducible from the committed code.

---

## C1 — The pathology is not instantiated

**Claim under test (spec §4):** the agent must be unable to survive the corner without
information it cannot obtain from position alone.

**Finding:** it can. A velocity-blind, single-frame, **memoryless** policy — *brake if any ray
shows the corner, else full speed* — survives every configuration in the design:

| config | episode length | crashed |
|---|---|---|
| `length=200, corner@40, inertia=0.75` | 179 | no |
| `length=300, corner@60, inertia=0.75` | 261 | no |
| `length=200, corner@120, inertia=0.90` | 182 | no |

**Mechanism.** Braking from 1.2 m/s below the corner's 0.990 m/s limit costs:

| inertia | brake steps | brake distance (cells) | sensor horizon |
|---|---|---|---|
| 0.00 | 1 | 0.50 | 8 |
| **0.75** | **2** | **1.92** | **8** |
| 0.90 | 4 | 4.17 | 8 |
| 0.95 | 7 | 7.51 | 8 |
| 0.97 | 12 | 12.93 | 8 |

At the study's `inertia = 0.75` the agent has **four times more lookahead than it needs**.
Velocity is hidden but *irrelevant*.

**Consequences.** T1, T2 and T3 have no effect to detect. T5's falsification condition ("at
inertia = 0 the effect must vanish") is uninformative, because the effect is already absent at
inertia 0.9.

**Invariant that must hold for the design to work:**
`braking_distance(inertia, tiers) > NUM_RAYS` — requiring roughly `inertia ≳ 0.96`, or
`NUM_RAYS ≈ 2`. Whatever is chosen should be pinned by a test.

## C2 — Both reward forms make the slowest tier optimal

`testbed/env.py::_reward` pays the **cumulative** progress fraction on every step, so total
return ≈ `L / 2v` — inversely proportional to speed. Constant-tier rollouts at the default
config:

| reward | tier 0.5 | tier 0.8 | tier 1.2 |
|---|---|---|---|
| `absolute` | len 401, return 198.0 | len 252, return 124.0 | len 37, return 3.3 (crash) |
| `ratio` | len 401, return 190.7 | len 252, return 187.8 | len 37, return 30.5 (crash) |

401 steps is also the **maximum attainable episode length**, and it is attained by *always
slowest*. So the pre-declared primary endpoint's global optimum is a constant policy requiring
no observation at all.

`env.py` carries a comment asserting that speed-scaled distance prevents "the slowest tier is
trivially optimal and velocity irrelevant". It does not, on its own: with reward paid per step
and no step budget, it produces exactly the outcome the comment claims to prevent.

**Consequence for T1 specifically:** under `ratio` the optimum sits near 199 steps versus 401
under `absolute`, so the two reward arms have **structurally different optimal episode
lengths**. That guarantees a large "reward main effect" on the endpoint which is an artifact of
reward shape rather than learning — the opposite of T1's pre-declared prediction of a small one.

**Fix direction (a design decision, not a bug fix):** per-step *delta* progress plus a time
cost, or a fixed step budget with a completion bonus — anything that makes finishing beat
dawdling.

## C3 — The acceptance gate passes with velocity hidden

`tests/test_testbed_train.py::test_agent_learns_when_velocity_is_observable` exists to prove the
testbed can learn the observable task. Running it with the same config, seed and budget,
flipping only `include_velocity`:

| condition | episodes | first-20 | last-20 | Δ |
|---|---|---|---|---|
| `include_velocity=True` | 890 | 303.9 | 368.0 | **+64.1** |
| `include_velocity=False` | 795 | 320.4 | 394.2 | **+73.8** |

Both clear the `+5` gate by an order of magnitude, and **the blind run does better**. The gate
cannot fail for the reason it claims; it is detecting the C2 slowdown.

Supporting decomposition, measured separately over 300k steps: crash rate fell 20% → 5% *and*
surviving episodes independently slowed (mean episode-average speed 0.833 → 0.753). The
slowdown alone predicts a truncate-length rise to 396.4 against 396.5 observed — so essentially
all of the length gain is the agent driving slower.

**C1, C2 and C3 are one defect seen from three sides.**

---

## I3 — A pre-existing `dones` bug in the DeepRacer tier

Not introduced by this branch, and **not fixed** — it is a spec-level decision.

`src/run.py` sets `next_done = tensor(float(terminated or truncated))` at the end of a terminal
step, then inside the termination branch, after `env.reset()`, overwrites it with
`next_done = tensor(0.0)`. Since `done_buf[step] = next_done` runs at the top of the *next*
iteration, `done_buf` carries `0.0` for the first state of every new episode when it should
carry `1.0`. `compute_gae` uses `next_nonterminal = 1.0 - dones[t+1]`, so at each episode
boundary it bootstraps the new episode's initial-state value into the terminating step.

**Magnitude**, on a 6-step fixture with a flat critic (V ≈ 5) and a −1 terminal reward:

| | terminal advantage | return target |
|---|---|---|
| correct `dones` | −6.0000 | −1.0000 |
| `run.py`'s `dones` | **+1.4741** | +6.4741 |

The terminal advantage **flips sign** — crashing scores better than average. At v1's ~34-step
episodes inside 512-step rollouts that is ~15 corrupted terminal transitions per update, and
they are precisely the crash transitions.

Two corroborations that this is a bug rather than a convention: `run.py`'s own zmq-recovery path
leaves `next_done = 1.0` and is *not* overwritten, and `testbed/train.py` uses the correct
convention.

**Why it matters to the study.**

- It is **constant across v1, v2 and every planned cell**, so the C vs A vs B internal
  comparison remains valid. It does not explain the v1→v2 difference.
- But it is a live, untested candidate for the plateau's **absolute level**, and it is exactly
  the *value-function fit* candidate `README.md` already lists as open. A cheap, high-value
  experiment now exists: fix it and rerun cell C.
- Fixing it changes DeepRacer training dynamics, breaking comparability with the archived runs
  whose telemetry calibrated the pre-declared criteria in spec §6.

Either decision needs a sentence in the write-up.

---

## What is not in question

The engineering underneath these findings was independently verified during the final review:

- The PPO extraction is **bit-for-bit behaviour-preserving**: the pre-extraction update rule was
  reconstructed from `a93c91d` and run against `ppo_core.ppo_update` on an identical seeded
  fixture, giving **max parameter difference 0.0** and all six stats identical to 1e-12. A
  differential test now pins this permanently (`tests/test_ppo_core.py`).
- `ppo_core.py` is the only PPO implementation in the repository.
- No simulator coupling leaks into the portable tier; the testbed imports nothing from
  `deepracer_gym` or `src.transforms`.
- The zero-compute geometry check reproduces byte-identically.

## Decision required

Before any T1–T5 cell runs, the spec owner must decide on C1 and C2 (the instrument's design)
and on I3 (whether to fix the DeepRacer `dones` bug and what that does to the archived-run
calibration). Running the sweep on the instrument as configured would produce a null result
that means nothing — and reporting it as evidence about H_obs would be precisely the error this
project exists to name.


---

# F4 — The grid ran, and nothing crashed (2026-09-09)

Revisions 2-5 fixed C1-C3, both instrument gates passed, and the 170-run grid completed at
2,000,000 steps per run. **`crash_rate` was 0.00-0.01 in every cell of every experiment**
`[observed]` (`deepracer/sweeps/verdict.txt`). The pathology never occurred.

`mean_len` sat at 483-499 against a 500-step cap in every arm, so each cell was decided by
whether the agent beat the clock, not by whether it could anticipate a corner.

## Why the gates passed anyway

§5.0's validity gate runs a **hand-written** reference policy that drives flat out; it crashes
20/20, as designed. Learned policies found an option the gate cannot express: **dawdle just below
the corner's limit speed**. They never crash and mostly run out of clock. The cap of 500 against a
358-step fastest traverse left 40% slack — enough for a middling constant speed to nearly finish
while never being fast enough to be at risk.

## What this voids

- **T1's null, T2's flat curve in `k`, T5's absent effect: void as evidence about H_obs.** They
  say that in a task where nobody crashes, frame depth does not matter.
- **T3's effects are real but off-target.** Explicit velocity 0.857 versus a 0.288 blind baseline
  is a large, genuine effect — on *finishing in time*, not on shedding speed for a corner. It also
  explains why the shuffled capacity control fired at 0.672: extra input width helps a
  speed-regulation race regardless of temporal ordering.
- **T4 was structurally untestable.** Its prediction is about *where* a blind agent crashes; with
  no crashes there are no positions to regress.

## The pattern — the finding that matters most

| revision | the instrument's flaw | what the check tested | what a trained agent did |
|---|---|---|---|
| 1 | velocity hidden but irrelevant (braking 1.92 cells vs 8-cell horizon) | my arithmetic about braking distance | a memoryless policy survived everything |
| 3 | corner too close to reach speed (40 cells vs ~60 needed) | braking distance at *top* speed | arrived at 1.07 m/s, braked easily |
| 6 | crashes avoidable by dawdling | a hand-written flat-out policy | learned to idle below the limit |

Each time the validity check tested **a property the designer reasoned about** rather than **what
a trained agent actually does**, and each time the gap was found only by measurement. Three
independent instances, each caught by a different check, none caught by reasoning.

This is the same class of error as the paper's central claim — a confident, plausible causal
story that survives scrutiny until something measures it — committed by the author of that claim,
inside the instrument built to demonstrate it. It belongs in the write-up as a finding, not as an
embarrassment to be smoothed over.

## Fix (spec Revision 6)

1. `max_episode_steps` 500 → **400** — 12% slack over the fastest traverse, so the agent must
   average ~1.0 cells/step against a 1.2 top tier, arrive at the corner fast, and brake.
2. **The validity gate must run a trained agent.** A blind policy trained to convergence must
   still crash at a materially non-zero rate. The reference-policy check stays as a necessary but
   insufficient precondition.
3. **Crash rate becomes an interpretation precondition** — a non-zero blind-arm crash rate is
   required before any arm's verdict may be read as evidence about H_obs.
