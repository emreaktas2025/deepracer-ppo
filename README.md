# DeepRacer PPO: a fix that worked, and three explanations for it

A PPO agent trained end to end from stereo cameras and LIDAR in the AWS DeepRacer simulator
stalled early in training: episodes ended after about 34 steps, at roughly 13% of a lap. I
rewrote the reward, training recovered, and I wrote up why the old reward had been the
problem.

That explanation was wrong. This repository is the study I ran to find out what was actually
going on: a pre-registered experiment across three tiers and 605 training runs, plus the
follow-up it led to.

**What it found**

1. **The reward explanation was wrong.** A behaviour-ranking analysis that needs no simulator
   refutes it in under a second.
2. **My replacement hypothesis, partial observability, is real but secondary.** The agent
   chooses a speed tier while unable to see its own speed. In a controlled testbed, hiding
   speed costs performance exactly where theory says it should. In DeepRacer it was not what
   held the agent back.
3. **The dominant cause was a one-line bug in how the trainer handled episode boundaries.**
   Generalized advantage estimation was bootstrapping every crash from the first state of the
   *next* episode. Fixing that line alone, with the old reward and a single frame, takes the
   agent from 17% to 96% lap progress, and all five seeds leave the stall.

The third result is the largest effect in the study and also the least protected: it is
descriptive and exploratory, not a confirmed pre-registered test. [Limits](#limits) says
exactly why.

![DeepRacer: episode length per cell over 700K steps](results/figures/deepracer_curves.png)

*Seven DeepRacer configurations, five seeds each. Six of them train with the bug. The bottom
right panel is the only one with the bug fixed, and it has its own y-axis.*

---

## The bug

The trainer stores, for each step, whether that step's observation starts a new episode. After
an episode ended it reset the environment and then overwrote the flag:

```python
# simplified from deepracer/src/run.py
next_done = float(terminated or truncated)   # 1.0 when the episode just ended
if terminated or truncated:
    obs, info = env.reset()
    next_done = 0.0                          # the bug: the reset wipes the flag
```

GAE uses that flag to decide whether to bootstrap across a step
([`ppo_core.compute_gae`](deepracer/src/ppo_core.py)). With the flag wiped, a terminal
transition is treated as an ordinary one, and its TD error becomes

```
delta_T = r_T + gamma * V(s_0') - V(s_T)        correct:  delta_T = r_T - V(s_T)
```

where `s_0'` is the first state of the next episode. On top of that, GAE chains the next
episode's advantages back into the crash.

So a crash is credited with the value of a fresh start. Whenever the critic rates a fresh start
above the state the agent was about to continue into, crashing looks better than driving on:

```
with the bug:        crash preferred  iff  gamma * [V(s_0') - V(s_T+1)]  >  r_continue - r_crash
with correct flags:  crash preferred  iff  r_crash  >  r_continue + gamma * V(s_T+1)
```

On a six-step test fixture the terminal advantage goes from −6.00 with correct flags to +1.47
with the bug: the sign flips. The fix is one flag, `--fix-dones`, which keeps the value at 1.0.

I found the bug by accident while building the testbed. It went into the study as the last of
four hypotheses.

---

## Results

### DeepRacer: 7 configurations × 5 seeds, 700K steps each

| Cell | Reward | Frames | Episode flags | Seeds escaped | Episode length (steps) | Lap progress |
|---|---|---|---|---|---|---|
| C (control) | old | 1 | bug | 2 / 5 | 43.0 | 17.1% |
| A | old | 4 stacked | bug | 3 / 5 | 48.6 | 19.9% |
| D | old | 2 stacked | bug | 3 / 5 | 51.4 | 21.3% |
| E (capacity control) | old | 4 copies of one frame | bug | 4 / 5 | 58.9 | 25.2% |
| B | new | 1 | bug | 2 / 5 | 42.6 | 16.3% |
| P (positive control) | new | 4 stacked | bug | 4 / 5 | 116.9 | 46.8% |
| **F** | **old** | **1** | **fixed** | **5 / 5** | **305.1** | **95.6%** |

Episode length and lap progress are interquartile means over the final 10% of training
([`results/tables/deepracer_cells.csv`](results/tables/deepracer_cells.csv)).

- With the bug, the five cells other than P end off-track in essentially every episode for the
  whole run. With it fixed, 6.9% of episodes end off-track by the last 30K steps.
- F pulls away from the control in the first 30K steps in every seed and passes 50 steps per
  episode by 60–90K. The earliest any bugged run gets there is 240K.
- Stacking frames barely helps while the bug is present, and the capacity control, which adds
  network input without adding any speed information, does at least as well as real stacking.
  That is the opposite of what my hypothesis predicted.

### Replicating the bug where I control everything

To check that the bug, not something specific to DeepRacer, produces this, I added it back into
the testbed as an off-by-default switch and ran 40 more runs. This follow-up was planned after
seeing the DeepRacer result, so it is exploratory; its plan was committed before its data
existed.

![Testbed replication of the bug](results/exploratory/dones/e3_testbed.png)

| | Score (fraction of a strong reference) |
|---|---|
| speed hidden, correct flags | 0.629 |
| speed hidden, bug | 0.328 |
| speed recoverable from 4 frames, correct flags | 0.711 |
| speed recoverable from 4 frames, bug | 0.350 |

The bug costs 0.30 of the reference score. Being able to see speed is worth 0.08. Ten seeds per
arm, 95% intervals in [`results/exploratory/dones/`](results/exploratory/dones/).

### The registered predictions

Everything below was fixed in [`protocol/protocol.yaml`](protocol/protocol.yaml) and tagged
`prereg-v8` before any of these runs existed. Full clause-by-clause results are in
[`results/summary.md`](results/summary.md).

| Tier | Prediction | Outcome |
|---|---|---|
| Testbed | Speed matters only where it is hidden: effect absent at inertia 0, present at 0.75 and 0.96 | **Confirmed** |
| Testbed | Ordered frames, an explicit speed input and a recurrent policy each beat the blind agent; repeated frames do not | Confirmed on all four; one secondary clause inconclusive |
| Testbed | Two frames are enough: a step at k=2, then flat | Inconclusive. The gain arrives gradually by k=4 |
| Testbed | Crash distance tracks the position of the first hard corner | **Refuted** (slope 0.55 against 0.8–1.2) |
| CartPole, Acrobot, LunarLander | Removing velocities hurts | Confirmed in all three |
| CartPole, Acrobot, LunarLander | Stacking restores full performance within ±5% | **Refuted** in CartPole and LunarLander, inconclusive in Acrobot |
| DeepRacer | The four hypotheses (observability, reward, capacity, episode flags) | **Not testable**: the control reproduced the stall in 2 of 5 seeds, and 4 were required |
| DeepRacer | Stall length predicted from measured car geometry | **Refuted** (predicted 10.8 steps, observed 43.0) |

![Testbed dose-response](results/figures/testbed_t5_dose_response.png)

---

## Limits

Read these before quoting the headline.

- **The DeepRacer tier confirms nothing in the registered sense.** Its control had to reproduce
  the stall in 4 of 5 seeds and did so in 2. By the rule I wrote in advance, every DeepRacer
  cell is then descriptive. The stall was calibrated on a 300K-step run; at 700K, two control
  seeds drifted out of it.
- **The episode-flag result rests on one cell at five seeds, plus a post-hoc replication.** The
  effect is large and consistent, and it has a worked mechanism, but nothing here is a
  confirmed test of it.
- **Observability in DeepRacer is untested with correct flags, not refuted.** Every stacking,
  capacity and reward cell ran with the bug. No cell crosses the fix with stacking or with the
  new reward.
- **Trained testbed agents sit well below what their observations allow.** With two ordered
  frames the best policy found reaches 0.94 of the reference; PPO at the study budget reaches
  0.63. The missing step at k=2 is a statement about learning in 1M steps, not about
  information.
- **Five seeds is few.** Intervals are bootstrap intervals on interquartile means, and the
  minimum detectable effect was computed before launch.
- **Frame stacking as a way to recover velocity is not new.** The contribution here is the
  diagnosis and the protocol, not the mechanism.

---

## How the study was run

| Tier | What it is for | Size |
|---|---|---|
| **Testbed** | A minimal racing task where speed can be hidden, revealed or made irrelevant on demand. Before any agent trained, a gate computed the best achievable score for each observation class, so the instrument was validated against the whole policy class rather than a policy I wrote by hand. | 18 cells × 20 seeds |
| **Benchmarks** | CartPole, Acrobot and LunarLander with velocities removed, at published hyperparameters. They answer the objection that the testbed was built to give its own answer. | 3 environments × 7 arms × 10 seeds |
| **DeepRacer** | The original setting. Seven cells that separate the four hypotheses, with a control that must reproduce the stall and a positive control that must reproduce the recovery. | 7 cells × 5 seeds, 24.5M simulator steps |

One PPO implementation is shared by every tier, so the algorithm is never a difference between
them.

**Pre-registration.** Cells, seeds, budgets, endpoints, thresholds, predictions and decision
rules are generated into one file and tagged before any outcome run. The analysis refuses a
protocol file that differs from the tagged one, and refuses any run whose configuration hash,
budget, seed or launch commit does not match.

**Statistics.** Interquartile means with stratified-bootstrap intervals (10,000 resamples).
Superiority and equivalence are separate tests with three outcomes each, so an underpowered
equivalence test reads "inconclusive", never "refuted". Two Holm families; every other
prediction is a conjunction of individually tested clauses.

**The instrument failed four times first.** Four earlier testbed designs each passed my
reasoning and failed measurement: a memoryless blind policy survived, the corner arrived before
the car reached speed, agents learned to idle below the limit, and a blind agent that mixes
speeds at random matched a sighted one. Each time the check had covered policies I picked, not
the policy class. That history is kept as data in
[`results/revision_audit.csv`](results/revision_audit.csv), and the voided runs are still in
the repository.

Design documents: [the study design](docs/specs/2026-09-27-observability-study-rev8-design.md),
[the phase plans](docs/plans/), [the exploratory plan](docs/exploratory/2026-10-02-dones-mechanism.md),
and [`DONE_STATE.md`](DONE_STATE.md), which describes the whole project with a source for every
number.

---

## The reward investigation

The first reward used progress *per step* as its main term:

```python
progress_rate   = (progress / 100.0) / max(steps, 1)
progress_reward = min(1.0, progress_rate * 200.0)      # = min(1, 2p/t)
```

Replacing it with absolute progress plus milestone bonuses coincided with training recovering.
My original write-up said the ratio "silently rewards crashing", because `p/t → 0` as episodes
lengthen.

That is not true. For an agent progressing at a steady rate, `p` is proportional to `t`, so
`p/t` is constant. And every on-track reward is positive, so ending an episode forfeits all
remaining reward.

[`analysis/phase0_reward_analysis.py`](analysis/phase0_reward_analysis.py) makes this concrete.
It rolls out nine hand-specified driving behaviours, from fast and clean to crashing early, and
ranks them by return under both rewards. Under the old reward the two crash behaviours rank 8th
and 9th of 9. At the discount actually trained with, fast clean driving ranks first under both
rewards. What changes the ranking is the discount factor, not the reward's shape (selected
rows of the script's output; the last column of each pair is the rank of fast clean driving):

```
 gamma | old reward: winner   fast | new reward: winner   fast
----------------------------------------------------------------
   1.0 | slow_clean              5 | slow_clean              6
 0.999 | slow_clean              4 | slow_clean              6
 0.995 | medium_clean            2 | slow_clean              3
  0.99 | fast_clean              1 | fast_clean              1   <- trained here
  0.95 | fast_clean              1 | fast_clean              1
```

A second analysis ([`analysis/phase1_plateau_telemetry.py`](analysis/phase1_plateau_telemetry.py))
rules out training budget and hyperparameters as the difference between the two runs. That left
frame stacking and the reward change confounded, which is what the study was designed to
separate.

One caveat: the new-reward column is computed on that reward's fallback path, without
racing-line data. Code inspection suggests the original run trained on the same fallback, but
that is not settled.

---

## The agent

**Observation.** Up to four stacked frames, each a stereo pair of 120 × 160 grayscale camera
images and a 64-beam LIDAR scan: 153,856 values at four frames.

**Actions.** 15 discrete actions: three speed tiers (0.5, 0.8, 1.2 m/s) crossed with steering
from −30° to +30°, finer at higher speed.

**Encoder.** Asymmetric, because cameras and LIDAR carry different information.

- LIDAR: two 1D convolutions, then a linear layer to 32 dimensions.
- Cameras: two 2D convolutions with weights shared between the left and right eye, two more
  over the concatenated maps, then a linear layer to 96 dimensions.
- The two are concatenated into a 128-dimensional latent. The actor (15 logits) and the critic
  each put their own 256-unit hidden layer on top of it.

**PPO.** Learning rate 1e-4 with linear annealing, γ = 0.99, λ = 0.95, clip 0.2, 512-step
rollouts, 4 epochs, minibatch 128, gradient-norm clip 0.5, entropy coefficient 0.015.

**Robustness.** The simulator runs as a separate container over ZMQ and fails often. Steps and
resets are wrapped in retry-and-restart logic, runs checkpoint their full state, and a run
resumed after a walltime limit continues its counters and refuses to resume as a different
configuration.

---

## Before the study: the original agent

These results came first and motivated everything above. They are background, not evidence:
one seed, five evaluation episodes per cell, and all of them trained with the bug.

Time trial, trained as a curriculum over three tracks:

| Track | Mean progress | Laps |
|---|---|---|
| reInvent2019_wide | 52.0% | 2 / 5 |
| reInvent2019_track | 13.9% | 0 / 5 |
| Vegas_track | 10.3% | 0 / 5 |

Object avoidance and head-to-bot, fine-tuned from the time-trial policy with a task-specific
reward. Fine-tuning improved progress in 4 of 6 cells, by up to 30 points, and lowered it by 15
points on the track the policy had trained on longest.

![Evaluation matrix](deepracer/plots/evaluation_matrix.png)

| Race type | Recording |
|---|---|
| Time trial | [reInvent2019_wide](deepracer/demos/time_trial/reInvent2019_wide/reInvent2019_wide-time_trial-ppo_agent-episode-0.mp4) |
| Object avoidance | [reInvent2019_wide](deepracer/demos/obstacle_avoidance/reInvent2019_wide/reInvent2019_wide-obstacle_avoidance-ppo_agent-episode-0.mp4) |
| Head-to-bot | [reInvent2019_wide](deepracer/demos/head_to_bot/reInvent2019_wide/reInvent2019_wide-head_to_bot-ppo_agent-episode-0.mp4) |

---

## Reproducing it

The raw record of every run is committed, so everything except re-running DeepRacer itself
works on any machine with Python.

```bash
git clone <this repository> && cd <its folder>     # tags are needed; a normal clone has them
cd deepracer && conda env create -f environment.yaml && cd ..
conda activate deepracer
```

```bash
python -m pytest -m "not slow" tests           # 621 tests, about 2.5 minutes, no simulator
python analysis/phase0_reward_analysis.py      # the reward refutation, under a second
python -m analysis.all                         # every table and verdict in results/, about 10 s
python -m analysis.figures                     # the figures and TeX tables
python -m analysis.exploratory_dones e1        # also: e2, e3-analyse
```

`analysis.all` reads only raw run files and exits non-zero if any tier is refused.

To retrain rather than re-analyse:

```bash
python deepracer/testbed/sweep.py --experiment T2v8    # also T3v8, T4v8, T5v8
python deepracer/benchmarks/sweep.py                   # the 210 benchmark runs
python -m analysis.exploratory_dones e3-run --workers 8
```

A testbed run is 1M steps and takes about six minutes on one core of an Apple M2 Pro. A
committed record whose configuration matches is reused rather than retrained, so move a record
aside to train it again.

Re-running the DeepRacer tier needs the simulator and a harness around it that is third-party
and not in this repository. [`docs/simulator-harness.md`](docs/simulator-harness.md) says what
it must provide. The job scripts that produced the 35 runs are in [`pace/`](pace/).

---

## Layout

```
deepracer/
  src/           PPO core shared by every tier, the DeepRacer trainer, encoder, frame stacking
  testbed/       the minimal racing task, its ceiling and learnability gates, the grids
  benchmarks/    velocity-masked CartPole, Acrobot and LunarLander
  configs/       reward functions, hyperparameters, racing lines
  sweeps/        the raw record of every run, including the voided early designs
analysis/        one command per result; statistics defined once in stats.py
protocol/        the frozen pre-registration, its builder, and the commit map
results/         generated only: verdicts, tables, figures
pace/            SLURM array, per-job isolation and the geometry probe
tests/           one file per module
docs/            design, phase plans, findings, the exploratory plan and report
```

## Notes

- **History.** This repository's history is a filtered copy of the original: the same commits
  in the same order, with the third-party harness and a few unrelated files removed. That
  changes commit ids, so [`protocol/commit-map.tsv`](protocol/commit-map.tsv) maps the ids
  recorded in raw run files to the ids here.
- **Compute.** The DeepRacer runs used Georgia Tech's PACE cluster. The testbed and benchmark
  tiers ran locally on an Apple M2 Pro.
- **Paper.** A write-up of the study is in progress.
- **License.** [MIT](LICENSE).
