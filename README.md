# DeepRacer PPO — Vision-Based Racing and Curriculum Transfer

PPO trained end-to-end from stereo cameras and LIDAR in the AWS DeepRacer simulator,
across three race types (Time-Trial, Object-Avoidance, Head-to-Bot) and three tracks.
A shared CNN encoder reads raw pixels and range data; the policy outputs discrete
steering/throttle actions.

Includes a documented **correction**: the reward-function diagnosis in the original
report is wrong, and [`analysis/phase0_reward_analysis.py`](analysis/phase0_reward_analysis.py)
is the reproducible analysis that shows why. See
[The reward investigation](#the-reward-investigation).

---

## Results

Final-policy mean progress over 5 evaluation episodes per cell.

**Part I — Time-Trial** (curriculum: `wide` → `track` → `Vegas`)

| Track | Mean progress | Laps | Mean lap time |
|---|---|---|---|
| reInvent2019_wide | **52.0%** | 2 / 5 | 21.4s |
| reInvent2019_track | 13.9% | 0 / 5 | — |
| Vegas_track | 10.3% | 0 / 5 | — |

**Part II — adaptation lift.** Each race type warm-starts from the Part I final weights,
swaps in a task-specific reward, and fine-tunes. Baseline is the *unmodified* Part I agent
evaluated on the same task.

| Race type | Track | Baseline | Fine-tuned | Lift |
|---|---|---|---|---|
| Object-Avoidance | wide | 13.8% | 12.7% | −1.1 |
| Object-Avoidance | track | 5.7% | 11.8% | **+6.1** |
| Object-Avoidance | Vegas | 3.9% | 13.0% | **+9.1** |
| Head-to-Bot | wide | 29.9% | 15.1% | −14.8 |
| Head-to-Bot | track | 21.4% | **51.5%** | **+30.1** |
| Head-to-Bot | Vegas | 9.8% | 23.5% | **+13.7** |

Fine-tuning produced positive lift on 4 of 6 cells. Head-to-Bot on `track` gained 30
percentage points and completed a lap (59.0s).

**The −14.8 regression on Head-to-Bot/wide is catastrophic forgetting.** `wide` is the
track the Part I agent trained on longest, so it had the most task-specific racing line to
lose; fine-tuning on the head-to-bot reward overwrote it. The cells that gained most are
the ones where the Part I policy had the least to forget.

![evaluation matrix](deepracer/plots/evaluation_matrix.png)
![adaptation lift](deepracer/plots/adaptation_lift.png)

### What this did not achieve

The project's strict success criterion was **five consecutive 100% laps on every track for
every race type. That was not met on any combination.** Lap completions were 2/5 on
Time-Trial/wide and 1/5 on Head-to-Bot/track; every other cell completed zero.

Each cell is **n = 5 episodes at a single seed** — enough to see a 30-point lift, nowhere
near enough to put an interval on it.

---

## The reward investigation

**What happened.** The first reward function used progress *per step* as its dominant term:

```python
progress_rate   = (progress / 100.0) / max(steps, 1)
progress_reward = min(1.0, progress_rate * 200.0)      # = min(1, 2p/t)
```

Training plateaued near **6% progress** and stayed there. Replacing it with absolute
progress (`progress / 100`) plus one-shot milestone bonuses at 25/50/75% and a lap bonus
moved Time-Trial to 52.0%. The fix is real and reproducible; the *explanation* was not.

**What the report claimed.** That the ratio "silently rewards crashing," because `p/t → 0`
as episodes lengthen, making early termination optimal.

**Why that's wrong.** For an agent progressing at a steady rate, `p` is proportional to
`t`, so `p/t` is **constant** — an agent at step 10 with 5% progress and one at step 100
with 50% receive identical reward. The ratio only decays once progress *stalls*. And every
on-track reward is positive (floor `1e-3`), so ending an episode forfeits all remaining
reward. Crashing was never optimal.

**What the analysis actually found.**
[`analysis/phase0_reward_analysis.py`](analysis/phase0_reward_analysis.py) enumerates
hand-specified driving behaviours — fast/clean, slow/clean, crawl, idle, stall-at-6%,
crash-early, crash-mid, zigzag — rolls each out as a sequence of reward-parameter dicts,
and ranks them by return under both reward functions. It needs no simulator and runs in
under a second.

Under v1, the crash behaviours rank **8th and 9th of 9**. And at γ = 0.99, the discount
actually trained with, the intended behaviour (`fast_clean`) ranks **#1 under both v1 and
v2**. Both the report's explanation and the obvious alternative ("the rate form gives no
gradient toward finishing") are refuted.

What governs the ranking is the **discount factor**, not the reward's shape:

```
 gamma | v1 winner        fast | v2 winner        fast
--------------------------------------------------------
   1.0 | slow_clean          5 | slow_clean          6
 0.999 | slow_clean          4 | slow_clean          6
 0.995 | medium_clean        2 | slow_clean          3
  0.99 | fast_clean          1 | fast_clean          1   <-- trained here
  0.95 | fast_clean          1 | fast_clean          1
```

Both rewards rank degenerate non-finishing behaviour above competent driving as γ → 1, and
both flip to the correct ranking between 0.995 and 0.99. Changing the progress term barely
moves it; changing the discount decides it.

**So the 6% plateau remains unexplained.** It was not reward misspecification. Remaining
candidates: exploration failure, credit assignment through a 153,856-element observation,
value-function fit, or training budget. Determining which requires simulator runs that
haven't been done.

*Caveat:* the v2 column above runs v2's no-racing-line fallback path, where the 30%
racing-line term collapses onto the centreline score. Training used real racing-line data,
so the v2 numbers are not faithful to the trained configuration. **v1 has no such caveat**,
and v1 is where both refuted claims lived.

```bash
python analysis/phase0_reward_analysis.py    # reproduces everything above
```

---

## Method

**Observation** — 153,856 elements: four stacked frames of two 120×160 grayscale stereo
camera views, plus a 64-beam LIDAR scan.

**Action space** — 15 discrete actions: three speed tiers (0.5, 0.8, 1.2 m/s) crossed with
steering from −30° to +30°, with finer angular resolution at higher speeds where small
errors compound faster.

**Encoder** — asymmetric, because cameras and LIDAR carry different information (texture
versus geometry) and making one MLP learn that split from data wastes capacity:

- LIDAR stack → two 1D convs (16 filters, k=4, s=2) → linear → **32-d**
- Each camera stack → two 2D convs (8 filters, k=4, s=2), **weights shared between left and
  right eyes** → third conv over channel-concatenated maps (64 filters) → flatten → linear → **96-d**
- Concatenate → 128-d joint latent → 256-unit hidden → actor head (15 logits) + critic head

**PPO** — lr 1e-4 with linear anneal, γ = 0.99, λ = 0.95, clip 0.2, 512-step rollouts,
4 epochs, minibatch 128, grad-norm clip 0.5. Entropy coefficient 0.015 in Part I, raised to
0.02 in Part II to keep exploration alive against obstacles and bots that otherwise push
probability mass onto conservative slowing. Full config:
[`configs/hyper_params.yaml`](deepracer/configs/hyper_params.yaml).

**Simulator robustness** — the sim runs as a separate containerized process over ZMQ and
fails often under emulation. `env.step` and `env.reset` are wrapped in retry-plus-restart
logic, with checkpoints every five PPO updates so a crash costs minutes rather than hours.

![part 1 training](deepracer/plots/training_part1.png)

---

## Layout

```
deepracer/
├── src/
│   ├── run.py            PPO training loop, GAE, ZMQ crash recovery
│   ├── agents.py         PPOAgent — actor/critic over the shared encoder
│   ├── transforms.py     EncodeObservation (stereo CNN + LIDAR), frame stacking
│   └── utils.py          env construction, seeding, eval, demo recording
├── configs/
│   ├── reward_function.py       Time-Trial reward (v2)
│   ├── reward_function_oa.py    Object-Avoidance reward
│   ├── reward_function_h2b.py   Head-to-Bot reward
│   ├── racing_lines/            pre-computed apex/inside/outside waypoint labels
│   └── hyper_params.yaml
├── scripts/compute_racing_lines.py   racing-line generation from track geometry
├── part1_train.py / part2_train.py   curriculum orchestration
├── evaluations/          per-cell progress and lap-time JSON
├── plots/                report figures
└── demos/                recorded episodes per race type
analysis/
├── phase0_reward_analysis.py   behaviour-ranking analysis (no simulator needed)
└── reward_v1.py                the original reward, recovered from git history
docs/
├── simulator-harness.md  what the DeepRacer tier needs that is not in this repository
├── specs/ plans/         the study's design and phase plans
└── exploratory/          the post-hoc follow-up on the dones bug
```

## Running it

The analysis needs nothing but Python. Training against DeepRacer needs Docker (or
Apptainer), an x86 CPU — the simulator container is Intel-only — and the simulator harness,
which is third-party and not in this repository:
[`docs/simulator-harness.md`](docs/simulator-harness.md) says what it must provide.

```bash
cd deepracer
conda env create -f environment.yaml
conda activate deepracer
```

With the harness in place:

```bash
bash run_part1.sh    # Time-Trial: train wide → finetune track → finetune Vegas → eval → demo
bash run_part2.sh    # Object-Avoidance and Head-to-Bot, warm-started from Part I
```

`generate_plots.py` rebuilds every figure from local `runs/` (TensorBoard) and
`evaluations/` (JSON).

## Demos

| Race type | Track | |
|---|---|---|
| Time-Trial | reInvent2019_wide | [▶](deepracer/demos/time_trial/reInvent2019_wide/reInvent2019_wide-time_trial-ppo_agent-episode-0.mp4) |
| Object-Avoidance | reInvent2019_wide | [▶](deepracer/demos/obstacle_avoidance/reInvent2019_wide/reInvent2019_wide-obstacle_avoidance-ppo_agent-episode-0.mp4) |
| Head-to-Bot | reInvent2019_wide | [▶](deepracer/demos/head_to_bot/reInvent2019_wide/reInvent2019_wide-head_to_bot-ppo_agent-episode-0.mp4) |

---

## Provenance

The DeepRacer simulator harness is third-party and is not included in this repository.
The agent architecture, reward functions, racing-line computation, curriculum
orchestration, crash-recovery logic, and analysis are mine.

The original report is not in this repository. Its reward diagnosis is quoted and corrected in
[The reward investigation](#the-reward-investigation) above.

This repository's history is a filtered copy of the original one;
[`docs/simulator-harness.md`](docs/simulator-harness.md) explains what that means for commit ids.
