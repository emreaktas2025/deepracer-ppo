# DeepRacer PPO — Reward Specification and Curriculum Transfer

Vision-based autonomous racing with PPO, trained end-to-end from stereo cameras and
LIDAR in the AWS DeepRacer simulator. Three race types (Time-Trial, Object-Avoidance,
Head-to-Bot) across three tracks.

The most consequential result here is not a lap time. It is a reward function that
**silently paid the agent to crash**, and what it took to find and fix it.

---

## The reward bug

The first reward function used progress *per step* as its dominant term:

```python
progress_rate = (progress / 100.0) / max(steps, 1)   # scaled ×200, clipped at 1.0
```

The intent was to reward efficient progress. The actual effect was the opposite.

Progress is a percentage, so it is bounded above by 100. An agent at step `t` holding
`p%` progress earns a per-step reward proportional to `p/t` — and with `p` bounded, that
ratio collapses as the episode lengthens. An agent 10 steps in with 5% progress collects a
**higher** per-step reward than one that has driven half the track.

The optimal policy under this reward is to accumulate a little progress and then end the
episode as fast as possible. The agent found it: training plateaued near **6% progress**
and stayed there.

Nothing about the training curves said "bug." Loss decreased. Entropy decayed on schedule.
The policy was converging correctly — to the wrong objective.

### The fix

Replaced the ratio with **absolute** progress, plus shaping that cannot be gamed by
terminating early:

| Term | Design |
|---|---|
| Progress | `progress / 100` — monotone in lap completion, never rewards ending early |
| Centerline bands | `1.0 / 0.5 / 0.1 / 1e-3` on distance from center |
| Speed–steering match | Reward speed when steering is low; reward slowing when steering > 15° |
| Racing line | Nearest-waypoint lookup against pre-computed inside/outside/apex labels |
| Milestones | +2.0 once each at 25 / 50 / 75% progress; +20 lap bonus |
| Off-track | Hard floor at `1e-3` |

The milestone bonuses matter more than they look: they give the policy a reward signal for
*partial* laps, before it has ever completed a full one. Source:
[`configs/reward_function.py`](deepracer/configs/reward_function.py).

Mean Time-Trial progress went from ~6% to **52.0%**, with 2 of 5 evaluation episodes
completing full laps at a 21.4s mean lap time.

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

Each cell is **n = 5 episodes at a single seed**. That is enough to see a 30-point lift and
nowhere near enough to put an interval on it. The reward-hacking result is a mechanism plus
one reproduction, not a controlled multi-seed study.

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
│   ├── reward_function.py       Time-Trial reward (the fixed version)
│   ├── reward_function_oa.py    Object-Avoidance reward
│   ├── reward_function_h2b.py   Head-to-Bot reward
│   ├── racing_lines/            pre-computed apex/inside/outside waypoint labels
│   └── hyper_params.yaml
├── scripts/compute_racing_lines.py   racing-line generation from track geometry
├── part1_train.py / part2_train.py   curriculum orchestration
├── evaluations/          per-cell progress and lap-time JSON
├── plots/                report figures
└── demos/                recorded episodes per race type
docs/
├── report.pdf            full write-up
├── slides.pptx
└── demo-video.mp4
```

## Running it

Requires Docker (or Apptainer) and an Intel CPU — the simulator container is x86-only.
Full environment notes in [`deepracer/SETUP.md`](deepracer/SETUP.md).

```bash
cd deepracer
conda env create -f environment.yaml
conda activate deepracer
pip install -e ./packages/
bash scripts/start_deepracer.sh
```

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

Full presentation walkthrough: [`docs/demo-video.mp4`](docs/demo-video.mp4).

---

## Provenance

The DeepRacer simulator harness is third-party and is not included in this repository.
The agent architecture, reward functions, racing-line computation, curriculum
orchestration, crash-recovery logic, and analysis are mine.
