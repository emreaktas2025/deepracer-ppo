# The study in detail

The [README](../README.md) is the short version. This page has the rest: the maths behind the
bug, all seven DeepRacer settings, every prediction I wrote down in advance and how it turned
out, how the experiments were set up, and the earlier agent that started all of this.

A note on names. The result files call the seven DeepRacer settings "cells" C, A, D, E, B, P and
F, call the small racing environment the "testbed", and call the bug the "dones" bug. I use
plain words here and give the letter where it helps you find something in
[`results/`](../results/).

## The bug

For each step, the trainer stores a flag saying whether that step begins a new episode. When an
episode ended, my loop reset the environment and then overwrote the flag:

```python
# simplified from deepracer/src/run.py
next_done = float(terminated or truncated)   # 1.0 when the episode just ended
if terminated or truncated:
    obs, info = env.reset()
    next_done = 0.0                          # the bug
```

PPO's advantage calculation, GAE, uses that flag to decide whether to look past a step into
the next one ([`ppo_core.compute_gae`](../deepracer/src/ppo_core.py)). With the flag cleared,
the last step of an episode is treated like any other step. Its error term becomes

```
with the bug:   delta_T = r_T + gamma * V(s_0') - V(s_T)
correct:        delta_T = r_T - V(s_T)
```

where `s_0'` is the first state of the next episode. GAE then also carries the next episode's
advantages back into the crash.

So a crash is credited with the value of a fresh start. Whenever the critic rates a fresh start
above the state the car was about to drive into, crashing looks better than driving on:

```
with the bug:   crash preferred  if  gamma * [V(s_0') - V(s_T+1)]  >  r_continue - r_crash
correct:        crash preferred  if  r_crash  >  r_continue + gamma * V(s_T+1)
```

On a six-step test case, the advantage of the final, crashing step is −6.00 with correct flags
and +1.47 with the bug. The fix is the `--fix-dones` option, which keeps the flag at 1.0.

I found the bug by accident while building the small racing environment. It went into the
study as the last of four explanations to test.

## All seven DeepRacer settings

Each setting is five training runs of 700K steps. The README shows five of them. The two it
leaves out are the 2-frame setting and the repeated-frame control.

| Setting | Reward | Input | Bug | Runs that got unstuck | Episode length (steps) | Lap completed |
|---|---|---|---|---|---|---|
| Original trainer (C) | old | 1 frame | yes | 2 of 5 | 43.0 | 17.1% |
| 4 frames (A) | old | 4 frames | yes | 3 of 5 | 48.6 | 19.9% |
| 2 frames (D) | old | 2 frames | yes | 3 of 5 | 51.4 | 21.3% |
| Same frame 4 times (E) | old | 4 copies of 1 frame | yes | 4 of 5 | 58.9 | 25.2% |
| New reward (B) | new | 1 frame | yes | 2 of 5 | 42.6 | 16.3% |
| New reward and 4 frames (P) | new | 4 frames | yes | 4 of 5 | 116.9 | 46.8% |
| Bug fixed (F) | old | 1 frame | no | 5 of 5 | 305.1 | 95.6% |

Episode length and lap completed are averaged over the last 10% of training, using the
interquartile mean across runs. The source is
[`results/tables/deepracer_cells.csv`](../results/tables/deepracer_cells.csv).

![Episode length during training for all seven settings](../results/figures/deepracer_curves.png)

*The bottom right panel is the bug-fixed setting. It has its own y-axis because it goes so much
higher than the rest.*

Three things stand out.

With the bug, nearly every episode ends with the car off the track, for the whole run, in every
setting except the one with both the new reward and four frames. With the bug fixed, only 6.9%
of episodes end off-track by the last 30K steps.

The bug-fixed runs separate from the original ones almost at once. All five are already ahead
in the first 30K steps and pass 50 steps per episode by 60K to 90K. The earliest that any run
with the bug gets there is 240K.

Extra frames barely help while the bug is there. The setting that repeats one frame four
times, which makes the input bigger without adding any information about speed, does at least
as well as real frame stacking. My theory about speed predicted the opposite.

## The second environment

To check that the bug causes this by itself, and not something particular to DeepRacer, I put
it into the small racing environment behind a switch that is off by default. Then I trained 40
more agents, 10 per setting.

I planned this check after seeing the DeepRacer result, so it does not count as a prediction
made in advance. I did commit its plan before any of its runs existed.

![Scores in the small racing environment, with and without the bug](../results/exploratory/dones/e3_testbed.png)

| | Correct trainer | With the bug |
|---|---|---|
| Agent cannot see its speed | 0.629 | 0.328 |
| Agent can work out its speed from 4 frames | 0.711 | 0.350 |

The score is distance covered, as a fraction of what a strong reference driver covers. The bug
costs 0.30. Being able to see speed is worth 0.08. The intervals are in
[`results/exploratory/dones/`](../results/exploratory/dones/).

## What I predicted and what happened

I wrote these down, with the rules for judging them, in
[`protocol/protocol.yaml`](../protocol/protocol.yaml) and tagged that commit `prereg-v8` before
any of the runs existed. [`results/summary.md`](../results/summary.md) has every check in full.

In the small racing environment:

| I predicted | What happened |
|---|---|
| Seeing speed only helps where speed is actually hidden. In a version of the environment where the car responds instantly, there is nothing hidden, so extra frames should not help. | Right. |
| Anything that reveals speed should help: four frames in order, speed given as an input, or a network with memory. The same frame four times should not. | Right on all four. A fifth, minor check on shuffled frames was inconclusive. |
| Two frames are enough, and a third or fourth adds nothing. | Not supported. Two frames did no better than one, and the gain came gradually up to four. |
| Agents that cannot see speed crash at the first hard corner, so moving the corner moves the crashes by the same distance. | Wrong. Crashes moved about half as far (a slope of 0.55, where I needed 0.8 to 1.2). |

On CartPole, Acrobot and LunarLander:

| I predicted | What happened |
|---|---|
| Hiding the velocities hurts. | Right in all three. |
| Stacking frames gets back to within 5% of full performance. | Wrong in CartPole and LunarLander, inconclusive in Acrobot. |

In DeepRacer:

| I predicted | What happened |
|---|---|
| Each of four explanations for the stall (hidden speed, the reward, network size, the bug) predicts its own pattern across the seven settings. | Could not be tested formally. The original trainer had to stay stuck in 4 of 5 runs and did so in 2. |
| Stuck episodes last as long as a car at top speed needs to reach the first corner too tight for it. From the car's measured turning circle, that is 10.8 steps. | Wrong. They last 43.0. |

The figure below shows the first prediction in that list. The right panel is the one to read.
"Inertia" is how much of the car's speed carries over from one step to the next, and each black
dot is how much four frames add over one. At inertia 0 the car responds instantly and four
frames add nothing. At 0.75 and 0.96 they help:

![What four frames add over one, at three levels of inertia](../results/figures/testbed_t5_dose_response.png)

## Limits

The DeepRacer runs do not formally confirm anything. My rule, set in advance, was that the
original trainer had to stay stuck in 4 of 5 runs, and it did in 2. I had measured the stall on
a 300K-step run. Over 700K steps, two runs drifted out of it by themselves. By my own rule, every
DeepRacer comparison is then a description of what happened, not a test.

The bug result rests on one setting with five runs, plus a second-environment check that I
planned after the fact. The effect is large, it shows up in every run, and I can explain how it
works. It is still not a confirmed test.

I did not show that hidden speed is unimportant in DeepRacer. Every setting that tested extra
frames or the new reward also had the bug. I never combined the bug fix with either one.

In the small environment, trained agents end up well short of what their inputs allow. With
two frames the best policy I could find scores 0.94, and PPO with my training budget scores
0.63. So "two frames did not help" says something about what PPO learns in 1M steps, not about
what two frames contain.

Five runs is few. I worked out before launching how big a difference five runs could detect,
and the intervals in the result files are wide.

Stacking frames to recover velocity is a standard trick. What is mine here is the diagnosis
and the way I tested it.

## How the experiments were set up

There are three groups of runs, and all of them use the same PPO code.

The small racing environment (360 runs: 18 settings, 20 runs each) is a minimal driving task
where I can hide speed, reveal it, or make it irrelevant. Before training anything, I searched
for the best score any policy could reach with each kind of input. That way I knew the
environment really did reward seeing speed before I used it to test anything.

The benchmarks (210 runs: 3 environments, 7 settings, 10 runs each) are CartPole, Acrobot and
LunarLander with their velocities removed, trained with published hyperparameters. They are
there because I built the small environment myself, and someone could fairly say I built it to
agree with me.

The DeepRacer group (35 runs, 24.5M simulator steps) is the original problem. Besides the
settings that test each explanation, it has the original trainer, which had to get stuck
again, and the new reward with four frames, which had to recover again.

I fixed everything in advance. The settings, random seeds, training lengths, what gets
measured, the thresholds and the pass/fail rules are generated into one file, and that file is
tagged before any run that counts. The analysis script refuses to run if the file differs from
the tagged version, and it rejects any run whose configuration, length, seed or starting commit
does not match.

For the statistics I used interquartile means with bootstrap intervals from 10,000 resamples.
"Better than" and "the same as" are separate tests, each with three possible answers. A
comparison with too little data comes out as "inconclusive" and never as "wrong". Where one
question involved several comparisons, I corrected for that with Holm's method.

The small environment took several attempts. Four earlier designs each looked right to me and
then failed when I measured them. In the first, an agent with no memory and no speed
information survived anyway. In the second, the corner came before the car had built up speed.
In the third, agents learned to crawl along below the speed limit. In the fourth, an agent
that picked speeds at random did as well as one that could see its speed. Each time I had
checked the design against policies I had thought of, and the trained agent found one I had
not. The record of those attempts is in
[`results/revision_audit.csv`](../results/revision_audit.csv), and their runs are still in the
repository.

The planning documents are here too: [the study design](specs/2026-09-27-observability-study-rev8-design.md),
[the plans for each part](plans/), [the plan for the second-environment check](exploratory/2026-10-02-dones-mechanism.md)
and [its report](exploratory/2026-10-02-dones-mechanism-report.md). [`DONE_STATE.md`](../DONE_STATE.md)
describes the whole project and gives a source for every number.

## The reward check

The first reward was built mainly on progress per step:

```python
progress_rate   = (progress / 100.0) / max(steps, 1)
progress_reward = min(1.0, progress_rate * 200.0)      # = min(1, 2p/t)
```

When I replaced it with total progress plus bonuses at milestones, training recovered. My
write-up at the time said the old reward "silently rewards crashing", on the argument that
`p/t` shrinks towards zero as episodes get longer.

That argument is wrong. A car moving at a steady pace covers progress in proportion to time,
so `p/t` stays constant. And every step on the track earns a positive reward, so ending an
episode early gives up everything that would have come after.

[`analysis/phase0_reward_analysis.py`](../analysis/phase0_reward_analysis.py) checks this
directly. It plays out nine fixed driving styles, from fast and clean to crashing early, and
ranks them by total reward under both the old and the new reward. Under the old reward the two
crashing styles rank 8th and 9th of 9. At the discount factor I trained with, fast clean
driving ranks first under both rewards.

What does change the ranking is the discount factor. These are selected rows of the script's
output. In each pair of columns, the first is the winning style and the second is where fast
clean driving ranks:

```
 gamma | old reward: winner   fast | new reward: winner   fast
----------------------------------------------------------------
   1.0 | slow_clean              5 | slow_clean              6
 0.999 | slow_clean              4 | slow_clean              6
 0.995 | medium_clean            2 | slow_clean              3
  0.99 | fast_clean              1 | fast_clean              1   <- trained here
  0.95 | fast_clean              1 | fast_clean              1
```

A second script, [`analysis/phase1_plateau_telemetry.py`](../analysis/phase1_plateau_telemetry.py),
rules out training length and hyperparameters as the difference between the stuck run and the
recovered one. That left two changes I had made at the same time, the new reward and the extra
frames, which is what the DeepRacer settings were designed to pull apart.

One caveat. The new reward can use racing-line data, and the script scores it without that
data. From reading the code, I believe the original run trained without it as well, but I have
not confirmed that.

## The agent

The input is up to four frames. Each frame is a stereo pair of 120 × 160 grayscale camera
images and a 64-beam LIDAR scan, which comes to 153,856 numbers at four frames.

There are 15 actions: three speeds (0.5, 0.8 and 1.2 m/s), each with five steering angles. The
steering range is ±30° at the lowest speed and narrows to ±10° at the highest.

The network handles the two sensors separately, because they carry different information. The
LIDAR goes through two 1D convolutions and a linear layer to 32 numbers. Each camera image goes
through two 2D convolutions with weights shared between the left and right eye, then two more
over both eyes together, then a linear layer to 96 numbers. The 32 and the 96 are joined into
128. The actor, with 15 outputs, and the critic each put their own 256-unit layer on top. The
convolution block and the outline of the encoders come from the starter code supplied with the
simulator harness. I adapted them to take stacked frames.

PPO settings: learning rate 1e-4 with linear decay, γ = 0.99, λ = 0.95, clip 0.2, 512-step
rollouts, 4 epochs, minibatch 128, gradient clipping at 0.5, entropy coefficient 0.015.

The simulator runs as a separate container and fails often. The trainer retries and restarts
it when a step or reset fails, and saves its full state as it goes. A run that is cut off by
the cluster's time limit resumes where it stopped, and refuses to resume under a different
configuration.

## Before the study: the original agent

These results came first and are why I started looking. They are background and not evidence:
one training run, five evaluation episodes each, and all of it trained with the bug.

The time-trial agent was trained on three tracks in sequence:

| Track | Lap completed (mean) | Full laps |
|---|---|---|
| reInvent2019_wide | 52.0% | 2 of 5 |
| reInvent2019_track | 13.9% | 0 of 5 |
| Vegas_track | 10.3% | 0 of 5 |

I then fine-tuned that agent for two harder race types, avoiding obstacles and racing against
another car, each with its own reward. Fine-tuning improved lap progress in 4 of the 6
track-and-race combinations, by up to 30 points. It lowered progress by 15 points on the track
the agent had trained on longest.

![Lap progress by track and race type](../deepracer/plots/evaluation_matrix.png)

Recordings on reInvent2019_wide:
[time trial](../deepracer/demos/time_trial/reInvent2019_wide/reInvent2019_wide-time_trial-ppo_agent-episode-0.mp4),
[object avoidance](../deepracer/demos/obstacle_avoidance/reInvent2019_wide/reInvent2019_wide-obstacle_avoidance-ppo_agent-episode-0.mp4),
[head-to-bot](../deepracer/demos/head_to_bot/reInvent2019_wide/reInvent2019_wide-head_to_bot-ppo_agent-episode-0.mp4).
