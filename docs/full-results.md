# The project in detail

The [README](../README.md) is the short version. This page has the rest: the maths behind the
bug, all seven DeepRacer settings, every prediction I wrote down in advance and how it turned
out, how the experiments were set up, and the agents trained for three tracks and three race types.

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

Both conditions are for the simple case where the critic's estimates for later steps are
accurate. In practice the terms GAE carries over add to them.

On a six-step test case, the advantage of the final, crashing step is −6.00 with correct flags
and +1.47 with the bug. Of that 7.47 shift, 4.95 is the value of the fresh start and 2.52 is
advantage carried back from the next episode. The test case is built by hand: a critic that
says 5 everywhere and a crash reward of −1. The real old reward gives a crash +0.001. I did not
record the critic's values during the DeepRacer runs, so how often the condition held in
training is not measured. The fix is the `--fix-dones` option, which keeps the flag at 1.0.

I found the bug by accident while building the small racing environment. It went into the
experiments as the last of four explanations to test.

## All seven DeepRacer settings

Each setting is five training runs of 700K steps. The README shows five of them. The two it
leaves out are the 2-frame setting and the repeated-frame control.

| Setting | Reward | Input | Bug | Runs that got unstuck | Episode length (steps) | Lap completed |
|---|---|---|---|---|---|---|
| Old reward, 1 frame, bug left in (C) | old | 1 frame | yes | 2 of 5 | 43.0 | 17.1% |
| 4 frames (A) | old | 4 frames | yes | 3 of 5 | 48.6 | 19.9% |
| 2 frames (D) | old | 2 frames | yes | 3 of 5 | 51.4 | 21.3% |
| Same frame 4 times (E) | old | 4 copies of 1 frame | yes | 4 of 5 | 58.9 | 25.2% |
| New reward (B) | new | 1 frame | yes | 2 of 5 | 42.6 | 16.3% |
| New reward and 4 frames (P) | new | 4 frames | yes | 4 of 5 | 116.9 | 46.8% |
| Bug fixed (F) | old | 1 frame | no | 5 of 5 | 305.1 | 95.6% |

Episode length and lap completed are averaged over the last 10% of training, using the
interquartile mean across runs (with five runs, the middle three). The source is
[`results/tables/deepracer_cells.csv`](../results/tables/deepracer_cells.csv).

A run counts as unstuck if two 30K-step windows in a row average more than 50 steps per
episode, or if it rises by more than 15 steps from the first window to the last. Three runs
counted as unstuck ended just below 50 steps.

Setting C is not an exact repeat of the run where I first saw the stall. That run used a
learning rate of 1.5e-4 and stopped at 300K steps. Every setting here uses 1e-4 and 700K.

Compared with setting C, in episode steps, with the intervals from
[`results/deepracer_verdicts.json`](../results/deepracer_verdicts.json):

| Setting | Difference from C | Interval |
|---|---|---|
| 4 frames (A) | +5.6 | −17.0 to +23.9 |
| 2 frames (D) | +8.5 | −19.9 to +28.0 |
| Same frame 4 times (E) | +15.9 | −7.9 to +29.6 |
| New reward (B) | −0.4 | −18.9 to +11.9 |
| Bug fixed (F) | +262.1 | +236.5 to +283.4 |

Only the bug fix has an interval that excludes zero. The new reward with four frames (P) was
not part of this planned comparison.

![Episode length during training for all seven settings](../results/figures/deepracer_curves.png)

*The bottom right panel is the bug-fixed setting. It has its own y-axis because it goes so much
higher than the rest.*

Three things stand out.

With the bug, nearly every episode ends with the car off the track, for the whole run, in every
setting except the one with both the new reward and four frames. With the bug fixed, only 6.9%
of episodes end off-track by the last 30K steps.

The bug-fixed runs separate from the original ones almost at once. All five are already ahead
in the first 30K steps and pass 50 steps per episode by 60K to 90K. The earliest that any run
with the bug gets there is the window from 210K to 240K.

The bug does not stop learning outright. Of the 30 runs with the bug, 17 passed 50 steps per
episode in at least one window, the latest at 600K, and 25 were still improving at the end.
So these runs show the bug making learning much slower and less reliable. They cannot show
whether a stuck run would have stayed stuck with more training.

With the bug there, extra frames make no difference I can measure. The setting that repeats
one frame four times, which makes the input bigger without adding any information about speed,
is no worse than real frame stacking. My theory about speed predicted it would be.

## The second environment

To check whether the bug does this somewhere other than DeepRacer, I put it into the small
racing environment behind a switch that is off by default. That makes four settings of 10 runs
each. The 20 runs with the correct trainer repeat runs from the main 605 and reproduce them
exactly, so 20 runs were new.

I planned this check after seeing the DeepRacer result, so it does not count as a prediction
made in advance. I did commit its plan before any of its runs existed.

![Scores in the small racing environment, with and without the bug](../results/exploratory/dones/e3_testbed.png)

| | Correct trainer | With the bug |
|---|---|---|
| Agent cannot see its speed | 0.629 | 0.328 |
| Agent can work out its speed from 4 frames | 0.711 | 0.350 |

The score is distance covered, as a fraction of what a strong reference driver covers. The bug
costs 0.30 with one frame (95% interval 0.27 to 0.33) and 0.36 with four (0.32 to 0.39). Being
able to see speed is worth 0.08 (0.04 to 0.12). The source is
[`results/exploratory/dones/e3_differences.csv`](../results/exploratory/dones/e3_differences.csv).

Two things differ from DeepRacer. A crash here scores zero, where the test case above uses a
penalty. And the correct trainer here carries value past an episode that runs out of time,
where my DeepRacer fix treats running out of time as an ending.

## What I predicted and what happened

I wrote these down, with the rules for judging them, in
[`protocol/protocol.yaml`](../protocol/protocol.yaml) and tagged that commit `prereg-v8` before
any of the 605 runs reported here. Earlier versions of the design had already produced results,
which the set-up section below describes. [`results/summary.md`](../results/summary.md) has every check in full.

In the small racing environment:

| I predicted | What happened |
|---|---|
| Seeing speed only helps where speed is actually hidden. In a version of the environment where the car responds instantly, there is nothing hidden, so extra frames should not help. | Right. |
| Anything that reveals speed should help: four frames in order, speed given as an input, or a network with memory. The same frame four times should not. | Right on all four. A fifth check on shuffled frames was inconclusive, which makes the registered verdict for this prediction "inconclusive". |
| Two frames are enough, and a third or fourth adds nothing. | Not supported. Two frames did no better than one, and the gain came gradually up to four. |
| Agents that cannot see speed crash at the first hard corner, so moving the corner moves the crashes by the same distance. | Wrong. Crashes moved about half as far (a slope of 0.55, where I needed 0.8 to 1.2). |

On CartPole, Acrobot and LunarLander:

| I predicted | What happened |
|---|---|
| Hiding the velocities hurts. | Right in all three. |
| Stacking frames gets back to within 5% of full performance. | Wrong in CartPole and LunarLander, inconclusive in Acrobot. |

Each benchmark prediction also had two smaller parts, about repeated and shuffled frames. They
came out mixed, and all of them are in [`results/summary.md`](../results/summary.md).

In DeepRacer:

| I predicted | What happened |
|---|---|
| Each of four explanations for the stall (hidden speed, the reward, network size, the bug) predicts its own pattern across the seven settings. | Could not be tested formally. The original trainer had to stay stuck in 4 of 5 runs and did so in 2. |
| Stuck episodes last as long as a car at top speed needs to reach the first corner too tight for it. From the car's measured turning circle, that is 10.8 steps. | Wrong. They last 43.0 averaged over the middle three runs, and about 31 in the runs that stayed flat. |

The figure below shows the first prediction for the small racing environment. The right panel
is the one to read.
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
planned after the fact. The effect is large, it shows up in every run, and the arithmetic of
the bug gives a reason for it. It is still not a confirmed test, and the bug has not been put
into the CartPole, Acrobot or LunarLander runs at all.

The stall as I first saw it was not reproduced. That run was 300K steps with a higher learning
rate. In the 700K runs here, setting C stayed flat in two runs, rose a little in a third and
got unstuck in two.

I did not show that hidden speed is unimportant in DeepRacer. Every setting that tested extra
frames or the new reward also had the bug. I never combined the bug fix with either one.

In the small environment, trained agents end up well short of what their inputs allow. With
two frames the best policy I could find scores 0.94, and PPO with my training budget scores
0.63. So "two frames did not help" says something about what PPO learns in 1M steps, not about
what two frames contain.

Five runs is few. I worked out before launching how big a difference five runs could detect,
but I had to guess how much runs vary from one to the next, because I had only one earlier
run. My widest guess was a spread of 5.6 steps. The spread across setting C's five runs was
16.3. So the experiments could detect much less than that calculation said. Intervals from five
runs also tend to come out narrower than they should.

Stacking frames to recover velocity is a standard trick. What is mine here is the diagnosis
and the way I tested it.

## How the experiments were set up

There are three groups of runs, and all of them share the same PPO core. The benchmark runs
use the published settings for each environment, which differ in details such as value
clipping.

The small racing environment (360 runs: 18 settings, 20 runs each; three settings repeat
another one and reproduce it exactly, so 300 runs are distinct) is a minimal driving task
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

For these 605 runs I fixed everything in advance. The settings, random seeds, training
lengths, what gets measured, the thresholds and the pass/fail rules are generated into one
file, and that file is tagged before any run that counts. The tag is my own and sits in this
repository; nobody else held it. The analysis script refuses to run if the file differs from
the tagged version, and it rejects any run whose configuration, length, seed or starting commit
does not match.

For the statistics I used interquartile means with bootstrap intervals from 10,000 resamples
(2,000 for the corner-position slope). "Better than" and "the same as" are separate tests,
each with three possible answers. A comparison with too little data comes out as
"inconclusive" and never as "wrong". Two sets of comparisons were declared as families and
corrected with Holm's method: the five DeepRacer settings against C, and three ways of
revealing speed in the small environment. Every other prediction is a list of parts that must
all hold, with no correction.

The small environment took several attempts, and the design as a whole went through eight
versions. Four of those came after I had seen results from an earlier one. One earlier
version was run in full: 170 runs, which showed no benefit from seeing speed. I voided it
because no agent in it crashed, so it could not test a theory about crashing. That is a
judgement made after seeing a result I did not expect, and the runs are kept in
[`deepracer/sweeps/void-revision5/`](../deepracer/sweeps/void-revision5/) so it can be checked.

Four earlier designs each looked right to me and then failed when I measured them. In the first, an agent with no memory and no speed
information survived anyway. In the second, the corner came before the car had built up speed.
In the third, agents learned to crawl along below the speed limit. In the fourth, an agent
that picked speeds at random did as well as one that could see its speed. Each time I had
checked the design against policies I had thought of, and the trained agent found one I had
not. The record of those attempts is in
[`results/revision_audit.csv`](../results/revision_audit.csv), and their runs are still in the
repository.

The planning documents are here too, with a map in [`docs/README.md`](README.md): [the experiment design](specs/2026-09-27-observability-study-rev8-design.md),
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
crashing styles rank 8th and 9th of 9 on total reward. At the discount factor I trained with,
fast clean driving ranks first under both rewards and crashing early still ranks last, but
crashing mid-lap rises to 3rd of 9 under the old reward, because a discount of 0.99 barely
sees past 100 steps.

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
compares the stuck run with the recovered one. Their logs are in
[`deepracer/sweeps/first-runs/`](../deepracer/sweeps/first-runs/). The stuck run stays at 33 to
35 steps for all of its 300K steps and ends at 12.7% of a lap. The recovered run is at 42
steps by 300K and takes off between 420K and 480K.

At the time I read this comparison as ruling out training length and hyperparameters. It does
not. The recovered run took off after the point where the stuck run had already stopped, the
two used different learning rates and entropy bonuses, and it is one run against one run. The
DeepRacer settings were designed to pull apart the two changes I was sure about, the new
reward and the extra frames.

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

## The first agents: three tracks and three race types

These agents were trained first, before I found the bug, so all of them have it. They show what
the agent can do across tracks and race types. They are a description and not evidence: one
training run and five evaluation episodes each.

The time-trial agent was trained on three tracks in sequence:

| Track | Lap completed (mean) | Full laps |
|---|---|---|
| reInvent2019_wide | 52.0% | 2 of 5 |
| reInvent2019_track | 13.9% | 0 of 5 |
| Vegas_track | 10.3% | 0 of 5 |

I then fine-tuned that agent for two harder race types, avoiding obstacles and racing against
another car, each with its own reward. After fine-tuning, lap progress was higher in 4 of the 6
track-and-race combinations, by up to 30 points, and 15 points lower for head-to-bot on
reInvent2019_wide.
With five episodes from one training run, these are not reliable differences.

![Lap progress by track and race type](../deepracer/plots/evaluation_matrix.png)

Recordings on reInvent2019_wide:
[time trial](../deepracer/demos/time_trial/reInvent2019_wide/reInvent2019_wide-time_trial-ppo_agent-episode-0.mp4),
[object avoidance](../deepracer/demos/obstacle_avoidance/reInvent2019_wide/reInvent2019_wide-obstacle_avoidance-ppo_agent-episode-0.mp4),
[head-to-bot](../deepracer/demos/head_to_bot/reInvent2019_wide/reInvent2019_wide-head_to_bot-ppo_agent-episode-0.mp4).
