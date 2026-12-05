# The project in detail

The [README](../README.md) is the short version. This page has the rest, in the order of the
README's three questions.

| Question | Sections here |
|---|---|
| Why did DeepRacer training stall? | [The bug](#the-bug), [All seven DeepRacer settings](#all-seven-deepracer-settings), [The second environment](#the-second-environment), [The reward check](#the-reward-check) |
| Does the agent need to see its own speed? | [Seeing speed](#seeing-speed), [What I predicted and what happened](#what-i-predicted-and-what-happened) |
| What does the bug do to PPO in general? | [The bug on standard benchmarks](#the-bug-on-standard-benchmarks) |

After those come the [limits](#limits), [how the experiments were set up](#how-the-experiments-were-set-up),
[the agent](#the-agent) and [the first agents](#the-first-agents-three-tracks-and-three-race-types),
trained for three tracks and three race types.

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

## The bug on standard benchmarks

Both checks above compare the bug with no bug, in environments I built or tuned myself. That
left three questions. What does the bug make PPO optimise? How much of it does it take to do
damage? And the bug gives the last step of an episode two things from the next one, so which
of the two does the damage?

To answer them I turned the bug into a dial and ran it on CartPole, Acrobot and LunarLander,
with full observations and the published hyperparameters. This is a separate study from the
605 runs. It has 780 runs of its own, 180 in a pilot and 600 in the main set, and the main
set's predictions are frozen at their own tag, `prereg-resets-v1`.

### The dial

The flag GAE sees after an episode ends is `1 − leak`. Leak 0 is the correct trainer and leak 1
is the bug. In between, the end of an episode gets that share of what the bug would give it.
At leak 0 the code is the trainer the 605 runs used: a test trains a registered run again
through the new code path and gets the same record
([`tests/test_bench_reset_leak.py`](../tests/test_bench_reset_leak.py)).

The bug treated every ending alike, so the dial does too by default. An episode that runs out
of time then gets `1 − leak` of the value of the state it was cut off in and `leak` of the
value of a fresh start. A second setting leaks only at real endings and leaves time-outs
correct.

### What the trainer optimises with the leak

GAE with a leaked flag is ordinary GAE on a different problem. In that problem the end of an
episode is a move to a start state, discounted by `gamma × leak` where the correct trainer
discounts it by zero. [`analysis/reset_theory.py`](../analysis/reset_theory.py) works that
problem out exactly for small problems with a table of states, and
[`tests/test_reset_theory.py`](../tests/test_reset_theory.py) checks that the project's own
GAE code agrees with it. Four things follow.

1. Every ending pays a bonus, the value of a fresh start scaled by the leak:

   ```
   V_leak(s) = V_episodic(s) + leak * E[gamma^T | s] * V_leak(start)
   ```

   `T` is the number of steps until the episode ends. Where a fresh start is worth something
   positive, ending sooner pays. Where it is negative, ending later pays.
2. If every step pays the same reward `r`, as in CartPole, then at leak 1 every policy is worth
   exactly `r / (1 − gamma)`. Balancing longer earns nothing. At any leak below 1 the best
   policy is unchanged and only its lead shrinks.
3. Where ending now pays more than carrying on, the best policy flips at a leak that can be
   worked out in advance.
4. The two things the last step gets are separate. One is `leak × gamma × V(start)`, added to
   its error term. I call it the value part. The other is `leak × gamma × lambda` times the
   next episode's advantage, carried back by GAE. I call it the trace part. Points 1 to 3
   follow from the value part alone. The trace part averages to zero when the critic is right,
   so it adds noise and no bias. In the six-step test case near the top of this page, these
   are the 4.95 and the 2.52.

These are statements about which policy is best and what the critic is trained towards. They
do not prove what PPO ends up doing, which is why the runs were needed.

### The pilot

The pilot was 180 runs with 10 seeds per setting, and it is exploratory. I committed its
predictions before making its runs, but it is not tied to a tag.

Its first half tested point 3 on a two-action task I wrote for it. "Sprinting" pays 10 and
ends the episode. "Cruising" pays 1 a step for up to 200 steps. The theory puts the switch at
leak 0.816. Trained agents cruised at leak 0.78 and below and sprinted at 0.86 and above, in
all 10 seeds at each of seven leaks. With a sprint reward of 1, where point 2 applies, they
cruised at every leak below 1 in all 10 seeds, and at leak 1 they split 6 to 4.

Its second half ran the three benchmarks with the correct trainer and with the bug:

| | Correct trainer | With the bug |
|---|---|---|
| CartPole | 500.0 | 12.5 |
| Acrobot | −78.1 | −82.3 |
| LunarLander | 163.5 | 67.5 |

Of the pilot's 16 predictions, 15 passed. The one that failed was about LunarLander: I
predicted that early in training, when a fresh start is worth a large negative amount, the bug
would make more episodes run to the time limit. It did not (a difference of −0.02 in the share
of such episodes, interval −0.06 to 0.00). The table is
[`results/exploratory/resets/pilot.md`](../results/exploratory/resets/pilot.md).

### The main runs

The main set is 600 runs: 30 settings with 20 seeds each. The seeds are 10 to 29, which no
earlier run had used, so no run here was seen before its prediction was written. The
predictions and pass rules are the top of
[`analysis/reset_main.py`](../analysis/reset_main.py). That file and twelve others, the
trainer among them, were tagged before any run, and the sweep refuses to train if any of
them differs from the tag.

There are 25 predictions. Fifteen count seeds and need 16 of 20. Ten compare two settings and
are tested together with Holm's correction at 5%. All 15 of the first kind passed and 8 of the
10 comparisons did. Everything is in [`results/resets/main.md`](../results/resets/main.md).
Scores below are interquartile means over the 20 seeds, taken over the last 10% of training.
Where I give an interval for one of the ten comparisons, it is the wider one that Holm's
correction assigns to it.

**How much leak does it take?**

| Leak | CartPole (steps balanced, of 500) | Acrobot (return) | LunarLander (return) |
|---|---|---|---|
| 0, the correct trainer | 500 | −78.0 | 219.9 |
| 0.5 | 500 | −78.1 | 149.6 |
| 0.9 | 500 | −80.2 | 124.7 |
| 0.99 | 291 | −82.5 | 79.5 |
| 1, the bug | 13 | −83.4 | 68.0 |

CartPole is the constant-reward case, and it does what point 2 says. It learns at every leak
below 1, in 20, 20, 20 and 18 of 20 seeds, and in none at leak 1. At leak 0.99 the lead of the
best policy over the worst is down to 4% of the value, and the agent gets less far in the
same number of steps: 291 where the lower leaks reach 500. Acrobot and LunarLander have no
such edge. They get worse as the leak goes up.

Acrobot loses 5.4 points at leak 1 (interval 4.2 to 6.4). That is small. Every step costs 1
until the goal, so even at leak 1 reaching the goal a step sooner saves that step's cost, and
a weak signal is left. LunarLander loses 152 (95 to 191).

**Which part does the damage?**

These four settings are all at leak 1 with time-outs left correct, because the two parts can
only be separated at a real ending.

| | CartPole | Acrobot | LunarLander |
|---|---|---|---|
| Correct trainer | 500 | −78.0 | 219.9 |
| Both parts | 13 | −83.0 | 47.7 |
| Value part alone | 16 | −82.6 | 50.3 |
| Trace part alone | 500 | −78.4 | 219.9 |

The value part alone does what the whole bug does. The trace part alone ends where the correct
trainer ends, on all three. I had predicted both halves for CartPole and for LunarLander's
episode lengths, and marked the trace half as the riskier one, because point 4 needs the
critic to be right and early in training it is not. Both passed in all 20 CartPole seeds.

The trace-only runs are not the correct trainer's runs over again. In no seed, on any of the
three, did the two produce the same episodes. They are different computations that end in the
same place.

**Why CartPole ends up worse than random**

At leak 1 a CartPole agent balances for about 13 steps. One that picks actions at random
lasts about 22. Point 2 does not explain that. It says there is nothing to learn, not that
the agent should get worse.

The pilot suggested a reason. The critic starts at 0 and has to climb to `1 / (1 − gamma)`,
which is 50. During the climb it rated the last state before a fall above a fresh start, where
the true difference at leak 1 is zero. Heading for a fall then looks like progress. I turned
that into two predictions for new seeds, and both passed. In the first 5% of training the
critic rated the state before a fall above a fresh start in 19 of 20 seeds, and the policy
lost entropy faster than with the correct trainer (0.49 against 0.60, where two equally likely
actions give 0.69). Two passed predictions make the explanation more believable. They do not
show that it is the cause.

**Does a penalty for falling undo it on CartPole?**

With a penalty, the reward is no longer the same on every step, so by point 2 falling less
should be better again at leak 1.

| Reward | Correct trainer | With the bug |
|---|---|---|
| 1 a step (CartPole itself) | 500 | 13 |
| 1 a step, 1 less on the step where the pole falls | 500 | 439 |
| 1 a step, 10 less on the step where the pole falls | 500 | 500 |
| 0 a step, −1 on the step where the pole falls | 459 | 473 |

All 60 runs with the bug and a penalty learned. With the small penalty, 9 of the 20 seeds
ended well short of 500, between 150 and 470. The theory also says the second and fourth rows are the
same problem at leak 1. I did not predict that they would train alike, and they did not come
out identical: 439 against 473.

**What did not hold**

Two of the ten comparisons failed, and they are the two where the theory had the least to
stand on. Once a LunarLander agent is competent, a fresh start is worth a large positive
amount, so by point 1 the leak pays for ending an episode. I predicted that late episodes
would be shorter at every leak above 0. They were at leak 0.99 and leak 1. At leak 0.9 they
were not measurably different, and at leak 0.5 they were longer:

| Leak | Late episodes that ran to the time limit | Late episode length | Return over the last 10% of training | Return of the final policy, run greedily |
|---|---|---|---|---|
| 0 | 0.65 | 781 | 219.9 | 258.7 |
| 0.5 | 0.90 | 923 | 149.6 | 257.7 |
| 0.9 | 0.69 | 748 | 124.7 | 254.7 |
| 0.99 | 0.41 | 503 | 79.5 | 245.6 |
| 1 | 0.34 | 442 | 68.0 | 225.8 |
| 1, real endings only | 0.03 | 195 | 47.7 | 72.6 |

"Late" is the last 30% of training. This table and what I say about it are exploratory. I
made it after the predictions were scored, with
[`analysis/reset_followup.py`](../analysis/reset_followup.py), and its intervals are in
[`results/exploratory/resets/main_followup.md`](../results/exploratory/resets/main_followup.md).

Three things in it were not what I expected. The correct trainer hovers a lot: about 65% of
its late episodes run to the 1,000-step limit. At leak 0.5 that goes up to about 90%. And at leak 0.5 and 0.9
the final policy, run without sampling, lands about as well as the correct trainer's (257.7
and 254.7 against 258.7), even though the return during training is much lower. So an
in-between leak seems to hold the agent in the hovering stage for longer, not to stop it
learning to land.

My reading, which I have not tested, is about time-outs. In the bug's own form a time-out
leaks too, so hovering to the limit also collects part of a fresh start's value, and the
pressure to end early that I predicted from point 1 is weaker than I assumed. The last row
fits that: when only real endings leak, late episodes last 195 steps and almost none reach
the limit. I do not know why leak 0.5 hovers more than leak 0.

One passed prediction is not independent evidence. I predicted that CartPole would also fail
to learn at leak 1 when only real endings leak. No CartPole episode at leak 1 gets near the
time limit, so in all 20 seeds those were the same runs as the ones with every ending
leaking. The prediction said beforehand that this could happen.

**Limits of this study**

It covers three small benchmarks with discrete actions, full observations and one set of PPO
hyperparameters each. DeepRacer has no dial: I have not run it at an in-between leak or with
the two parts separated.

"The trace part is harmless" means I could not measure a difference. On LunarLander the
interval for trace-only minus correct is about 50 points either way.

The theory is about which policy is best. It predicted the constant-reward results and the
switch point in the two-action task, and it did not predict LunarLander's behaviour at the
in-between leaks.

The tag is mine and sits in this repository, as with the 605 runs. The 600 runs were made on
Linux, on Georgia Tech's PACE cluster, so their leak-0 runs are not digit-for-digit the same
as runs made on my laptop. Every comparison here is between runs from the same machine type
and library versions, and the analysis refuses to score a mix.

## Seeing speed

The theory I started with was that the agent stalls because it cannot see how fast it is
going. Most of the 605 runs test whether seeing speed matters, in three places.

On the benchmarks I removed the velocities from the observation. These are final-window
returns, as interquartile means over 10 runs:

| What the agent sees | CartPole | Acrobot | LunarLander |
|---|---|---|---|
| Everything | 500.0 | −78.1 | 163.5 |
| Velocities hidden, 1 frame | 46.9 | −348.7 | −51.1 |
| Velocities hidden, 2 frames | 406.0 | −81.9 | −37.0 |
| Velocities hidden, 4 frames | 382.7 | −73.8 | −8.8 |
| Velocities hidden, the same frame 4 times | 45.1 | −333.6 | −39.1 |
| Velocities hidden, 4 frames in shuffled order | 30.3 | −100.8 | −41.8 |
| Velocities hidden, 1 frame, network with memory | 385.2 | −79.1 | −50.9 |

In the small racing environment the score is distance covered as a fraction of what a strong
reference driver covers, as interquartile means over 20 runs:

| What the agent sees | Score |
|---|---|
| 1 frame | 0.63 |
| 2 frames | 0.63 |
| 3 frames | 0.67 |
| 4 frames | 0.70 |
| The same frame 4 times | 0.61 |
| 4 frames in shuffled order | 0.63 |
| 1 frame, with speed given as an input | 0.72 |
| 1 frame, network with memory | 0.74 |

In a version of that environment where the car responds instantly, one frame scores 0.98 and
four frames 0.99. With some inertia (0.75) they score 0.65 and 0.87, the largest gap of the
three levels I ran. The figure at the end of the next section shows this.

In DeepRacer the comparison is in the table of seven settings above: 2 frames, 4 frames and
the same frame 4 times all land within the run-to-run spread of the 1-frame setting, and all
of those runs had the bug.

## What I predicted and what happened

The study of the bug on the benchmarks has its own predictions and they are listed in its
section above. This section is about the 605 runs.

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

The DeepRacer bug result rests on one setting with five runs, plus a second-environment check
that I planned after the fact. The effect is large, it shows up in every run, and the
arithmetic of the bug gives a reason for it. It is still not a confirmed test. The study on
CartPole, Acrobot and LunarLander was planned in advance and does confirm that the bug hurts
there, but it is a different trainer on different tasks. It says nothing direct about how
much of the DeepRacer stall the bug explains.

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

The 605 runs are in three groups, and all of them share the same PPO core. The benchmark runs
use the published settings for each environment, which differ in details such as value
clipping. The study of the bug on the benchmarks came later and is set up separately. It is
described in [its own section](#the-bug-on-standard-benchmarks).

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
The crash rate was 0.00 to 0.01 in every setting (`verdict.txt` in that folder). The agents had
learned to crawl just below the corner's speed limit and run out the clock, which the
500-step limit allowed. The next version cut the limit to 400 steps and required a trained
agent that cannot see its speed to crash before any result could count.

Four earlier designs each looked right to me and then failed when I measured them. In the first, an agent with no memory and no speed
information survived anyway. In the second, the corner came before the car had built up speed.
In the third, agents learned to crawl along below the speed limit. In the fourth, an agent
that picked speeds at random did as well as one that could see its speed. Each time I had
checked the design against policies I had thought of, and the trained agent found one I had
not. The record of those attempts is in
[`results/revision_audit.csv`](../results/revision_audit.csv), and their runs are still in the
repository.

The design documents and build plans are not in the tree. Code comments and run records cite
them by path, for example `docs/specs/2026-09-27-observability-study-rev8-design.md`. They are
in the history, and `git show 2c95804:<path>` prints any of them. The step-by-step build plans
are under `docs/plans/` at the tag `results-v8`. What was fixed before the runs is in
[`protocol/`](../protocol/), which is still here.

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
