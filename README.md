# DeepRacer PPO

A PPO agent that learns to drive in the AWS DeepRacer simulator from two cameras and a LIDAR,
and 605 training runs to find out what helps it learn and what does not.

The biggest thing I found was one line in my own training loop. Fixing that line and changing
nothing else took the car from 17% of a lap to 96%, in all five runs.

![Lap completed during training, with the bug and with it fixed](docs/figures/bug_vs_fix.png)

## What is in the project

| Part | What it is |
|---|---|
| The agent | My PPO implementation, a network for stereo cameras and LIDAR, and a trainer that restarts the simulator when it fails. Trained for time trials on three tracks, then fine-tuned to avoid obstacles and to race another car |
| DeepRacer experiments | 35 runs of 700K steps that change one thing at a time: the reward, the number of camera frames, the bug |
| A small racing environment | A driving task I built that trains in about six minutes, so I could do hundreds of runs. 360 runs |
| Standard benchmarks | CartPole, Acrobot and LunarLander with their velocities hidden. 210 runs |
| The bug on standard benchmarks | The same bug put into CartPole, Acrobot and LunarLander at adjustable strength, to find out how much of it does damage and which part of it. 780 more runs, with their own predictions |
| The record | The raw record of every run, one analysis script per result, and the predictions I wrote down before the runs |

## Where training got stuck

Early in the project the agent stopped improving. Every episode ended in a crash after about
34 steps, roughly 13% of a lap, and the curve stayed flat for the whole 300K steps of that
run.

I had two theories about why, the reward and the camera input. Neither explained it. The rest
of this page is how I found the real cause and how sure I am of it.

## What went wrong

After every action, PPO asks whether things went better or worse than expected. To answer, it
looks one step ahead at what the critic thinks the next state is worth. When an episode ends
there is no next state, so that value has to be zero. The trainer knows when to do this from a
flag that marks the end of each episode.

My loop cleared that flag by accident:

```python
# simplified from deepracer/src/run.py
next_done = float(terminated or truncated)   # 1.0 when the episode just ended
if terminated or truncated:
    obs, info = env.reset()
    next_done = 0.0                          # the bug
```

With the flag cleared, a crash was not treated as an ending. The step after a crash is the
first step of the next episode, with the car back on the start line. So every crash was
credited with whatever a fresh start is worth. Crashing stopped looking costly, and could
look better than driving on.

On a small hand-built example, the score PPO gives the crashing action is −6.00 with the flag
correct and +1.47 with the bug. A bad action becomes a good-looking one. That is the arithmetic
on a toy case. I did not record the critic's values during the DeepRacer runs, so I have not
measured how often this happened there.

The fix is the `--fix-dones` option, which leaves the flag alone. The equations are in
[the detailed write-up](docs/full-results.md#the-bug).

## Why I think that was the main cause

By the time I found the bug I had already changed the reward, the number of camera frames and
some training settings, so I tested each change on its own. Every row is five training runs of
700K steps on the same track.

| What I changed | Lap completed | Runs that got unstuck |
|---|---|---|
| Nothing: old reward, one frame, bug left in | 17% | 2 of 5 |
| The reward function | 16% | 2 of 5 |
| 4 camera frames as input, not 1, so the agent can tell how fast it is going | 20% | 3 of 5 |
| Both the reward and the 4 frames | 47% | 4 of 5 |
| Only the bug fix | 96% | 5 of 5 |

"Lap completed" is taken over the last 10% of training and is the average of the middle three
of the five runs, so one unusual run does not move it. A run counts as unstuck by a rule I set
before these runs: two 30K-step windows in a row averaging more than 50 steps per episode, or
a rise of more than 15 steps from the first window to the last. Runs that stay flat sit at
about 31 steps.

The first row is not an exact repeat of my first run. That run used a slightly higher learning
rate and stopped at 300K steps. All five rows use the later settings and run for 700K.

With five runs each, the first three rows cannot be told apart. The fourth is higher in four
of its five runs. Only the last is clearly different in every run.

### Theory 1: the reward function

My first explanation was that the old reward "silently rewards crashing". It does not. A
[short script](analysis/phase0_reward_analysis.py) scores nine driving styles under the old
reward. The best-scoring style is a clean lap, and crashing early scores worst. Crashing
mid-lap is second worst on total reward, though with the discount I trained with it comes
third of nine, because that discount barely sees past 100 steps. In the simulator, swapping
the reward on its own made no measurable difference: 16% against 17%.

### Theory 2: the agent cannot see its own speed

The agent chooses a speed, but from a single frame it cannot tell how fast it is already
going. I was confident in this one and built most of the experiments around it.

There is something to it: in the small environment further down, being able to see speed does
help a little. But in DeepRacer, four frames gave 20% against 17%, a gap well inside the
run-to-run spread. A control that feeds it the same frame four times, which adds input but no
speed information, did no worse (25%). So I have no evidence that the extra frames helped for
the reason I thought.

### The bug

Fixing it alone gives 96%, and all five runs got unstuck. They all passed 50 steps per episode
within the first 90K steps of training. The earliest any run with the bug got there was
between 210K and 240K.

The bug slows learning down and makes it unreliable. It does not stop it. Of the 30 runs with
the bug, 17 passed 50 steps at some point, one as late as 600K, and 25 were still improving
when training ended. A 700K budget cannot tell "much slower" from "never".

The row with both changes, at 47%, is what I had originally called the fix. It does help:
four of its five runs got unstuck, and the fifth stayed at 16%. That is why I believed the
reward story for so long. It gets half as far as the one-line fix, and it still has the bug.

## Checking it somewhere else

To make sure this was not something odd about DeepRacer, I wrote a small racing environment
that trains in about six minutes and put the bug into it on purpose. That is 40 runs, 10 per
setting. The 20 with the correct trainer repeat earlier runs exactly, so 20 were new. The
score is distance covered, as a fraction of what a strong reference driver covers.

| | Correct trainer | With the bug |
|---|---|---|
| Agent cannot see its speed | 0.63 | 0.33 |
| Agent can work out its speed from 4 frames | 0.71 | 0.35 |

The bug cuts the score roughly in half either way: it costs 0.30 with one frame (95% interval
0.27 to 0.33) and 0.36 with four (0.32 to 0.39). Being able to see speed adds 0.08 (0.04 to
0.12) when the trainer is correct.

This environment is not a copy of DeepRacer. A crash in it scores zero, with no penalty, and
its correct trainer handles episodes that run out of time differently from my DeepRacer fix.

## The same bug on standard benchmarks

Both checks so far were in environments I built or tuned myself. So I put the bug into
CartPole, Acrobot and LunarLander, with nothing hidden and with published settings. I also
made it adjustable, as a dial from 0 (the correct trainer) to 1 (the bug), and worked out on
paper what PPO is optimising at each setting. Then I wrote down 25 predictions, tagged them,
and made 600 runs, 20 for each setting.

The bug hands the last step of an episode two things from the next episode. One is the value
of a fresh start. The other is the next episode's advantages, which the advantage calculation
carries back across the reset. The main result is that only the first one does damage:

| | CartPole | Acrobot | LunarLander |
|---|---|---|---|
| Correct trainer | 500 | −78.0 | 219.9 |
| With the bug | 13 | −83.0 | 47.7 |
| Only the value of a fresh start | 16 | −82.6 | 50.3 |
| Only the carried-back advantages | 500 | −78.4 | 219.9 |

Higher is better in every column. CartPole is steps balanced out of 500, and the other two
are returns. Each number is over the last 10% of training, averaged over the middle 10 of 20
runs. In this table the bug is applied only where an episode really ends, because that is
where its two parts can be separated. Applied when an episode runs out of time as well, as in
my loop, it scores 13, −83.4 and 68.0.

On CartPole the bug is worse than doing nothing: an agent that picks actions at random lasts
about 22 steps.

How much of the bug it takes depends on the task. CartPole pays 1 for every step, and for a
reward like that the maths says the best policy stays the best at any setting below 1, and
at 1 every policy is worth exactly the same. That is what happened. At 0.99 it still learned
in 18 of 20 runs, and at 1 in none. LunarLander has no such edge and gets worse all the way
up:

| Dial | 0 | 0.5 | 0.9 | 0.99 | 1 |
|---|---|---|---|---|---|
| CartPole | 500 | 500 | 500 | 291 | 13 |
| LunarLander | 219.9 | 149.6 | 124.7 | 79.5 | 68.0 |

Of the 25 predictions, 23 held. The two that failed were both about LunarLander at the
in-between settings. I predicted episodes there would get shorter. At 0.9 they did not
change, and at 0.5 they got longer. The maths, the pilot, all 25 predictions and the limits
are in [the detailed write-up](docs/full-results.md#the-bug-on-standard-benchmarks).

## What this does not show

Five runs per setting is not many. Before the runs I guessed how much they would vary from
one to the next, and the real spread came out about three times my widest guess. So the
experiments could detect less than I planned for.

I wrote my predictions and pass/fail rules down before any of the runs reported here, and
tagged that commit so I could not adjust them afterwards. The design did not arrive in one go.
It went through eight versions, and four of those came after I had seen results from an
earlier one. One earlier version was a full set of 170 runs that showed no benefit from seeing
speed. I threw it out because no agent in it ever crashed, which made it a poor test. Those
runs are still in the repository, marked void.

One rule was that the original trainer had
to stay stuck in at least 4 of 5 runs for the DeepRacer comparisons to count as formal tests.
Only 2 did. Two others crept out late on their own, and you can see them in the figure. So by
my own rule the DeepRacer table is an observation, not a confirmed test. I think the gap is
too large and too consistent to be noise, and the second environment backs it up, but that is
its status. The second-environment check was also planned after I had seen the DeepRacer
result.

I never ran the bug fix together with four frames or with the new reward, so I cannot say how
much either adds on top of it.

The benchmark study shows what the bug does to CartPole, Acrobot and LunarLander. It does not
show how much of the DeepRacer stall the bug explains. DeepRacer has only been run with the
bug fully on or fully off, never with one of its two parts alone.

The 34 steps and 13% at the top come from my first run. Its log is in
[`deepracer/sweeps/first-runs/`](deepracer/sweeps/first-runs/). It is one run and is not part
of the 605. The runs among the 605 that stayed flat sit at about 31 steps and 11% of a lap.

Several of my other predictions were wrong as well. They are all listed, with how each turned
out, in [the detailed write-up](docs/full-results.md#what-i-predicted-and-what-happened).

## What else is in here

The 605 training runs are in three groups: 360 in the small racing environment, 210 on
CartPole, Acrobot and LunarLander with their velocities hidden, and the 35 DeepRacer runs
above. Three of the small-environment settings repeat another setting and reproduce it
exactly, so 545 of the 605 are distinct. All of them share the same PPO core.
[The detailed write-up](docs/full-results.md) covers all seven DeepRacer settings, the other
two groups, how the experiments were set up, and the agents for the three race types.
[`results/summary.md`](results/summary.md) has every number.

The benchmark study of the bug is not part of the 605. It came later and has its own
predictions and its own tag: 180 runs in a pilot and 600 in the main set. Its numbers are in
[`results/resets/main.md`](results/resets/main.md).

## The agent

The input is a stereo pair of 120 × 160 grayscale camera images and a 64-beam LIDAR scan, for
up to four frames. The output is one of 15 actions: three speeds (0.5, 0.8 and 1.2 m/s), each
with five steering angles.

The cameras go through a small convolutional network shared between the left and right eye,
and the LIDAR through a 1D convolutional one. Their outputs are joined into 128 numbers that
feed the actor and the critic.

PPO settings: learning rate 1e-4 with linear decay, γ = 0.99, λ = 0.95, clip 0.2, 512-step
rollouts, 4 epochs, minibatch 128.

I trained it for time trials on three tracks in sequence, then fine-tuned it to avoid
obstacles and to race another car, each with its own reward. Those agents were trained before
I found the bug, so they all have it. The time-trial agent completes 52% of a lap on average
on the widest track, and 2 of 5 full laps. The numbers, a figure and recordings are in
[the detailed write-up](docs/full-results.md#the-first-agents-three-tracks-and-three-race-types).

## Running it

The raw record of every run is committed, so everything except re-running DeepRacer works on
any machine with Python 3.12.

```bash
python -m pip install -r requirements.txt
```

Box2D, which LunarLander uses, builds from source and needs the SWIG tool first
(`brew install swig` on a Mac, `apt-get install swig` on Linux).

[`requirements.txt`](requirements.txt) pins every package. To check it, I installed it into an
empty environment, ran the tests, and re-ran two of the saved CartPole runs. Both came out
identical to the saved records. That was on the same machine that made the runs. On a
different kind of processor the numbers are not bit-for-bit the same: the tests also run on
GitHub's Linux machines, and the two checks that compare training output exactly are skipped
there because it differs in the last digits.

```bash
python -m pytest -m "not slow" tests           # 775 tests, about 3 minutes
python analysis/phase0_reward_analysis.py      # the reward check, under a second
python -m analysis.all                         # rebuilds every table for the 605 runs
python -m analysis.reset_main                  # scores the 25 predictions of the benchmark study
python -m analysis.reset_followup              # the look at those runs afterwards (exploratory)
python -m analysis.figures                     # the figures
python -m analysis.readme_figure               # the figure at the top of this page
```

To train again instead of re-analysing:

```bash
python deepracer/testbed/sweep.py --experiment T2v8    # also T3v8, T4v8, T5v8
python deepracer/benchmarks/sweep.py
python -m analysis.exploratory_dones e3-run --workers 8
python deepracer/resets/sweep.py --workers 8           # the benchmark study's pilot
python deepracer/resets/main_sweep.py --workers 8      # its 600 main runs, about 15 CPU-hours
```

A run whose record is already committed is skipped, so move the record aside to train it
again.

Re-running DeepRacer needs the simulator and a third-party harness around it that is not in
this repository. [`docs/simulator-harness.md`](docs/simulator-harness.md) says what it has to
provide. The job scripts I used are in [`pace/`](pace/).

## Layout

```
deepracer/src/          PPO, the DeepRacer trainer, the network, frame stacking
deepracer/testbed/      the small racing environment
deepracer/benchmarks/   CartPole, Acrobot and LunarLander with velocities hidden
deepracer/resets/       the bug as a dial on those three, and the tasks built for it
deepracer/sweeps/       the raw record of every run
analysis/               one script per result
protocol/               the predictions and rules, frozen before the runs
results/                generated tables and figures
tests/                  one file per module
docs/                   the detailed write-up and design notes (map in docs/README.md)
```

## Notes

The DeepRacer runs and the 600 main runs of the benchmark study used Georgia Tech's PACE
cluster. Everything else ran on an Apple M2 Pro.

The simulator harness is third-party and is not in this repository. Two pieces of my code
started from the starter code that comes with it: the convolution block and the outline of the
sensor encoders in [`transforms.py`](deepracer/src/transforms.py), and the base agent interface
in [`agents.py`](deepracer/src/agents.py). The frame stacking, the PPO agent, the trainer, the
experiments and the analysis are mine.

This repository's history is a filtered copy of my original one, with the third-party harness
and a few unrelated files removed. That changes commit ids, so
[`protocol/commit-map.tsv`](protocol/commit-map.tsv) maps the ids stored in the run records to
the ids here.

The code is under the [MIT license](LICENSE). To cite it, see [`CITATION.cff`](CITATION.cff).
