# DeepRacer PPO

Finding out why a PPO agent kept crashing 13% of the way round the track.

I trained a PPO agent to drive in the AWS DeepRacer simulator from two cameras and a LIDAR. It
got stuck early. Every episode ended in a crash after about 34 steps, roughly 13% of a lap, and
more training did not help.

I had two theories about why. Both were wrong. The real cause was one line in my training
loop, and fixing that line while changing nothing else took the car from 17% of a lap to 96%.

![Lap completed during training, with the bug and with it fixed](docs/figures/bug_vs_fix.png)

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
credited with whatever a fresh start is worth. Crashing stopped looking costly, and sometimes
looked better than driving on.

On a small hand-built example, the score PPO gives the crashing action is −6.00 with the flag
correct and +1.47 with the bug. A bad action becomes a good-looking one.

The fix is the `--fix-dones` option, which leaves the flag alone. The equations are in
[the detailed write-up](docs/full-results.md#the-bug).

## How I know that was the cause

By the time I found the bug I had already changed two other things, so I tested each change on
its own. Every row is five training runs of 700K steps on the same track.

| What I changed | Lap completed | Runs that got unstuck |
|---|---|---|
| Nothing (the original trainer) | 17% | 2 of 5 |
| The reward function | 16% | 2 of 5 |
| 4 camera frames as input, not 1, so the agent can tell how fast it is going | 20% | 3 of 5 |
| Both the reward and the 4 frames | 47% | 4 of 5 |
| Only the bug fix | 96% | 5 of 5 |

"Lap completed" is averaged over the last 10% of training. A run counts as unstuck by a rule I
set before running anything: roughly, its episodes average more than 50 steps by the end,
against about 34 when stuck.

### Theory 1: the reward function

My first write-up said the old reward "silently rewards crashing". It does not. A
[short script](analysis/phase0_reward_analysis.py) scores nine driving styles under the old
reward, and the two that crash come last. In the simulator, swapping the reward on its own
changed nothing: 16% against 17%.

### Theory 2: the agent cannot see its own speed

The agent chooses a speed, but from a single frame it cannot tell how fast it is already
going. I was confident in this one and built most of the study around it.

There is something to it: in the small environment further down, being able to see speed does
help a little. But in DeepRacer, giving the agent four frames only moved it from 17% to 20%.
A control that feeds it the same frame four times, which adds input but no speed information,
did at least as well (25%). So the extra frames were not helping for the reason I thought.

### The bug

Fixing it alone gives 96%, and all five runs got unstuck. They all passed 50 steps per episode
within the first 90K steps of training. No run with the bug got there before 240K.

The row with both changes, at 47%, is what I had originally called the fix. It does help,
which is why I believed the reward story for so long. It gets half as far as the one-line fix,
and it still has the bug.

## Checking it somewhere else

To make sure this was not something odd about DeepRacer, I wrote a small racing environment
that trains in about six minutes and put the bug into it on purpose. That was 40 more runs,
10 per setting. The score is distance covered, as a fraction of what a strong reference driver
covers.

| | Correct trainer | With the bug |
|---|---|---|
| Agent cannot see its speed | 0.63 | 0.33 |
| Agent can work out its speed from 4 frames | 0.71 | 0.35 |

The bug cuts the score roughly in half either way. Being able to see speed adds 0.08 when the
trainer is correct.

## What this does not show

Five runs per setting is not many.

I wrote my predictions and pass/fail rules down before running the experiments, and tagged
that commit so I could not adjust them afterwards. One rule was that the original trainer had
to stay stuck in at least 4 of 5 runs for the DeepRacer comparisons to count as formal tests.
Only 2 did. Two others crept out late on their own, and you can see them in the figure. So by
my own rule the DeepRacer table is an observation, not a confirmed test. I think the gap is
too large and too consistent to be noise, and the second environment backs it up, but that is
its status. The second-environment check was also planned after I had seen the DeepRacer
result.

I never ran the bug fix together with four frames or with the new reward, so I cannot say how
much either adds on top of it.

Several of my other predictions were wrong as well. They are all listed, with how each turned
out, in [the detailed write-up](docs/full-results.md#what-i-predicted-and-what-happened).

## What else is in here

The study is 605 training runs in three groups: 360 in the small racing environment, 210 on
CartPole, Acrobot and LunarLander with their velocities hidden, and the 35 DeepRacer runs
above. All of them use the same PPO code. [The detailed write-up](docs/full-results.md) covers
all seven DeepRacer settings, the other two groups, how the experiments were set up, and the
earlier agent that started this. [`results/summary.md`](results/summary.md) has every number.

## The agent

The input is a stereo pair of 120 × 160 grayscale camera images and a 64-beam LIDAR scan, for
up to four frames. The output is one of 15 actions: three speeds (0.5, 0.8 and 1.2 m/s), each
with five steering angles.

The cameras go through a small convolutional network shared between the left and right eye,
and the LIDAR through a 1D convolutional one. Their outputs are joined into 128 numbers that
feed the actor and the critic.

PPO settings: learning rate 1e-4 with linear decay, γ = 0.99, λ = 0.95, clip 0.2, 512-step
rollouts, 4 epochs, minibatch 128.

## Running it

The raw record of every run is committed, so everything except re-running DeepRacer works on
any machine with Python.

```bash
cd deepracer && conda env create -f environment.yaml && cd ..
conda activate deepracer
```

```bash
python -m pytest -m "not slow" tests           # 633 tests, about 2.5 minutes
python analysis/phase0_reward_analysis.py      # the reward check, under a second
python -m analysis.all                         # rebuilds every table in results/
python -m analysis.figures                     # the figures
python -m analysis.readme_figure               # the figure at the top of this page
```

To train again instead of re-analysing:

```bash
python deepracer/testbed/sweep.py --experiment T2v8    # also T3v8, T4v8, T5v8
python deepracer/benchmarks/sweep.py
python -m analysis.exploratory_dones e3-run --workers 8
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
deepracer/sweeps/       the raw record of every run
analysis/               one script per result
protocol/               the predictions and rules, frozen before the runs
results/                generated tables and figures
tests/                  one file per module
docs/                   the detailed write-up, design notes and plans
```

## Notes

The DeepRacer runs used Georgia Tech's PACE cluster. Everything else ran on an Apple M2 Pro.

The simulator harness is third-party and is not in this repository. Two pieces of my code
started from the starter code that comes with it: the convolution block and the outline of the
sensor encoders in [`transforms.py`](deepracer/src/transforms.py), and the base agent interface
in [`agents.py`](deepracer/src/agents.py). The frame stacking, the PPO agent, the trainer, the
experiments and the analysis are mine.

This repository's history is a filtered copy of my original one, with the third-party harness
and a few unrelated files removed. That changes commit ids, so
[`protocol/commit-map.tsv`](protocol/commit-map.tsv) maps the ids stored in the run records to
the ids here.

A paper on the study is in progress. The code is under the [MIT license](LICENSE).
