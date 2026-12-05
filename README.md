# DeepRacer PPO

This is my own implementation of PPO and the agents I trained with it in three places: the
standard benchmarks CartPole, Acrobot and LunarLander, a small racing environment I built,
and the AWS DeepRacer simulator, where the agent drives from two cameras and a LIDAR. One
150-line core ([`ppo_core.py`](deepracer/src/ppo_core.py)) is shared by all three trainers.

Early on, the DeepRacer agent stopped improving. Working out why became the second half of
the project: about 1,400 training runs on three questions. For most of them I wrote down what
I expected before running anything, and a fair share of what I expected was wrong.

| Question | Short answer |
|---|---|
| [Why did DeepRacer training stall?](#why-training-stalled) | One line in my training loop mishandled the end of an episode. Fixing it took the car from 17% of a lap to 96%. The two causes I suspected first explained little |
| [Does the agent need to see its own speed?](#does-the-agent-need-to-see-its-own-speed) | On the benchmarks, very much. In my racing environment, a little. In DeepRacer I could not measure it |
| [What does that mistake do to PPO in general?](#what-the-mistake-does-to-ppo-in-general) | It pays the agent the value of a fresh start every time an episode ends. Only one of its two parts does damage, and how much depends on the reward |

## What is in the project

| Part | What it is |
|---|---|
| The PPO core | Advantage estimation, the clipped loss and the update, in one file that every trainer here imports |
| The DeepRacer agent | A network for stereo cameras and LIDAR, and a trainer that restarts the simulator when it fails. Trained for time trials on three tracks, then fine-tuned to avoid obstacles and to race another car |
| A small racing environment | A driving task I built that trains in about six minutes, so I could do hundreds of runs |
| Benchmarks | CartPole, Acrobot and LunarLander with published settings, with switches to hide their velocities and to put the bug in at any strength |
| The experiments | 605 runs planned in advance (35 in DeepRacer, 360 in the small environment, 210 on the benchmarks), then 780 more on the bug. The raw record of every run is here, with one analysis script per result and the predictions I wrote down first |

## Why training stalled

Early in the project the agent stopped improving. Every episode ended in a crash after about
34 steps, roughly 13% of a lap, and the curve stayed flat for the whole 300K steps of that
run.

I had two theories, the reward function and the camera input, and I changed both. Then I
found a bug. To see what each change was worth I tested them one at a time. Every row is five
training runs of 700K steps on the same track.

| What I changed | Lap completed | Runs that got unstuck |
|---|---|---|
| Nothing: old reward, one camera frame, bug left in | 17% | 2 of 5 |
| The reward function | 16% | 2 of 5 |
| 4 camera frames as input, so the agent can tell how fast it is going | 20% | 3 of 5 |
| Both the reward and the 4 frames | 47% | 4 of 5 |
| Only the bug fix | 96% | 5 of 5 |

![Lap completed during training, with the bug and with it fixed](docs/figures/bug_vs_fix.png)

"Lap completed" is taken over the last 10% of training and is the average of the middle three
of the five runs. A run counts as unstuck by a rule I set before these runs. With five runs
each, the first three rows cannot be told apart. Only the last is clearly different in every
run.

The bug is in how the loop handles the end of an episode. After every action, PPO asks whether
things went better or worse than expected, and to answer it looks one step ahead at what the
critic thinks the next state is worth. When an episode ends there is no next state, so that
value has to be zero. A flag tells the trainer when. My loop cleared the flag by accident:

```python
# simplified from deepracer/src/run.py
next_done = float(terminated or truncated)   # 1.0 when the episode just ended
if terminated or truncated:
    obs, info = env.reset()
    next_done = 0.0                          # the bug
```

With the flag cleared, a crash was not treated as an ending. The step after a crash is the
first step of the next episode, with the car back on the start line, so every crash was
credited with whatever a fresh start is worth. Crashing stopped looking costly.

The bug slows learning down and makes it unreliable. It does not stop it: of the 30 runs with
the bug, 17 got past 50 steps per episode at some point. The row with both of my first
changes, at 47%, is what I had originally called the fix, which is why I believed the reward
story for so long.

To check this was not something odd about DeepRacer, I put the bug into my small racing
environment on purpose, 10 runs per setting. The score is distance covered, as a fraction of
what a strong reference driver covers.

| | Correct trainer | With the bug |
|---|---|---|
| Agent sees one frame | 0.63 | 0.33 |
| Agent sees four frames | 0.71 | 0.35 |

## Does the agent need to see its own speed?

The agent chooses a speed, but from a single camera frame it cannot tell how fast it is
already going. This was the theory I was most confident in, and most of the 605 planned runs
test it. The usual remedy is to give the agent the last few frames.

On the benchmarks I removed the velocities from what the agent sees. Each number is the score
over the last 10% of training, 10 runs per setting.

| What the agent sees | CartPole | Acrobot | LunarLander |
|---|---|---|---|
| Everything | 500.0 | −78.1 | 163.5 |
| Velocities hidden, one frame | 46.9 | −348.7 | −51.1 |
| Velocities hidden, four frames | 382.7 | −73.8 | −8.8 |
| Velocities hidden, the same frame four times | 45.1 | −333.6 | −39.1 |

Hiding the velocities breaks all three. Four frames bring back everything on Acrobot, most
of it on CartPole and little on LunarLander. The same frame four times brings back nothing,
so the gain comes from what the frames say about speed and not from a bigger input.

In my racing environment the effect is real but small. With one frame the agent scores 0.63.
Four frames give 0.70, speed given directly as an input gives 0.72, and a network with memory
gives 0.74. In a version of the environment where the car responds instantly, so that speed
tells the agent nothing, four frames add nothing (0.98 against 0.99).

In DeepRacer I could not measure it. Four frames gave 20% of a lap against 17%, well inside
the run-to-run spread, and feeding the same frame four times did no worse (25%). All of those
runs had the bug, and I never ran the bug fix together with four frames.

Three of my predictions here were wrong. I predicted two frames would be enough, and the gain
came gradually up to four. I predicted stacked frames would get back to within 5% of full
performance, and they did not on CartPole or LunarLander. And I predicted that agents which
cannot see speed crash at the first hard corner, so that moving the corner moves the crashes
by the same distance. They moved about half as far.

## What the mistake does to PPO in general

The DeepRacer result is one setting with five runs. To understand the bug itself I put it into
CartPole, Acrobot and LunarLander, with nothing hidden, and made it adjustable: a dial from 0
(the correct trainer) to 1 (the bug). I worked out on paper what PPO is optimising at each
setting, wrote down 25 predictions, tagged them, and then made 600 runs, 20 for each setting.

The bug hands the last step of an episode two things from the next episode. One is the value
of a fresh start. The other is the next episode's advantages, which the advantage calculation
carries back across the reset. Only the first does damage:

| | CartPole | Acrobot | LunarLander |
|---|---|---|---|
| Correct trainer | 500 | −78.0 | 219.9 |
| With the bug | 13 | −83.0 | 47.7 |
| Only the value of a fresh start | 16 | −82.6 | 50.3 |
| Only the carried-back advantages | 500 | −78.4 | 219.9 |

CartPole is steps balanced out of 500, and the other two are returns. Each number is over the
last 10% of training, averaged over the middle 10 of 20 runs. These are new runs on other
seeds, which is why LunarLander's correct-trainer score differs from the table above; it
varies a lot from run to run. In this table the bug is applied only where an episode really
ends, because that is where its two parts can be separated. Applied when an episode runs out
of time as well, as in my loop, it scores 13, −83.4 and 68.0.

On CartPole the bug is worse than doing nothing: an agent that picks actions at random lasts
about 22 steps.

How much of the bug it takes depends on the reward. CartPole pays 1 for every step. For a
reward like that the maths says the best policy stays the best at any setting below 1, and
at 1 every policy is worth exactly the same. That is what happened: at 0.99 it still learned
in 18 of 20 runs, and at 1 in none. LunarLander has no such edge and gets worse all the way
up.

| Dial | 0 | 0.5 | 0.9 | 0.99 | 1 |
|---|---|---|---|---|---|
| CartPole | 500 | 500 | 500 | 291 | 13 |
| LunarLander | 219.9 | 149.6 | 124.7 | 79.5 | 68.0 |

Of the 25 predictions, 23 held. The two that failed were both about LunarLander at the
in-between settings. I predicted episodes there would get shorter. At 0.9 they did not
change, and at 0.5 they got longer.

## How sure I am

I wrote my predictions and pass/fail rules down before the runs they apply to, and tagged
those commits so I could not adjust them afterwards (`prereg-v8` for the 605 runs,
`prereg-resets-v1` for the 600 on the bug). The tags are my own and sit in this repository.

The DeepRacer table is an observation, not a confirmed test. One of my rules was that the
original trainer had to stay stuck in at least 4 of 5 runs for the comparisons to count, and
only 2 did. I think the gap is too large and too consistent to be noise, and the small
environment and the benchmarks back it up, but that is its status. The small-environment
check of the bug was also planned after I had seen the DeepRacer result.

Five runs per DeepRacer setting is not many, and the runs varied about three times as much
as my widest guess beforehand.

The design of the 605 runs did not arrive in one go. It went through eight versions, and four
of those came after I had seen results from an earlier one. One earlier version was a full set
of 170 runs that I threw out because no agent in it ever crashed, which made it a poor test.
Those runs are still in the repository, marked void.

The benchmark runs show what the bug does to CartPole, Acrobot and LunarLander. They do not
show how much of the DeepRacer stall the bug explains, and DeepRacer has only been run with
the bug fully on or fully off.

The 34 steps and 13% above come from my first run, which is one run and is not part of the
605. Its log is in [`deepracer/sweeps/first-runs/`](deepracer/sweeps/first-runs/).

[The detailed write-up](docs/full-results.md) has the equations behind the bug, all seven
DeepRacer settings, every prediction with how it turned out, and the limits of each result.
The numbers are in [`results/summary.md`](results/summary.md) for the 605 runs and
[`results/resets/main.md`](results/resets/main.md) for the 600.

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
docs/                   the detailed write-up and a note on the simulator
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
