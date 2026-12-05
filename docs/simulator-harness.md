# The DeepRacer simulator harness

The DeepRacer runs train against the AWS DeepRacer simulator through a gymnasium wrapper, a
container definition and a set of launch scripts. That harness is third-party and is not part
of this repository. Everything else is here, including the raw records of all 35 DeepRacer
runs.

## What works without it

- The small racing environment and the benchmarks: environments, training and every sweep.
- The whole analysis: `python -m analysis.all`, `python -m analysis.figures` and
  `python -m analysis.exploratory_dones` regenerate every table and figure from the committed
  run records, the DeepRacer ones included (`deepracer/sweeps/rev8/deepracer/`).
- The test suite. The encoder, frame stacking, the trainer's checkpoint and resume logic and
  the job scripts are tested against a stand-in environment, not the simulator.

## What needs it

Re-running a DeepRacer setting (`pace/run_cell.sh`, `pace/submit.sh`), the geometry probe
(`pace/run_geometry_probe.sh`), and the scripts that trained the first agents
(`train_time_trial.py`, `finetune_race_types.py`). Once a harness is in place,
`python deepracer/scripts/check_simulator.py` runs 50 random steps through the whole pipeline
as a quick check that it is wired up.

## What the code expects

A harness placed under `deepracer/` that provides:

| Path | Role |
|---|---|
| `packages/deepracer_gym/` | an importable package that registers the gymnasium environment `deepracer-v0` and talks to the simulator over ZMQ |
| `scripts/start_deepracer.sh`, `stop_deepracer.sh`, `restart_deepracer.sh` | start, stop and restart the simulator container; `start` takes `-C` (CPUs), `-M` (memory) and `-W` (world name) |
| `deepracer.def` (Apptainer) or `Dockerfile` (Docker) | the image definition built on the public base image `uzairakbar/deepracer:v0` |

Besides the root `requirements.txt`, the harness's client used these packages:
stable-baselines3 2.8.0, msgpack 1.1.0, msgpack_numpy 0.4.8, enlighten 1.14.1, moviepy 2.1.2,
scikit-image 0.25.2, seaborn 0.13.2 and standard-imghdr 3.13.0.

The observation the wrapper returns is a 64-beam LIDAR scan plus a stereo pair of 120 × 160
grayscale camera frames; `deepracer/src/transforms.py` states those shapes itself.

For concurrent jobs on one node, the launch scripts must honour the per-job identity that
`pace/jobenv.py` exports, so that two jobs never share a port, an instance name or a
configuration directory:

| Variable | Meaning |
|---|---|
| `DR_GYM_PORT`, `DR_GAZEBO_PORT`, `DR_ROS_PORT` | the three ports of this job's simulator |
| `DR_INSTANCE` | the container instance name |
| `DR_CONFIGS_DIR` | this job's read-only copy of `configs/`, written by `pace/prepare_configs.py` |
| `DR_SIF` | a prebuilt Apptainer image, so array tasks never build concurrently |

The runs in this repository were made with a harness modified to do exactly that; the
modifications are described in a build plan that is kept in the history:
`git show results-v8:docs/plans/2026-09-27-rev8-plan1-deepracer-pace.md`.

## Commit ids

This repository's history is a filtered copy of the original one: the same commits in the same
order, with the harness and a few unrelated files removed from every commit. Removing files
changes commit ids. The run manifests are raw records and keep the id they were written with;
`protocol/commit-map.tsv` maps each original id to its id here, and `analysis/all.py` uses it
when it checks that every run was launched after the pre-registration tag.
