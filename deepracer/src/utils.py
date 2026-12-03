"""Helpers shared by the DeepRacer trainer and the earlier curriculum scripts.

Three groups: run setup (seeding, device, building the environment), reading the
simulator's parameter file, and scoring a trained agent (evaluation, plots, a
recorded episode). Only the first two are needed by the study's trainer; the
third needs the simulator harness, see docs/simulator-harness.md.
"""
from __future__ import annotations

import json
import math
import os
import random
import subprocess
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml
from gymnasium.wrappers import FlattenObservation, RecordEpisodeStatistics, RecordVideo
from loguru import logger

ENVIRONMENT_NAME = 'deepracer-v0'
PARAMS_FILE = 'configs/environment_params.yaml'
RESTART_SCRIPT = './scripts/restart_deepracer.sh'

EVAL_TRACKS = ('reInvent2019_wide', 'reInvent2019_track', 'Vegas_track')
EVAL_EPISODES = 5
EPISODE_STEP_LIMIT = 1_000

# (number of obstacles, number of bot cars) -> race type
RACE_TYPES = {
    (0, 0): 'time_trial',
    (6, 0): 'obstacle_avoidance',
    (0, 3): 'head_to_bot',
}


# ------------------------------------------------------------------ run setup

def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and PyTorch."""
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.info(f'seed = {seed}')


def device() -> torch.device:
    """The best available device: CUDA, then Apple MPS, then the CPU."""
    if torch.cuda.is_available():
        name = 'cuda'
    elif torch.backends.mps.is_available():
        name = 'mps'
    else:
        name = 'cpu'
    logger.info(f'device = {name}')
    return torch.device(name)


def make_environment(environment_name: str = ENVIRONMENT_NAME, seed: int = 42, **kwargs):
    """Build the simulator environment with a flat observation vector and
    per-episode statistics in `info['episode']`."""
    try:
        import deepracer_gym  # noqa: F401  (registers 'deepracer-v0' with gymnasium)
    except ImportError as e:
        raise ImportError(
            'The DeepRacer simulator harness is not installed. It is third-party and not '
            'part of this repository; see docs/simulator-harness.md.') from e
    env = RecordEpisodeStatistics(FlattenObservation(gym.make(environment_name, **kwargs)))
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    return env


def lap_time(info: dict) -> float:
    """Seconds taken by a completed lap; NaN for an episode that did not finish one."""
    if info['reward_params']['progress'] < 100:
        return math.nan
    return float(np.mean(info['episode']['t']))


# ------------------------------------------------- the simulator's parameters

def _environment_params(path: str = PARAMS_FILE) -> dict:
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def get_world_name(environment_params_path: str = PARAMS_FILE) -> str:
    """The track the parameter file selects."""
    params = _environment_params(environment_params_path)
    if 'WORLD_NAME' not in params:
        raise ValueError(f'{environment_params_path} does not set WORLD_NAME')
    return params['WORLD_NAME']


def get_race_type(environment_params_path: str = PARAMS_FILE) -> str:
    """The race type implied by the obstacle and bot-car counts in the parameter file."""
    params = _environment_params(environment_params_path)
    counts = (int(params['NUMBER_OF_OBSTACLES']), int(params['NUMBER_OF_BOT_CARS']))
    if counts not in RACE_TYPES:
        raise ValueError(
            f'{environment_params_path}: {counts[0]} obstacles and {counts[1]} bot cars is not '
            f'one of the supported race types {sorted(RACE_TYPES.values())}')
    return RACE_TYPES[counts]


# ------------------------------------------------------ scoring a trained agent

def _restart_simulator(*flags: str) -> None:
    done = subprocess.run(['/bin/bash', RESTART_SCRIPT, *flags], capture_output=True, text=True)
    if done.returncode != 0:
        logger.error(f'simulator restart failed:\n{done.stderr}')


def _choose_action(agent, stacked_observation, action_space):
    action = agent.get_action(torch.as_tensor(stacked_observation, dtype=torch.float32)[None, :])
    if torch.is_tensor(action):
        action = action.detach().cpu().numpy()
    return int(np.asarray(action).item()) if isinstance(action_space, gym.spaces.Discrete) else action


def _play_episode(agent, env, step_limit: int = EPISODE_STEP_LIMIT) -> dict:
    """Run the agent for one episode and return the last step's `info`."""
    from src.transforms import FrameStack

    stack = FrameStack()
    observation = stack.reset(env.reset()[0])
    info: dict = {}
    for _ in range(step_limit):
        raw, _, terminated, truncated, info = env.step(
            _choose_action(agent, observation, env.action_space))
        observation = stack.step(raw)
        if terminated or truncated:
            break
    return info


def _results_file(directory: str, agent) -> Path:
    return Path(directory) / f'{get_race_type()}-{agent.name}.json'


def evaluate_track(agent, world_name: str, environment_name: str = ENVIRONMENT_NAME,
                   episodes: int = EVAL_EPISODES) -> dict:
    """Restart the simulator in evaluation mode on one track and run `episodes`
    episodes. Returns {'progress': [...], 'lap_time': [...]}, one entry per episode."""
    logger.info(f'evaluating {get_race_type()} on {world_name}')
    _restart_simulator('-E', 'true', '-W', world_name)
    agent.eval().to(torch.device('cpu'))
    env = make_environment(environment_name)
    scores: dict = {'progress': [], 'lap_time': []}
    try:
        for episode in range(episodes):
            info = _play_episode(agent, env)
            scores['progress'].append(info['reward_params']['progress'])
            scores['lap_time'].append(lap_time(info) if 'episode' in info else math.nan)
            logger.info(f"  episode {episode}: progress {scores['progress'][-1]:.1f}%, "
                        f"lap time {scores['lap_time'][-1]}")
    finally:
        env.close()
    return scores


def evaluate(agent, environment_name: str = ENVIRONMENT_NAME,
             directory: str = './evaluations') -> dict:
    """Evaluate on every track in EVAL_TRACKS. The results are written to
    `<directory>/<race type>-<agent name>.json` after each track, so an interrupted
    evaluation keeps what it finished. The simulator is restarted in its
    configured mode afterwards."""
    out = _results_file(directory, agent)
    out.parent.mkdir(parents=True, exist_ok=True)
    results: dict = {}
    for world_name in EVAL_TRACKS:
        results[world_name] = evaluate_track(agent, world_name, environment_name)
        out.write_text(json.dumps(results), encoding='utf-8')
    _restart_simulator()
    return results


def plot_metrics(data: dict, title: str, directory: str = './plots') -> Path:
    """One figure per evaluation: lap progress of every episode on each track,
    with the track mean, and the time of each completed lap. Saved as
    `<directory>/<title>.pdf`."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    tracks = list(data)
    fig, (ax_progress, ax_time) = plt.subplots(1, 2, figsize=(8.5, 3.6))
    for x, track in enumerate(tracks):
        progress = np.asarray(data[track]['progress'], dtype=float)
        laps = np.asarray([t for t in data[track]['lap_time'] if not math.isnan(t)], dtype=float)
        jitter = np.linspace(-0.12, 0.12, len(progress)) if len(progress) > 1 else np.zeros(1)
        ax_progress.scatter(x + jitter, progress, s=22, color='#2a78d6', zorder=3)
        if len(progress):
            ax_progress.hlines(progress.mean(), x - 0.25, x + 0.25, color='#0b0b0b', lw=1.5)
        ax_time.scatter(np.full(len(laps), x), laps, s=22, color='#2a78d6', zorder=3)
    ax_progress.set_ylim(0, 105)
    ax_progress.set_ylabel('lap completed (%)')
    ax_time.set_ylabel('time of completed laps (s)')
    for ax in (ax_progress, ax_time):
        ax.set_xticks(range(len(tracks)), tracks, rotation=20, ha='right')
        ax.set_xlim(-0.6, len(tracks) - 0.4)
        ax.grid(axis='y', lw=0.5, alpha=0.5)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(title)
    fig.tight_layout()
    out = Path(directory) / f'{title}.pdf'
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def demo(agent, environment_name: str = ENVIRONMENT_NAME, directory: str = './demos'):
    """Record one episode on the configured track. The video goes to
    `<directory>/<track>/`, so recordings of different tracks never overwrite
    each other. Returns the video's path, or None if none was written."""
    world_name, race_type = get_world_name(), get_race_type()
    folder = Path(directory) / world_name
    folder.mkdir(parents=True, exist_ok=True)
    prefix = f'{world_name}-{race_type}-{agent.name}'
    agent.eval().to(torch.device('cpu'))
    env = RecordVideo(make_environment(environment_name, render_mode='rgb_array'),
                      video_folder=str(folder), episode_trigger=lambda episode: True,
                      name_prefix=prefix)
    try:
        _play_episode(agent, env)
    finally:
        env.close()
    videos = sorted(folder.glob(f'{prefix}*.mp4'))
    if not videos:
        logger.warning(f'no video was written to {folder}')
        return None
    return videos[-1]
