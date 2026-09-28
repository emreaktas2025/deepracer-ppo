"""
Regenerates testbed_legacy_golden.npz from the CURRENT testbed.

Run once, before Revision 8 changes testbed/env.py. The committed .npz then
pins Revision 1-7 behaviour: every new TestbedConfig field must default to a
value that reproduces these trajectories bit for bit.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / 'deepracer') not in sys.path:
    sys.path.insert(0, str(ROOT / 'deepracer'))

from testbed.env import RacingTestbedEnv, TestbedConfig  # noqa: E402

CONFIGS: dict[str, dict] = {
    'default': {},
    'k4': {'num_frames': 4},
    'sighted': {'include_velocity': True},
    'shuffled': {'num_frames': 4, 'shuffle_frames': True},
    'ratio': {'reward': 'ratio'},
    'inertia0': {'inertia': 0.0, 'max_episode_steps': 500},
}
N_STEPS = 600
OUT = Path(__file__).with_name('testbed_legacy_golden.npz')


def rollout(kw: dict, seed: int = 0) -> dict[str, np.ndarray]:
    env = RacingTestbedEnv(TestbedConfig(**kw))
    obs, _ = env.reset(seed=seed)
    actions = np.random.default_rng(seed + 100).integers(0, 3, size=N_STEPS)
    observations, rewards, terminated, truncated, episodes = [obs], [], [], [], []
    for a in actions:
        obs, r, te, tr, info = env.step(int(a))
        rewards.append(r); terminated.append(te); truncated.append(tr)
        if te or tr:
            e = info['episode']
            episodes.append([e['l'], e['r'], float(e['finished']), e['position']])
            obs, _ = env.reset()
        observations.append(obs)
    return {
        'obs': np.array(observations),
        'reward': np.array(rewards, dtype=float),
        'terminated': np.array(terminated),
        'truncated': np.array(truncated),
        'episodes': np.array(episodes, dtype=float).reshape(-1, 4),
    }


if __name__ == '__main__':
    out = {}
    for name, kw in CONFIGS.items():
        for key, value in rollout(kw).items():
            out[f'{name}__{key}'] = value
    np.savez(OUT, **out)
    print(f'wrote {OUT}')
