"""
Regenerates testbed_dones_flag_golden.npz from the CURRENT testbed trainer.

Run once, before `archived_dones_bug` is added to testbed/train.py::train.
The committed .npz then pins the trainer's behaviour with the flag off: every
GAE input (rewards, values, dones, last value, last done) and output
(advantages) of every update, and every per-episode record, must stay bit for
bit what the trainer produced before the flag existed.

Two small Revision 8 random-track configurations with cap_mode='timeout':
'capped' (sighted, 40-step cap: every episode is a time-out, the bootstrapped
case, and one reset lands on a rollout edge) and 'mixed' (blind, inertia 0.5,
100-step cap: crashes and time-outs in the same rollouts).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / 'deepracer') not in sys.path:
    sys.path.insert(0, str(ROOT / 'deepracer'))

import torch  # noqa: E402

import testbed.train as train_mod  # noqa: E402
from testbed.env import TestbedConfig, required_length  # noqa: E402

OUT = Path(__file__).with_name('testbed_dones_flag_golden.npz')
TOTAL, NUM_STEPS, MINIBATCH, SEED = 1024, 128, 64, 0
GAE_KEYS = ('rewards', 'values', 'dones', 'last_value', 'last_done', 'advantages')
EPISODE_KEYS = ('episode_lengths', 'episode_returns', 'episode_end_steps', 'episode_terminated',
                'episode_finished', 'episode_end_positions', 'episode_distances', 'episode_track_seeds')


CONFIGS: dict[str, dict] = {
    'capped': dict(max_episode_steps=40, include_velocity=True),
    'mixed': dict(max_episode_steps=100, inertia=0.5, limit_range=(0.55, 1.15), reward_scale=0.01),
}


def config(name: str) -> TestbedConfig:
    base = dict(random_track=True, texture_period=4.0, ray_scale=0.1, reward='delta',
                cap_mode='timeout', num_rays=12)
    base.update(CONFIGS[name])
    base['length'] = required_length(base['max_episode_steps'], base['num_rays'])
    return TestbedConfig(**base)


def capture(name: str, monkeypatch=None, **train_kwargs) -> dict[str, np.ndarray]:
    """Train once and return every compute_gae call's inputs/outputs (stacked
    per update) plus the per-episode lists. `train_kwargs` are passed to
    train() unchanged (e.g. archived_dones_bug=False)."""
    calls: list[dict] = []
    real = train_mod.compute_gae

    def spy(rewards, values, dones, last_value, last_done, gamma, gae_lambda):
        adv, ret = real(rewards=rewards, values=values, dones=dones, last_value=last_value,
                        last_done=last_done, gamma=gamma, gae_lambda=gae_lambda)
        calls.append(dict(rewards=rewards.clone(), values=values.clone(), dones=dones.clone(),
                          last_value=last_value.clone().reshape(()), last_done=last_done.clone().reshape(()),
                          advantages=adv.clone()))
        return adv, ret

    if monkeypatch is not None:
        monkeypatch.setattr(train_mod, 'compute_gae', spy)
    else:
        train_mod.compute_gae = spy
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        r = train_mod.train(config(name), total_timesteps=TOTAL, seed=SEED, num_steps=NUM_STEPS,
                            minibatch_size=MINIBATCH, **train_kwargs)
    finally:
        torch.set_num_threads(threads)
        if monkeypatch is None:
            train_mod.compute_gae = real
    out = {k: np.stack([c[k].numpy() for c in calls]) for k in GAE_KEYS}
    for k in EPISODE_KEYS:
        out[k] = np.asarray(getattr(r, k))
    out['global_steps'] = np.asarray(r.global_steps)
    return out


if __name__ == '__main__':
    np.savez(OUT, **{f'{name}__{k}': v for name in CONFIGS for k, v in capture(name).items()})
    print(f'wrote {OUT}')
