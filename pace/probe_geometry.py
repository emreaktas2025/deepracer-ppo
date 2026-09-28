"""
Scripted DeepRacer episodes that record the car's pose every step, for the
geometry measurement (Revision 8 spec §6). Run inside a live simulator
session (pace/run_geometry_probe.sh). For each speed tier it drives the
largest left-steer action and the straight action, 3 episodes each, until
off-track or MAX_STEPS.

    python ../pace/probe_geometry.py --out geometry.csv [--max-steps 200]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path[:0] = [os.getcwd(), 'packages']
from src.utils import make_environment   # noqa: E402

COLS = ['action', 'speed_cmd', 'steer_cmd', 'rep', 't', 'x', 'y', 'heading',
        'speed', 'steps', 'progress', 'is_offtrack']


def probe_actions(agent_params: Path) -> list[tuple[int, float, float]]:
    space = json.loads(agent_params.read_text())['action_space']
    chosen = []
    for speed in sorted({a['speed'] for a in space}):
        tier = [(i, a) for i, a in enumerate(space) if a['speed'] == speed]
        left = max(tier, key=lambda ia: ia[1]['steering_angle'])
        straight = min(tier, key=lambda ia: abs(ia[1]['steering_angle']))
        for i, a in (left, straight):
            chosen.append((i, float(a['speed']), float(a['steering_angle'])))
    return chosen


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--max-steps', type=int, default=200)
    p.add_argument('--reps', type=int, default=3)
    a = p.parse_args()
    kwargs = {'port': int(os.environ['DR_GYM_PORT'])} if os.environ.get('DR_GYM_PORT') else {}
    env = make_environment('deepracer-v0', **kwargs)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for action, speed, steer in probe_actions(Path('configs/agent_params.json')):
            for rep in range(a.reps):
                env.reset()
                for t in range(a.max_steps):
                    _, _, term, trunc, info = env.step(action)
                    rp = info['reward_params']
                    w.writerow(dict(action=action, speed_cmd=speed, steer_cmd=steer, rep=rep,
                                    t=t, x=rp['x'], y=rp['y'], heading=rp['heading'],
                                    speed=rp['speed'], steps=rp['steps'],
                                    progress=rp['progress'], is_offtrack=rp['is_offtrack']))
                    if term or trunc:
                        break
                f.flush()
    env.close()


if __name__ == '__main__':
    main()
