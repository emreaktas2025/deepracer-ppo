"""
A per-job copy of deepracer/configs, forced to a time trial on one world
(Revision 8, plan 1).

The simulator reads configs/ through a bind mount, so every job gets its own
copy, and nothing a job does can change another job's race. The committed
environment_params.yaml resolves to head_to_bot (3 bot cars), left over from
the fine-tuning runs, so the race-type fields are forced here rather than trusted.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
TIME_TRIAL = {'NUMBER_OF_BOT_CARS': '0', 'NUMBER_OF_OBSTACLES': '0',
              'IS_OBSTACLE_BOT_CAR': 'false'}


def _is_ancestor(ancestor: Path, path: Path) -> bool:
    """Check if ancestor is an ancestor of path."""
    try:
        path.relative_to(ancestor)
        return True
    except ValueError:
        return False


def prepare_configs(src: Path, dest: Path, world: str) -> Path:
    src = src.resolve()
    dest = dest.resolve()

    # Guard against dangerous deletions
    if dest == src:
        raise ValueError(f"dest must not equal src: {dest}")
    if dest == REPO or _is_ancestor(REPO, dest):
        raise ValueError(f"dest must not be inside the repository: dest={dest}, repo={REPO}")
    if _is_ancestor(dest, src):
        raise ValueError(f"dest must not be an ancestor of src: dest={dest}, src={src}")

    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns('__pycache__', '.*'))
    params_path = dest / 'environment_params.yaml'
    params = yaml.safe_load(params_path.read_text())
    params.update(TIME_TRIAL, WORLD_NAME=world)
    params_path.write_text(yaml.safe_dump(params, default_flow_style=False))
    return dest


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--src', default=str(REPO / 'deepracer' / 'configs'))
    p.add_argument('--dest', required=True)
    p.add_argument('--world', required=True)
    a = p.parse_args()
    print(prepare_configs(Path(a.src), Path(a.dest), a.world))
