"""Array index -> (cell, seed) for the Revision 8 DeepRacer runs (spec §6)."""
from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
FIELDS = ('index', 'cell', 'seed', 'reward', 'num_frames', 'stack_mode',
          'fix_dones', 'budget', 'world')


def build_manifest(path: str | Path = HERE / 'cells.yaml') -> list[dict]:
    spec = yaml.safe_load(Path(path).read_text())
    rows = []
    for cell, cfg in spec['cells'].items():           # yaml order = run order
        for seed in spec['seeds']:
            rows.append(dict(index=len(rows), cell=cell, seed=seed,
                             reward=cfg['reward'], num_frames=cfg['num_frames'],
                             stack_mode=cfg['stack_mode'], fix_dones=cfg['fix_dones'],
                             budget=spec['budget'], world=spec['world']))
    return rows


def _csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=FIELDS, lineterminator='\n')
    w.writeheader(); w.writerows(rows)
    return buf.getvalue()


def _exports(r: dict) -> str:
    return (f"export CELL={r['cell']} SEED={r['seed']} REWARD={r['reward']} "
            f"NUM_FRAMES={r['num_frames']} STACK_MODE={r['stack_mode']} "
            f"FIX_DONES={str(r['fix_dones']).lower()} BUDGET={r['budget']} WORLD={r['world']}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--index', type=int)
    g.add_argument('--write')
    g.add_argument('--print-csv', action='store_true')
    a = p.parse_args()
    rows = build_manifest()
    if a.index is not None:
        print(_exports(rows[a.index]))
    elif a.write:
        Path(a.write).write_text(_csv(rows))
    else:
        sys.stdout.write(_csv(rows))
