"""
Revision 8 benchmark grid (spec §5): every non-dropped environment x 7 arms x
10 seeds, at the pinned zoo hyperparameters and the gate's variant. It
refuses to train until prereg-v8 exists (shared guard); --dry-run needs no
guard. It also refuses a gate file that is missing any environment. The
study endpoint is `final_window_return`; each record also carries the final
policy's deterministic `eval_return` (the gate's measure), descriptively.

    python deepracer/benchmarks/sweep.py [--dry-run] [--workers 8]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_REPO = _ROOT.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from benchmarks.envs import ARMS, ENV_SPECS  # noqa: E402
from testbed.sweep import assert_preregistered  # noqa: E402

SEEDS = tuple(range(10))
RAW = _ROOT / 'sweeps' / 'rev8' / 'bench'
RESULTS = _REPO / 'results'
EVAL_EPISODES = 50  # descriptive eval, the same measure the gate uses


def build_grid() -> list[tuple[str, str, int, str]]:
    gate = json.loads((RESULTS / 'benchmark_gate.json').read_text())
    missing = [env for env in ENV_SPECS if env not in gate]
    if missing:
        raise SystemExit(f'benchmark_gate.json has no gate verdict for {missing}; run the gate for them first')
    return [(env, arm, s, gate[env]['variant_used'])
            for env in ENV_SPECS if not gate[env]['dropped']
            for arm in ARMS for s in SEEDS]


def _provenance(env, arm, seed, variant) -> dict:
    return json.loads(json.dumps(dict(env=env, arm=arm, seed=seed, variant=variant,
                                      budget=ENV_SPECS[env]['zoo']['n_timesteps'],
                                      eval_episodes=EVAL_EPISODES,
                                      zoo=ENV_SPECS[env]['zoo'])))


def _run(job):
    env, arm, seed, variant = job
    path = RAW / f'{env}__{arm}__seed{seed}.json'
    prov = _provenance(env, arm, seed, variant)
    if path.exists():
        rec = json.loads(path.read_text())
        if rec.get('provenance') != prov:
            raise SystemExit(f'{path}: cached provenance differs; refusing to reuse it')
        return rec
    import torch
    torch.set_num_threads(1)
    from benchmarks.train import final_window_mean_return, train_benchmark
    r = train_benchmark(env, arm, seed, total_timesteps=prov['budget'],
                        reward_normalize=True if variant == 'rewnorm' else None,
                        eval_episodes=EVAL_EPISODES)
    rec = dict(final_window_return=final_window_mean_return(r, prov['budget']),
               eval_return=sum(r.eval_returns) / len(r.eval_returns),
               episodes=len(r.episode_returns), provenance=prov)
    RAW.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.tmp'); tmp.write_text(json.dumps(rec, indent=2)); os.replace(tmp, path)
    return rec


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args(argv)
    grid = build_grid()
    if a.dry_run:
        print(f'{len(grid)} runs across {len({g[0] for g in grid})} environments')
        return 0
    assert_preregistered()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for rec in pool.map(_run, grid):
            prov = rec['provenance']
            print(f"{prov['env']}/{prov['arm']} seed {prov['seed']}: {rec['final_window_return']:.2f}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
