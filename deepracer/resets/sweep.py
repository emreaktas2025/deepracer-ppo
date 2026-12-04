"""
The reset study's pilot runs. Exploratory: these are not part of the 605 registered runs.

Two questions, ten seeds per setting.

  Does a trained agent switch behaviour where the theory says it should?
      SprintOrCruise-R10   sprint pays 10; predicted switch at leak 0.816
      SprintOrCruise-R1    every step pays 1; predicted to cruise for every leak below 1

  Does the bug matter on standard benchmarks, with full observations?
      CartPole-v1, Acrobot-v1, LunarLander-v3 at leak 0 (correct) and leak 1 (the bug)

The leak applies at every episode end ('all'), as the bug did. The benchmark settings are the
published ones used for the registered runs, so a leak-0 run here repeats a registered run.

    python deepracer/resets/sweep.py [--dry-run] [--workers 8]

A run whose record already exists is skipped. Predictions and pass rules are in
analysis/reset_pilot.py and were committed before these runs were made.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from benchmarks.envs import ENV_SPECS  # noqa: E402
from resets.toy import toy_spec  # noqa: E402

RAW = _ROOT / 'sweeps' / 'resets' / 'pilot'
SEEDS = range(10)
EVAL_EPISODES = 20
BINS = 20
TOY_HORIZON = 200
TOY_STEPS = 200_000
LEAK_AT = 'all'

# environment -> (the leaks to run, the trainer spec, the time limit)
SETTINGS: dict[str, tuple] = {
    'SprintOrCruise-R10': ((0.0, 0.5, 0.7, 0.78, 0.86, 0.95, 1.0), toy_spec(10.0, TOY_HORIZON, TOY_STEPS), TOY_HORIZON),
    'SprintOrCruise-R1': ((0.0, 0.5, 0.9, 0.99, 1.0), toy_spec(1.0, TOY_HORIZON, TOY_STEPS), TOY_HORIZON),
    'CartPole-v1': ((0.0, 1.0), ENV_SPECS['CartPole-v1'], 500),
    'Acrobot-v1': ((0.0, 1.0), ENV_SPECS['Acrobot-v1'], 500),
    'LunarLander-v3': ((0.0, 1.0), ENV_SPECS['LunarLander-v3'], 1000),
}


def pilot_grid() -> list[dict]:
    return [dict(env=env, leak=leak, seed=seed)
            for env, (leaks, _, _) in SETTINGS.items() for leak in leaks for seed in SEEDS]


def record_name(job: dict) -> str:
    return f"{job['env']}__leak{job['leak']:.2f}__seed{job['seed']}.json"


def summarise(result, budget: int, horizon: int, bins: int = BINS) -> dict:
    """What is kept from one run: the endpoint used for the registered runs (mean return over
    the last 10% of training), and a learning curve in `bins` equal slices of the budget. Each
    slice holds the mean return, the mean length, and the share of episodes that ran to the
    time limit, over the episodes that ended in it (None where none did)."""
    from benchmarks.train import final_window_mean_return
    width = budget / bins
    curve = dict(step=[], ret=[], length=[], full_length=[])
    for b in range(bins):
        inside = [i for i, s in enumerate(result.episode_end_steps) if b * width < s <= (b + 1) * width]
        mean = (lambda xs: sum(xs) / len(xs)) if inside else (lambda xs: None)
        curve['step'].append(int(round((b + 1) * width)))
        curve['ret'].append(mean([result.episode_returns[i] for i in inside]))
        curve['length'].append(mean([result.episode_lengths[i] for i in inside]))
        curve['full_length'].append(mean([float(result.episode_lengths[i] >= horizon) for i in inside]))
    return dict(final_window_return=final_window_mean_return(result, budget),
                episodes=len(result.episode_returns), curve=curve)


def _run(job: dict) -> dict:
    path = RAW / record_name(job)
    _, spec, horizon = SETTINGS[job['env']]
    provenance = json.loads(json.dumps(dict(**job, leak_at=LEAK_AT, budget=spec['zoo']['n_timesteps'],
                                            eval_episodes=EVAL_EPISODES, horizon=horizon, zoo=spec['zoo'],
                                            env_id=spec['id'], env_kwargs=spec.get('kwargs', {}))))
    if path.exists():
        rec = json.loads(path.read_text())
        if rec.get('provenance') != provenance:
            raise SystemExit(f'{path}: saved settings differ; refusing to reuse it')
        return rec
    import torch
    torch.set_num_threads(1)
    from benchmarks.train import train_benchmark
    r = train_benchmark(job['env'], 'full', job['seed'], eval_episodes=EVAL_EPISODES,
                        reset_leak=job['leak'], leak_at=LEAK_AT, spec=spec)
    rec = dict(**summarise(r, provenance['budget'], horizon),
               eval_return=sum(r.eval_returns) / len(r.eval_returns), provenance=provenance)
    RAW.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.tmp'); tmp.write_text(json.dumps(rec, indent=1)); os.replace(tmp, path)
    return rec


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args(argv)
    grid = pilot_grid()
    if args.dry_run:
        todo = sum(not (RAW / record_name(job)).exists() for job in grid)
        print(f'{len(grid)} runs in the pilot, {todo} not yet made')
        return 0
    # longest runs first, so the pool is never left with one long run at the end
    grid.sort(key=lambda job: -SETTINGS[job['env']][1]['zoo']['n_timesteps'])
    with ProcessPoolExecutor(args.workers) as pool:
        for n, rec in enumerate(pool.map(_run, grid), 1):
            pv = rec['provenance']
            print(f"[{n}/{len(grid)}] {pv['env']} leak {pv['leak']:.2f} seed {pv['seed']}: "
                  f"final-window return {rec['final_window_return']:.1f}", flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
