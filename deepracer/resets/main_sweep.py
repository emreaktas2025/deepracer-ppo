"""
The reset study's main runs: 30 settings, 20 seeds each, 600 runs.

Four questions. Predictions and pass rules for each are in analysis/reset_main.py.

  How much leak does it take?        CartPole, Acrobot and LunarLander at leak 0, 0.5, 0.9,
                                     0.99 and 1, leaking at every episode end as the bug did.
  Does it need the time-outs?        The same three at leak 1, leaking at real endings only.
  Which part of the leak does it?    The same three at leak 1 with the value channel alone and
                                     with the trace channel alone (benchmarks.train.keep_channel).
  Does a penalty for falling undo    CartPole with three other rewards (resets/cartpole.py), at
  it on CartPole?                    leak 0 and at leak 1.

Seeds are 10 to 29. The pilot and the registered benchmark runs used 0 to 9, so no run here
was seen before its prediction was written. Benchmark settings are the published ones used for
the registered runs.

    python deepracer/resets/main_sweep.py [--dry-run] [--workers 8] [--shard I/N]

Training is refused until the tag `prereg-resets-v1` exists, HEAD descends from it, and none of
the files in FROZEN differs from it. A run whose record already exists is skipped.

`--shard I/N` runs every N-th job starting at the I-th, for a cluster job array
(pace/resets.sbatch). Each record says what made it (`made_on`). These runs are compared with
each other, not with the registered runs, so all of them have to come from one type of machine
and one set of library versions; analysis/reset_main.py refuses to score a mix. Away from the
Apple Silicon machine that made the registered runs, a leak-0 run of a registered seed does
not match its record digit for digit.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
REPO = _ROOT.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from benchmarks.envs import ENV_SPECS  # noqa: E402
from resets.cartpole import cartpole_spec  # noqa: E402
from resets.sweep import summarise  # noqa: E402

TAG = 'prereg-resets-v1'
FROZEN = (
    'analysis/reset_main.py', 'analysis/reset_theory.py', 'analysis/stats.py',
    'deepracer/resets/main_sweep.py', 'deepracer/resets/sweep.py', 'deepracer/resets/cartpole.py',
    'deepracer/benchmarks/train.py', 'deepracer/benchmarks/envs.py', 'deepracer/benchmarks/vec.py',
    'deepracer/benchmarks/policy.py', 'deepracer/src/ppo_core.py', 'deepracer/src/framestack.py',
    'requirements.txt',
)
RAW = _ROOT / 'sweeps' / 'resets' / 'main'
SEEDS = range(10, 30)
LEAKS = (0.0, 0.5, 0.9, 0.99, 1.0)
EVAL_EPISODES = 20
BINS = 20

# environment -> (trainer spec, time limit)
ENVS: dict[str, tuple] = {
    'CartPole-v1': (ENV_SPECS['CartPole-v1'], 500),
    'Acrobot-v1': (ENV_SPECS['Acrobot-v1'], 500),
    'LunarLander-v3': (ENV_SPECS['LunarLander-v3'], 1000),
    'CartPole-step0-fall1': (cartpole_spec(0.0, 1.0), 500),
    'CartPole-step1-fall1': (cartpole_spec(1.0, 1.0), 500),
    'CartPole-step1-fall10': (cartpole_spec(1.0, 10.0), 500),
}
BENCHMARKS = ('CartPole-v1', 'Acrobot-v1', 'LunarLander-v3')
VARIANTS = ('CartPole-step0-fall1', 'CartPole-step1-fall1', 'CartPole-step1-fall10')


def settings() -> list[dict]:
    out = [dict(env=env, leak=leak, leak_at='all', channel='both') for env in BENCHMARKS for leak in LEAKS]
    out += [dict(env=env, leak=1.0, leak_at='terminations', channel=channel)
            for env in BENCHMARKS for channel in ('both', 'value', 'trace')]
    out += [dict(env=env, leak=leak, leak_at='all', channel='both') for env in VARIANTS for leak in (0.0, 1.0)]
    return out


def grid() -> list[dict]:
    return [dict(**setting, seed=seed) for setting in settings() for seed in SEEDS]


def ordered() -> list[dict]:
    """The grid with the longest runs first, so a pool is never left with one long run at the end."""
    return sorted(grid(), key=lambda job: -ENVS[job['env']][0]['zoo']['n_timesteps'])


def shard(jobs: list, i: int, n: int) -> list:
    """Every n-th job starting at the i-th. Each setting's 20 seeds sit together in the grid, so
    with n below 20 every shard holds runs of every setting."""
    return jobs[i::n]


def made_on() -> dict:
    """The machine and library versions of this process."""
    import gymnasium
    import numpy
    import torch
    cpu = platform.processor()
    try:
        with open('/proc/cpuinfo') as f:
            cpu = next(line.split(':', 1)[1].strip() for line in f if line.startswith('model name'))
    except (OSError, StopIteration):
        pass
    return dict(system=platform.system(), machine=platform.machine(), cpu=cpu, python=platform.python_version(),
                torch=torch.__version__, numpy=numpy.__version__, gymnasium=gymnasium.__version__)


def record_name(job: dict) -> str:
    return f"{job['env']}__{job['leak_at']}-{job['channel']}__leak{job['leak']:.2f}__seed{job['seed']}.json"


def in_slices(series, bins: int = BINS) -> list:
    """A once-per-update series as `bins` equal slices of training: the mean of the values in
    each slice, None where there are none."""
    out = []
    for b in range(bins):
        inside = [x for x in series[b * len(series) // bins:(b + 1) * len(series) // bins] if x is not None]
        out.append(sum(inside) / len(inside) if inside else None)
    return out


def early_end_return(result, budget: int, horizon: int, bins: int = BINS) -> list:
    """Per slice of training, the mean return of the episodes that ended before the time limit
    (None where none did)."""
    out = []
    for b in range(bins):
        inside = [ret for ret, n, step in zip(result.episode_returns, result.episode_lengths, result.episode_end_steps)
                  if n < horizon and b * budget / bins < step <= (b + 1) * budget / bins]
        out.append(sum(inside) / len(inside) if inside else None)
    return out


def assert_frozen() -> None:
    def git(*args, **kw):
        return subprocess.run(['git', *args], cwd=REPO, capture_output=True, **kw)
    if git('rev-parse', '-q', '--verify', f'refs/tags/{TAG}').returncode != 0:
        raise SystemExit(f'refused: tag {TAG} does not exist. The predictions are frozen before any run.')
    if git('merge-base', '--is-ancestor', TAG, 'HEAD').returncode != 0:
        raise SystemExit(f'refused: HEAD does not descend from {TAG}.')
    missing = set(FROZEN) - set(git('ls-tree', '-r', '--name-only', TAG, '--', *FROZEN, text=True).stdout.split())
    if missing:
        raise SystemExit(f'refused: not in {TAG}: ' + ', '.join(sorted(missing)))
    changed = git('diff', '--name-only', TAG, '--', *FROZEN, text=True).stdout.split()
    if changed:
        raise SystemExit(f'refused: changed since {TAG}: ' + ', '.join(changed))


def _run(job: dict) -> dict:
    path = RAW / record_name(job)
    spec, horizon = ENVS[job['env']]
    budget = spec['zoo']['n_timesteps']
    provenance = json.loads(json.dumps(dict(**job, budget=budget, eval_episodes=EVAL_EPISODES, horizon=horizon,
                                            zoo=spec['zoo'], env_id=spec['id'], env_kwargs=spec.get('kwargs', {}))))
    if path.exists():
        rec = json.loads(path.read_text())
        if rec.get('provenance') != provenance:
            raise SystemExit(f'{path}: saved settings differ; refusing to reuse it')
        return rec
    import torch
    torch.set_num_threads(1)
    from benchmarks.train import train_benchmark
    r = train_benchmark(job['env'], 'full', job['seed'], eval_episodes=EVAL_EPISODES, reset_leak=job['leak'],
                        leak_at=job['leak_at'], channel=job['channel'], spec=spec)
    rec = summarise(r, budget, horizon, BINS)
    # the same window as the return endpoint: episodes that ended in the last 10% of training
    late = [n for n, step in zip(r.episode_lengths, r.episode_end_steps) if step >= (1.0 - 0.1) * budget]
    late = late or r.episode_lengths[-1:]
    rec['curve'].update(entropy=in_slices(r.entropy), start_value=in_slices(r.start_values),
                        end_value=in_slices(r.end_values),
                        early_end_return=early_end_return(r, budget, horizon))
    rec.update(final_window_length=sum(late) / len(late),
               eval_return=sum(r.eval_returns) / len(r.eval_returns), provenance=provenance, made_on=made_on())
    RAW.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.tmp'); tmp.write_text(json.dumps(rec, indent=1)); os.replace(tmp, path)
    return rec


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--shard', default='0/1', help='I/N: every N-th run starting at the I-th')
    args = p.parse_args(argv)
    try:
        i, n = (int(x) for x in args.shard.split('/'))
    except ValueError:
        p.error('--shard takes I/N, for example 3/8')
    if not 0 <= i < n:
        p.error('--shard I/N needs 0 <= I < N')
    jobs = shard(ordered(), i, n)
    if args.dry_run:
        todo = sum(not (RAW / record_name(job)).exists() for job in jobs)
        print(f'{len(jobs)} runs in {len(settings())} settings, {todo} not yet made')
        return 0
    assert_frozen()
    with ProcessPoolExecutor(args.workers) as pool:
        for n, rec in enumerate(pool.map(_run, jobs), 1):
            pv = rec['provenance']
            print(f"[{n}/{len(jobs)}] {pv['env']} {pv['leak_at']}-{pv['channel']} leak {pv['leak']:.2f} "
                  f"seed {pv['seed']}: final-window return {rec['final_window_return']:.1f}", flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
