"""
Revision 8 benchmark gate (spec §5, §0.6): the FULL-observation arm must reach
the zoo score within 10%. The gate metric is the zoo's own `benchmark.md`
measure: the seed-mean, over 5 seeds at the zoo budget, of the final policy's
deterministic return over EVAL_EPISODES eval-only episodes (observation
statistics frozen at training values). The final-window training return is
recorded alongside, descriptively. Declared fallback: the zoo's
`normalize: true` (observation + reward normalisation); where the zoo recipe
already normalises (Acrobot) it is not applicable and is skipped. If the
gate still fails, the environment is dropped. Each run MERGES its
environments into results/benchmark_gate.json. Only the full arm trains
here. Masked arms are outcome runs and wait for prereg-v8.

    python deepracer/benchmarks/gate.py [--envs CartPole-v1 Acrobot-v1 LunarLander-v3]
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

from benchmarks.envs import ENV_SPECS, gate_threshold  # noqa: E402

SEEDS = tuple(range(5))
VARIANTS = ('zoo', 'rewnorm')
EVAL_EPISODES = 50
RAW = _ROOT / 'sweeps' / 'rev8' / 'bench_gate'
RESULTS = _REPO / 'results'


def _write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2)); os.replace(tmp, path)


def _provenance(env: str, variant: str, seed: int) -> dict:
    return json.loads(json.dumps(dict(env=env, arm='full', variant=variant, seed=seed,
                                      budget=ENV_SPECS[env]['zoo']['n_timesteps'],
                                      eval_episodes=EVAL_EPISODES,
                                      zoo=ENV_SPECS[env]['zoo'])))


def evaluate_env_gate(per_seed: list[float], threshold: float) -> dict:
    mean = sum(per_seed) / len(per_seed)
    return dict(mean=mean, threshold=threshold, passed=bool(mean >= threshold))


def _run(job):
    env, variant, seed, _ = job
    path = RAW / f'{env}__{variant}__seed{seed}.json'
    prov = _provenance(env, variant, seed)
    if path.exists():
        rec = json.loads(path.read_text())
        if rec.get('provenance') != prov:
            raise SystemExit(f'{path}: cached provenance differs from this run; refusing to reuse it')
        return rec
    import torch
    torch.set_num_threads(1)
    from benchmarks.train import final_window_mean_return, train_benchmark
    budget = prov['budget']
    r = train_benchmark(env, 'full', seed, total_timesteps=budget,
                        reward_normalize=True if variant == 'rewnorm' else None,
                        eval_episodes=EVAL_EPISODES)
    rec = dict(eval_return=sum(r.eval_returns) / len(r.eval_returns),
               final_window_return=final_window_mean_return(r, budget),
               episodes=len(r.episode_returns), provenance=prov)
    _write_json_atomic(path, rec)
    return rec


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--envs', nargs='+', default=list(ENV_SPECS))
    p.add_argument('--workers', type=int, default=5)
    p.add_argument('--serial', action='store_true', help='run in-process (tests)')
    a = p.parse_args(argv)
    gate_file = RESULTS / 'benchmark_gate.json'
    out = json.loads(gate_file.read_text()) if gate_file.exists() else {}
    for env in a.envs:
        tried, entry = [], None
        for variant in VARIANTS:
            if variant == 'rewnorm' and ENV_SPECS[env]['zoo']['normalize']:
                tried.append(dict(variant='rewnorm', skipped='not applicable: zoo recipe already normalises'))
                print(f'{env} [rewnorm]: skipped, the zoo recipe already normalises')
                continue
            jobs = [(env, variant, s, None) for s in SEEDS]
            if a.serial:
                recs = [_run(j) for j in jobs]
            else:
                with ProcessPoolExecutor(max_workers=a.workers) as pool:
                    recs = list(pool.map(_run, jobs))
            per_seed = [r['eval_return'] for r in recs]
            verdict = evaluate_env_gate(per_seed, gate_threshold(env))
            tried.append(dict(variant=variant, per_seed=per_seed,
                              per_seed_final_window=[r['final_window_return'] for r in recs], **verdict))
            print(f"{env} [{variant}]: mean {verdict['mean']:.2f} vs {verdict['threshold']:.2f} "
                  f"-> {'PASS' if verdict['passed'] else 'FAIL'}")
            if verdict['passed']:
                entry = dict(variant_used=variant, per_seed=per_seed, **verdict, dropped=False, tried=tried)
                break
        if entry is None:
            entry = dict(variant_used=None, per_seed=None, mean=None, threshold=gate_threshold(env),
                         passed=False, dropped=True, tried=tried)
        out[env] = entry
    _write_json_atomic(gate_file, out)
    return 0 if any(out[env]['passed'] for env in a.envs) else 1


if __name__ == '__main__':
    sys.exit(main())
