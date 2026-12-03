"""
Revision 8 learnability gate (spec §4.3). PPO with the study's v2
hyperparameters (the train() defaults) trains the SIGHTED k=1 arm of the
adopted configuration at budgets 1M, 2M and 4M, in order, 5 seeds each. The
smallest budget whose seed-mean endpoint is >= 0.70 x the sighted ceiling
(the dominated ceiling of ceiling_gate_adopted.json, spec §0.6) becomes the
production budget. If 4M fails: STOP, BLOCKED -- the gate file then records
passed=false, budget=null and status 'BLOCKED', which every consumer refuses.
The gate file records the overrides it ran with and is written atomically.
It refuses an adopted file whose `ceiling_rule` is not the dominance rule
(gates.CEILING_RULE): such a file predates the rule and its ceilings are raw.

Only the sighted arm is trained here. No blind, stacked, repeated or
shuffled arm may train before prereg-v8.

Resumable: each (budget, seed)'s raw result is cached under
`RAW/<overrides_hash>/b<budget>_seed<seed>.json` (overrides_hash =
src.run_record.config_hash of the adopted overrides), so runs for a different
adopted configuration are never overwritten or read. The flat
`RAW/b<budget>_seed<seed>.json` files predate this layout and are left alone.
A cached record is reused only if its `provenance` (adopted overrides, base
config, budget, seed and train() hyperparameters; not the git commit, which
would invalidate the cache on every commit) matches this run's. A stale or
foreign cache entry (e.g. left over from a run against a since-changed
adopted configuration) is refused rather than silently reused, since
silently trusting it could mix a seed's result from the wrong configuration
into the mean (mirrors ceiling_search.py's provenance check, 65b456c).

    python deepracer/testbed/learnability_gate.py [--workers 5]
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_REPO = _ROOT.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from testbed.gates import BASE_V8, CEILING_RULE  # noqa: E402

BUDGETS = (1_000_000, 2_000_000, 4_000_000)
SEEDS = tuple(range(5))
FRACTION_OF_CEILING = 0.70
RAW = _ROOT / 'sweeps' / 'rev8' / 'learnability'
RESULTS = _REPO / 'results'


def raw_path(overrides: dict, budget: int, seed: int) -> Path:
    from src.run_record import config_hash
    return RAW / config_hash(overrides) / f'b{budget}_seed{seed}.json'


def _train_hparams() -> dict:
    """train()'s hyperparameter defaults -- the study's v2 PPO settings this
    gate runs with (log_dir is output plumbing, not a hyperparameter)."""
    from testbed.train import train
    return {k: p.default for k, p in inspect.signature(train).parameters.items()
            if p.default is not inspect.Parameter.empty and k != 'log_dir'}


def _provenance(overrides: dict, budget: int, seed: int) -> dict:
    """What a raw cache entry must match to be trusted: the adopted
    overrides (JSON round-tripped so tuple-vs-list never causes a false
    mismatch against a record loaded back from disk), the base config,
    budget, seed and train() hyperparameters."""
    return dict(overrides=json.loads(json.dumps(overrides)),
                base_v8=json.loads(json.dumps(BASE_V8)), budget=budget, seed=seed,
                train_hparams=json.loads(json.dumps(_train_hparams())))


def _provenance_diff(cached: dict, current: dict) -> list[str]:
    keys = sorted(set(cached) | set(current))
    return [k for k in keys if cached.get(k) != current.get(k)]


def _run(args):
    overrides, budget, seed = args
    provenance = _provenance(overrides, budget, seed)
    path = raw_path(overrides, budget, seed)
    if path.exists():
        rec = json.loads(path.read_text())
        cached_prov = rec.get('provenance')
        if cached_prov != provenance:
            diff = _provenance_diff(cached_prov or {}, provenance)
            raise SystemExit(
                f"Cached raw file '{path}' has provenance that does not match this run "
                f"(differing keys: {diff}); refusing to reuse or overwrite it. Delete it "
                f"manually if this cache entry is no longer needed."
            )
        return rec
    import torch
    torch.set_num_threads(1)
    from testbed.endpoint import final_window_normalized_distance
    from testbed.gates import v8_config
    from testbed.train import train
    cfg = v8_config(**overrides, include_velocity=True, num_frames=1)
    t0 = time.time()
    result = train(cfg=cfg, total_timesteps=budget, seed=seed)
    rec = dict(budget=budget, seed=seed, overrides=overrides,
               endpoint=final_window_normalized_distance(result, cfg, budget),
               episodes=len(result.episode_lengths), wall_clock_seconds=time.time() - t0,
               provenance=provenance)
    _write_json_atomic(path, rec)
    return rec


def _write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def _run_all(args: list, workers: int) -> list[dict]:
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_run, args))


def main(argv=None) -> int:
    from src.run_record import config_hash
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=5)
    a = p.parse_args(argv)
    adopted_path = RESULTS / 'ceiling_gate_adopted.json'
    if not adopted_path.exists():
        raise SystemExit(f'learnability gate refused: {adopted_path} is missing (the ceiling '
                         'search did not adopt a configuration).')
    adopted = json.loads(adopted_path.read_text())
    if adopted.get('ceiling_rule') != CEILING_RULE:
        raise SystemExit(f'learnability gate refused: {adopted_path} records ceiling_rule '
                         f"{adopted.get('ceiling_rule')!r}, not {CEILING_RULE!r}; its sighted "
                         'ceiling is not the dominated one (spec §0.6). Re-run the ceiling search.')
    overrides = adopted['overrides']
    provenance = dict(overrides=overrides, overrides_hash=config_hash(overrides))
    ceiling = (adopted.get('ceilings') or {}).get('sighted_k1')
    if ceiling is None:
        raise SystemExit(f'learnability gate refused: {adopted_path} records no ceilings.sighted_k1 '
                         '(the dominated sighted ceiling the 0.70 threshold is taken from).')
    threshold = FRACTION_OF_CEILING * ceiling
    tried = []
    for budget in BUDGETS:
        recs = _run_all([(overrides, budget, s) for s in SEEDS], a.workers)
        per_seed = [r['endpoint'] for r in recs]
        mean = sum(per_seed) / len(per_seed)
        tried.append(dict(budget=budget, per_seed=per_seed, mean=mean))
        print(f'budget {budget:,}: mean endpoint {mean:.3f} (threshold {threshold:.3f})')
        if mean >= threshold:
            out = dict(status='PASSED', budget=budget, per_seed=per_seed, mean=mean, ceiling=ceiling,
                       threshold=threshold, passed=True, tried=tried, **provenance)
            _write_json_atomic(RESULTS / 'learnability_gate.json', out)
            return 0
    out = dict(status='BLOCKED', budget=None, ceiling=ceiling, threshold=threshold, passed=False,
               tried=tried, **provenance)
    _write_json_atomic(RESULTS / 'learnability_gate.json', out)
    print('BLOCKED: sighted PPO did not reach 0.70 x ceiling by 4M steps (spec §4.3). STOP.')
    return 1


if __name__ == '__main__':
    sys.exit(main())
