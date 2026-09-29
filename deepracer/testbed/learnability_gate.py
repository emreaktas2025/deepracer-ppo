"""
Revision 8 learnability gate (spec §4.3). PPO with the study's v2
hyperparameters (the train() defaults) trains the SIGHTED k=1 arm of the
adopted configuration at budgets 1M, 2M and 4M, in order, 5 seeds each. The
smallest budget whose seed-mean endpoint is >= 0.70 x the sighted ceiling
becomes the production budget. If 4M fails: STOP, BLOCKED.

Only the sighted arm is trained here. No blind, stacked, repeated or
shuffled arm may train before prereg-v8.

Resumable: each (budget, seed)'s raw result is cached under `RAW`, and
skipped when present -- but only if the cached record's `provenance`
(adopted overrides/base config/budget/seed) matches this run's. A stale or
foreign cache entry (e.g. left over from a run against a since-changed
adopted configuration) is refused rather than silently reused, since
silently trusting it could mix a seed's result from the wrong configuration
into the mean (mirrors ceiling_search.py's provenance check, fd7e8dd).

    python deepracer/testbed/learnability_gate.py [--workers 5]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_REPO = _ROOT.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from testbed.gates import BASE_V8  # noqa: E402

BUDGETS = (1_000_000, 2_000_000, 4_000_000)
SEEDS = tuple(range(5))
FRACTION_OF_CEILING = 0.70
RAW = _ROOT / 'sweeps' / 'rev8' / 'learnability'


def _provenance(overrides: dict, budget: int, seed: int) -> dict:
    """What a raw cache entry must match to be trusted: the adopted
    overrides (JSON round-tripped so tuple-vs-list never causes a false
    mismatch against a record loaded back from disk), the base config,
    budget and seed."""
    return dict(overrides=json.loads(json.dumps(overrides)),
                base_v8=json.loads(json.dumps(BASE_V8)), budget=budget, seed=seed)


def _provenance_diff(cached: dict, current: dict) -> list[str]:
    keys = sorted(set(cached) | set(current))
    return [k for k in keys if cached.get(k) != current.get(k)]


def _run(args):
    overrides, budget, seed = args
    provenance = _provenance(overrides, budget, seed)
    path = RAW / f'b{budget}_seed{seed}.json'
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
    RAW.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.tmp'); tmp.write_text(json.dumps(rec, indent=2)); tmp.rename(path)
    return rec


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=5)
    a = p.parse_args(argv)
    adopted = json.loads((_REPO / 'results' / 'ceiling_gate_adopted.json').read_text())
    ceiling = adopted['ceilings']['sighted_k1']
    threshold = FRACTION_OF_CEILING * ceiling
    tried = []
    for budget in BUDGETS:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            recs = list(pool.map(_run, [(adopted['overrides'], budget, s) for s in SEEDS]))
        per_seed = [r['endpoint'] for r in recs]
        mean = sum(per_seed) / len(per_seed)
        tried.append(dict(budget=budget, per_seed=per_seed, mean=mean))
        print(f'budget {budget:,}: mean endpoint {mean:.3f} (threshold {threshold:.3f})')
        if mean >= threshold:
            out = dict(budget=budget, per_seed=per_seed, mean=mean, ceiling=ceiling,
                       threshold=threshold, passed=True, tried=tried)
            (_REPO / 'results' / 'learnability_gate.json').write_text(json.dumps(out, indent=2))
            return 0
    out = dict(budget=None, ceiling=ceiling, threshold=threshold, passed=False, tried=tried)
    (_REPO / 'results' / 'learnability_gate.json').write_text(json.dumps(out, indent=2))
    print('BLOCKED: sighted PPO did not reach 0.70 x ceiling by 4M steps (spec §4.3). STOP.')
    return 1


if __name__ == '__main__':
    sys.exit(main())
