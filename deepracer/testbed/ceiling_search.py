"""
Revision 8 ceiling search (spec §4.2): walks the declared grid in order and
adopts the first configuration that passes G1-G5. If none passes, it reports
BLOCKED. The grid is never extended.

    python deepracer/testbed/ceiling_search.py [--workers 4]
    python deepracer/testbed/ceiling_search.py --smoke --out /tmp/x   # tests

Resumable: each configuration's raw result is cached, and skipped when present.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent          # deepracer/
_REPO = _ROOT.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from testbed.gates import (SEARCH_GRID, T5_INERTIAS, config_id, evaluate_gates,  # noqa: E402
                           t5_predictions, v8_config)

EVAL_SEED_BASE = 900_000_000
N_EVAL = 1024
OPT_SEEDS = (0, 1)
GATE_JOBS = ('blind_k1', 'repeated_k4', 'ordered_k2', 'sighted_k1')
EXTRA_JOBS = ('shuffled_k4', 'ordered_k3', 'ordered_k4')


def _job(args):
    """One (class, inertia, optimiser seed) training and evaluation. Returns
    normalised ceilings (sampled and greedy) and R^2."""
    overrides, cls, inertia, opt_seed, n_eval, smoke = args
    import numpy as np
    import torch
    torch.set_num_threads(2)
    from testbed.ceiling import (SMOKE_OPTIMIZER, OptimizerConfig, evaluate_class_policy,
                                 speed_decoding_r2, train_class_policy)
    from testbed.reference import reference_distances
    cfg = v8_config(**overrides, inertia=inertia)
    opt = SMOKE_OPTIMIZER if smoke else OptimizerConfig()
    seeds = list(range(EVAL_SEED_BASE, EVAL_SEED_BASE + n_eval))
    ref = reference_distances(cfg, seeds)
    agent = train_class_policy(cfg, cls, opt, seed=opt_seed)
    out = {}
    for greedy in (False, True):
        d = evaluate_class_policy(cfg, cls, agent, seeds, greedy=greedy)
        out['greedy' if greedy else 'sampled'] = float(np.mean(d / ref))
    out['r2'] = speed_decoding_r2(cfg, cls, agent, seeds[: min(256, n_eval)])
    out['reference_mean'] = float(ref.mean())
    return (cls, inertia, opt_seed, out, asdict(opt))


def _ceilings(overrides, jobs, workers, n_eval, smoke):
    """jobs: list of (cls, inertia). Returns {(cls, inertia): best}, {(cls, inertia): r2 of best}, raw."""
    tasks = [(overrides, cls, inertia, s, n_eval, smoke) for cls, inertia in jobs for s in OPT_SEEDS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_job, tasks))
    best, r2, raw, ref_mean = {}, {}, [], {}
    for cls, inertia, s, out, opt in results:
        raw.append(dict(cls=cls, inertia=inertia, opt_seed=s, **out, optimizer=opt))
        value = max(out['sampled'], out['greedy'])
        key = (cls, inertia)
        if key not in best or value > best[key]:
            best[key], r2[key] = value, out['r2']
        ref_mean[inertia] = out['reference_mean']
    return best, r2, raw, ref_mean


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--out', default=None)
    a = p.parse_args(argv)
    out = Path(a.out) if a.out else _REPO / 'results'
    raw_dir = (out / 'raw') if a.out else _ROOT / 'sweeps' / 'rev8' / 'ceiling'
    raw_dir.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    grid = SEARCH_GRID[:1] if a.smoke else SEARCH_GRID
    n_eval = 32 if a.smoke else N_EVAL
    csv_path = out / 'ceiling_search.csv'
    fields = ['config_id', 'blind_k1', 'repeated_k4', 'ordered_k2', 'sighted_k1',
              'blind_k1_inertia0', 'r2_blind_k1', 'r2_repeated_k4', 'G1', 'G2', 'G3', 'G4', 'G5', 'passed']
    rows = []
    for overrides in grid:
        cid = config_id(overrides)
        path = raw_dir / f'{cid}.json'
        if path.exists():
            rec = json.loads(path.read_text())
        else:
            jobs = [(c, 0.96) for c in GATE_JOBS] + [('blind_k1', 0.0)]
            best, r2, raw, ref_mean = _ceilings(overrides, jobs, a.workers, n_eval, a.smoke)
            c = {cls: best[(cls, 0.96)] for cls in GATE_JOBS}
            c.update(blind_k1_inertia0=best[('blind_k1', 0.0)],
                     r2_blind_k1=r2[('blind_k1', 0.96)], r2_repeated_k4=r2[('repeated_k4', 0.96)])
            rec = dict(config_id=cid, overrides=overrides, ceilings=c,
                       r2={k[0]: v for k, v in r2.items() if k[1] == 0.96},
                       gates=evaluate_gates(c), reference_mean=ref_mean, raw=raw)
            path.write_text(json.dumps(rec, indent=2))
        rows.append({'config_id': cid, **rec['ceilings'], **rec['gates']})
        print(f"{cid}: {rec['gates']}")
        if rec['gates']['passed']:
            break
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    if not rows[-1]['passed']:
        (out / 'ceiling_gate_blocked.json').write_text(json.dumps({'evaluated': rows}, indent=2))
        print('BLOCKED: no configuration in the declared grid passes G1-G5 (spec §4.2). STOP.')
        return 1
    rec = json.loads((raw_dir / f"{rows[-1]['config_id']}.json").read_text())
    overrides = rec['overrides']
    extra = [(c, 0.96) for c in EXTRA_JOBS] + [(c, i) for i in T5_INERTIAS if i != 0.96
                                              for c in ('blind_k1', 'ordered_k4')]
    extra = [j for j in extra if j != ('blind_k1', 0.0)]
    best, r2, raw, _ = _ceilings(overrides, extra, a.workers, n_eval, a.smoke)
    ceilings = dict(rec['ceilings'], **{c: best[(c, 0.96)] for c in EXTRA_JOBS})
    t5 = {i: dict(blind_k1=(rec['ceilings']['blind_k1'] if i == 0.96 else
                            rec['ceilings']['blind_k1_inertia0'] if i == 0.0 else best[('blind_k1', i)]),
                  ordered_k4=best[('ordered_k4', i)]) for i in T5_INERTIAS}
    adopted = dict(overrides=overrides, ceilings=ceilings,
                   r2=dict(rec['r2'], **{k[0]: v for k, v in r2.items() if k[1] == 0.96}),
                   t5_ceilings={str(i): v for i, v in t5.items()},
                   t5_predictions={str(i): v for i, v in t5_predictions(t5).items()},
                   max_class_over_reference=max(ceilings[c] for c in GATE_JOBS + EXTRA_JOBS),
                   reference_check_ok=max(ceilings[c] for c in GATE_JOBS + EXTRA_JOBS) <= 1.02,
                   raw_extra=raw)
    (out / 'ceiling_gate_adopted.json').write_text(json.dumps(adopted, indent=2))
    print(f"ADOPTED {rows[-1]['config_id']}; max class/reference = {adopted['max_class_over_reference']:.3f}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
