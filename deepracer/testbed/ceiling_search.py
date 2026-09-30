"""
Revision 8 ceiling search (spec §4.2): walks the declared grid in order and
adopts the first configuration that passes G1-G5. If none passes, it reports
BLOCKED. The grid is never extended.

    python deepracer/testbed/ceiling_search.py [--workers 5]
    python deepracer/testbed/ceiling_search.py --smoke --out /tmp/x   # tests

Resumable: each configuration's raw result is cached, and skipped when
present -- but only if the cached record's `provenance` (smoke/n_eval/optimiser
settings/BASE_V8/thresholds) matches this run's. A stale or foreign cache
entry (e.g. a `--smoke` run's 16k-step, 32-track record sitting under the
real `sweeps/rev8/ceiling/` directory) is refused rather than silently
reused or overwritten, since silently trusting it could make the real search
skip a configuration it never actually evaluated at full budget.

Nested-observation dominance (spec §0.6, final-review ruling I2): the
decision is made on dominated ceilings (gates.dominated_ceilings), re-evaluated
from the start of the declared order on every run. Raw per-configuration
records and their cache are unchanged by the rule: a raw record is what the
optimiser found at that configuration, and the dominated value is derived
from the raw records of the configurations evaluated so far. The CSV carries
raw and dominated columns for every gate ceiling; the verdict file records
the rule and both sets of ceilings.

The extra phase (shuffled_k4, ordered_k3/k4 and the T5 inertia ceilings) runs
at the adopted configuration and at every evaluated smaller-ray sibling of it
(same sigma and spacing), so dominance covers those ceilings too. A rays-52
adoption has no sibling. Extra-phase records are cached under `extras/` next
to the gate records, with the same provenance check.

All outputs (raw records, the CSV, and the BLOCKED/ADOPTED verdict) are
written atomically (temp file + `os.replace`) so a crash mid-write never
leaves a half-written file behind, and writing one verdict file removes the
other so a stale BLOCKED never survives next to a fresh ADOPTED or vice versa.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent          # deepracer/
_REPO = _ROOT.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from testbed.gates import (BASE_V8, CEILING_RULE, SEARCH_GRID, T5_INERTIAS, THRESHOLDS,  # noqa: E402
                           config_id, dominated_ceilings, evaluate_gates, t5_predictions,
                           v8_config)

EVAL_SEED_BASE = 900_000_000
N_EVAL = 1024
OPT_SEEDS = (0, 1)
GATE_JOBS = ('blind_k1', 'repeated_k4', 'ordered_k2', 'sighted_k1')
EXTRA_JOBS = ('shuffled_k4', 'ordered_k3', 'ordered_k4')
GATE_CEILINGS = GATE_JOBS + ('blind_k1_inertia0',)
# The extra phase: extra classes at 0.96 plus the T5 inertia ceilings not
# already among the gate ceilings (blind at 0.96 and at 0 are).
EXTRA_PHASE_JOBS = tuple([(c, 0.96) for c in EXTRA_JOBS]
                         + [(c, i) for i in T5_INERTIAS if i != 0.96 for c in ('blind_k1', 'ordered_k4')
                            if (c, i) != ('blind_k1', 0.0)])
R2_FIELDS = ('r2_blind_k1', 'r2_repeated_k4')
CSV_FIELDS = (['config_id'] + [f'{c}_{kind}' for c in GATE_CEILINGS for kind in ('raw', 'dominated')]
              + list(R2_FIELDS) + ['G1', 'G2', 'G3', 'G4', 'G5', 'passed', 'passed_raw'])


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


def _provenance(smoke: bool, n_eval: int, opt) -> dict:
    """What a raw cache entry must match to be trusted: the run mode, eval
    budget, optimiser seeds/hyperparameters, base config and thresholds.
    `base_v8` round-trips through JSON so tuple-vs-list never causes a false
    mismatch against a record loaded back from disk."""
    return dict(smoke=smoke, n_eval=n_eval, opt_seeds=list(OPT_SEEDS), optimizer=asdict(opt),
                base_v8=json.loads(json.dumps(BASE_V8)), thresholds=THRESHOLDS)


def _provenance_diff(cached: dict, current: dict) -> list[str]:
    keys = sorted(set(cached) | set(current))
    return [k for k in keys if cached.get(k) != current.get(k)]


def _write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def _write_csv_atomic(path: Path, fields: list[str], rows: list[dict]) -> None:
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)


def _write_outcome(out: Path, kind: str, obj: dict) -> None:
    """kind is 'adopted' or 'blocked'. Removes the other verdict file first
    (atomically writing this one still leaves the stale sibling behind
    otherwise), so at most one of the two ever exists in `out`."""
    other = 'blocked' if kind == 'adopted' else 'adopted'
    (out / f'ceiling_gate_{other}.json').unlink(missing_ok=True)
    _write_json_atomic(out / f'ceiling_gate_{kind}.json', obj)


def _reference_check(ceilings: dict, t5: dict) -> tuple[float, bool, dict]:
    """The 2%-over-reference check (spec §4.2 item 1), covering every class
    ceiling computed for the adopted configuration: the gate classes and
    extras at inertia 0.96, blind at inertia 0 (both as a gate ceiling and as
    a T5 ceiling), and the T5 ceilings at inertia 0.75."""
    at_096 = [ceilings[c] for c in GATE_JOBS + EXTRA_JOBS]
    at_000 = [t5[0.0]['blind_k1'], t5[0.0]['ordered_k4']]
    at_075 = [t5[0.75]['blind_k1'], t5[0.75]['ordered_k4']]
    by_inertia = {'0.0': max(at_000), '0.75': max(at_075), '0.96': max(at_096)}
    overall = max(at_096 + at_000 + at_075 + [ceilings['blind_k1_inertia0']])
    return overall, overall <= 1.02, by_inertia


def _t5_key(inertia: float, cls: str) -> str:
    return f't5_inertia{inertia:g}_{cls}'


def _t5_from(c: dict) -> dict:
    """T5 ceilings by inertia from one flat ceiling dict: inertia 0.96 is the
    gate/extra ceiling, blind at inertia 0 is the G5 ceiling, the rest carry
    their `_t5_key`."""
    def get(i, cls):
        if i == 0.96:
            return c[cls]
        if (cls, i) == ('blind_k1', 0.0):
            return c['blind_k1_inertia0']
        return c[_t5_key(i, cls)]
    return {i: dict(blind_k1=get(i, 'blind_k1'), ordered_k4=get(i, 'ordered_k4')) for i in T5_INERTIAS}


def search_rows(records: list[dict]) -> list[dict]:
    """One CSV row per evaluated record, in search order: raw and dominated
    values for every gate ceiling, the (never dominated) R^2 values, the gates
    on the dominated ceilings, and `passed_raw` for audit."""
    dominated = dominated_ceilings([(r['overrides'], r['ceilings']) for r in records])
    rows = []
    for rec, dom in zip(records, dominated):
        row = {'config_id': rec['config_id']}
        for cls in GATE_CEILINGS:
            row[f'{cls}_raw'] = rec['ceilings'][cls]
            row[f'{cls}_dominated'] = dom[cls]
        row.update({k: rec['ceilings'][k] for k in R2_FIELDS})
        row.update(evaluate_gates(dom))
        row['passed_raw'] = evaluate_gates(rec['ceilings'])['passed']
        rows.append(row)
    return rows


def _evaluate_config(overrides, raw_dir, provenance, workers, n_eval, smoke) -> dict:
    """The raw gate-class record for one configuration: reused from the cache
    when its provenance matches, computed and cached when absent."""
    cid = config_id(overrides)
    path = raw_dir / f'{cid}.json'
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
    jobs = [(c, 0.96) for c in GATE_JOBS] + [('blind_k1', 0.0)]
    best, r2, raw, ref_mean = _ceilings(overrides, jobs, workers, n_eval, smoke)
    c = {cls: best[(cls, 0.96)] for cls in GATE_JOBS}
    c.update(blind_k1_inertia0=best[('blind_k1', 0.0)],
             r2_blind_k1=r2[('blind_k1', 0.96)], r2_repeated_k4=r2[('repeated_k4', 0.96)])
    # `gates` here are on this configuration's RAW ceilings (the cache format
    # predates the dominance rule); the search decides on dominated ones.
    rec = dict(config_id=cid, overrides=overrides, ceilings=c,
               r2={k[0]: v for k, v in r2.items() if k[1] == 0.96},
               gates=evaluate_gates(c), reference_mean=ref_mean, raw=raw,
               provenance=provenance)
    _write_json_atomic(path, rec)
    return rec


def extra_configs(records: list[dict]) -> list[dict]:
    """The records the extra phase runs at: every evaluated smaller-ray
    sibling of the adopted configuration (same sigma and spacing, fewer
    rays), in search order, then the adopted configuration (records[-1]).
    With the siblings' extra-class and T5 ceilings computed too, dominance
    covers every class ceiling, not only the gate ones (round-2 ruling)."""
    adopted = records[-1]['overrides']

    def group(ov):
        return float(ov['speed_noise_sigma']), float(ov['mean_corner_spacing'])
    siblings = [r for r in records[:-1] if group(r['overrides']) == group(adopted)
                and int(r['overrides']['num_rays']) < int(adopted['num_rays'])]
    return siblings + [records[-1]]


def _evaluate_extras(overrides, raw_dir, provenance, workers, n_eval, smoke) -> dict:
    """The raw extra-phase record for one configuration, cached under
    raw_dir/extras/ with the same provenance check as the gate records.
    `ceilings` is flat: extra classes by name, T5 ceilings by `_t5_key`."""
    cid = config_id(overrides)
    path = raw_dir / 'extras' / f'{cid}.json'
    prov = dict(provenance, extra_jobs=[list(j) for j in EXTRA_PHASE_JOBS])
    if path.exists():
        rec = json.loads(path.read_text())
        cached_prov = rec.get('provenance')
        if cached_prov != prov:
            diff = _provenance_diff(cached_prov or {}, prov)
            raise SystemExit(
                f"Cached extra-phase file '{path}' has provenance that does not match this run "
                f"(differing keys: {diff}); refusing to reuse or overwrite it. Delete it "
                f"manually if this cache entry is no longer needed."
            )
        return rec
    best, r2, raw, _ = _ceilings(overrides, list(EXTRA_PHASE_JOBS), workers, n_eval, smoke)
    ceilings = {(c if i == 0.96 else _t5_key(i, c)): best[(c, i)] for c, i in EXTRA_PHASE_JOBS}
    rec = dict(config_id=cid, overrides=overrides, ceilings=ceilings,
               r2={c: r2[(c, 0.96)] for c in EXTRA_JOBS}, raw=raw, provenance=prov)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(path, rec)
    return rec


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=5)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--out', default=None)
    a = p.parse_args(argv)
    if a.smoke and not a.out:
        p.error('--smoke requires --out (it must never write into the real output directories)')
    out = Path(a.out) if a.out else _REPO / 'results'
    raw_dir = (out / 'raw') if a.out else _ROOT / 'sweeps' / 'rev8' / 'ceiling'
    raw_dir.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    grid = SEARCH_GRID[:1] if a.smoke else SEARCH_GRID
    n_eval = 32 if a.smoke else N_EVAL

    from testbed.ceiling import OptimizerConfig, SMOKE_OPTIMIZER
    opt_for_provenance = SMOKE_OPTIMIZER if a.smoke else OptimizerConfig()
    provenance = _provenance(a.smoke, n_eval, opt_for_provenance)

    records, rows = [], []
    for overrides in grid:
        records.append(_evaluate_config(overrides, raw_dir, provenance, a.workers, n_eval, a.smoke))
        rows = search_rows(records)
        gates = {k: rows[-1][k] for k in ('G1', 'G2', 'G3', 'G4', 'G5', 'passed', 'passed_raw')}
        print(f"{rows[-1]['config_id']}: {gates}")
        if rows[-1]['passed']:
            break
    _write_csv_atomic(out / 'ceiling_search.csv', CSV_FIELDS, rows)
    if not rows[-1]['passed']:
        _write_outcome(out, 'blocked', {'ceiling_rule': CEILING_RULE, 'evaluated': rows})
        print('BLOCKED: no configuration in the declared grid passes G1-G5 (spec §4.2). STOP.')
        return 1

    rec = records[-1]
    overrides = rec['overrides']
    extras = {r['config_id']: _evaluate_extras(r['overrides'], raw_dir, provenance, a.workers,
                                               n_eval, a.smoke)
              for r in extra_configs(records)}
    # Every class ceiling, raw, in one flat dict per configuration (gate
    # ceilings for all, extra-phase ceilings where computed), so the extra and
    # T5 ceilings are dominated by the same rule as the gate ones.
    flat = [dict(r['ceilings'], **extras.get(r['config_id'], {}).get('ceilings', {}))
            for r in records]
    full_raw = flat[-1]
    full_dom = dominated_ceilings([(r['overrides'], f) for r, f in zip(records, flat)])[-1]
    keep = list(rec['ceilings']) + list(EXTRA_JOBS)
    ceilings = {k: full_dom[k] for k in keep}
    raw_ceilings = {k: full_raw[k] for k in keep}
    t5, raw_t5 = _t5_from(full_dom), _t5_from(full_raw)
    max_class_over_reference, reference_check_ok, reference_check_by_inertia = _reference_check(ceilings, t5)
    group = (overrides['speed_noise_sigma'], overrides['mean_corner_spacing'])
    adopted = dict(overrides=overrides, ceiling_rule=CEILING_RULE,
                   dominated_over=[r['config_id'] for r in records
                                   if (r['overrides']['speed_noise_sigma'],
                                       r['overrides']['mean_corner_spacing']) == group
                                   and r['overrides']['num_rays'] <= overrides['num_rays']],
                   ceilings=ceilings, raw_ceilings=raw_ceilings,
                   extras_dominated_over=list(extras),
                   r2=dict(rec['r2'], **extras[rec['config_id']]['r2']),
                   t5_ceilings={str(i): v for i, v in t5.items()},
                   raw_t5_ceilings={str(i): v for i, v in raw_t5.items()},
                   t5_predictions={str(i): v for i, v in t5_predictions(t5).items()},
                   max_class_over_reference=max_class_over_reference,
                   reference_check_ok=reference_check_ok,
                   reference_check_by_inertia=reference_check_by_inertia,
                   gate_row=rows[-1],
                   raw_extra=extras[rec['config_id']]['raw'],
                   raw_extra_siblings={cid: e['raw'] for cid, e in extras.items()
                                       if cid != rec['config_id']})
    _write_outcome(out, 'adopted', adopted)
    print(f"ADOPTED {rows[-1]['config_id']}; max class/reference = {adopted['max_class_over_reference']:.3f}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
