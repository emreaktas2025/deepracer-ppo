"""
One command regenerates every result (Revision 8 spec §3):

    python -m analysis.all [--results results]

It first runs `protocol/build_protocol.py --check` and refuses to continue
unless protocol/protocol.yaml exists and is exactly what its committed inputs
produce. Then it reads only raw run records plus that protocol.yaml, and
refuses (SystemExit naming the file, cell or run) anything that does not
match the pre-registration:

  testbed     every T*v8 record's config hash equals the protocol's frozen
              cell hash, its budget equals the protocol budget, and every
              cell of a present experiment has exactly the protocol seeds.
              An absent experiment directory is "not yet run"; a present but
              incomplete one is refused. T3's blind k=1 baseline is T2v8's k1
              cell, so T3v8 without T2v8 is refused.
  benchmarks  every record's env is a protocol env run with the protocol's
              variant, and each present env has every arm x seed.
  deepracer   every run's cell fields hash to the protocol's FROZEN cell
              hash (and that stored hash is self-consistent), its budget
              and world are the protocol's, its seed is a protocol seed, and
              each present cell has every protocol seed and ran to the end.

Outputs, all written atomically (temp file + os.replace) in UTF-8, into
--results: revision_audit.csv, testbed_verdicts.json, benchmark_verdicts.json,
deepracer_verdicts.json (each only when its data exists) and summary.md, one
row per registered prediction: confirmed / refuted / not testable / not yet run.

Each tier's bootstrap uses a fresh generator seeded with stats.RNG_SEED, so a
verdict never depends on which other tiers happen to have data yet.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / 'deepracer'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import protocol.build_protocol as bp  # noqa: E402
from protocol.build_protocol import cell_hash  # noqa: E402

from analysis import stats  # noqa: E402
from benchmarks.sweep import RAW as BENCH_ROOT  # noqa: E402
from testbed.sweep import SWEEP_DIR as TESTBED_ROOT  # noqa: E402

# Where the ICE run directories (pace/run_cell.sh's
# $DR_RUN_ROOT/cells/<cell>_seed<seed>, copied whole, configs/ included) go.
DEEPRACER_ROOT = REPO / 'deepracer' / 'sweeps' / 'rev8' / 'deepracer'
# analysis/geometry_prediction.py's output (the registered procedure applied
# to the ICE probe's geometry.csv).
GEOMETRY = REPO / 'results' / 'geometry_prediction.json'

CELL_FIELDS = ('reward', 'num_frames', 'stack_mode', 'fix_dones')
TESTBED_EXPERIMENTS = ('T2v8', 'T3v8', 'T4v8', 'T5v8')
NOT_YET_RUN, NOT_TESTABLE, CONFIRMED, REFUTED = 'not yet run', 'not testable', 'confirmed', 'refuted'
_TB_NAME = re.compile(r'^(?P<cell>.+)__seed(?P<seed>\d+)\.json$')
_BENCH_NAME = re.compile(r'^(?P<env>.+?)__(?P<arm>.+)__seed(?P<seed>\d+)\.json$')


def _refuse(msg: str):
    raise SystemExit(f'analysis refused: {msg}')


def _rng():
    return np.random.default_rng(stats.RNG_SEED)


def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f'not JSON serialisable: {type(o).__name__}')


def _write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, path)


def _write_json(path: Path, obj) -> None:
    _write_text(path, json.dumps(obj, indent=2, default=_json_default, ensure_ascii=False) + '\n')


# ----------------------------------------------------------------- DeepRacer

def check_deepracer_run(cell: str, manifest: dict, protocol: dict, *, world) -> int:
    """
    Refuse (SystemExit naming <cell>_seed<seed>) a DeepRacer run that is not
    the pre-registered one; return its seed. The seed is the manifest's
    config seed. `world` is the simulator world the run trained on, read by
    the caller from the run directory's configs/environment_params.yaml
    (WORLD_NAME, written by pace/prepare_configs.py): the manifest does not
    record it -- its `racing_line_world` is the v2 reward's WORLD_NAME, which
    pace/run_cell.sh deliberately leaves unset.
    """
    dr = protocol['deepracer']
    cfg = manifest.get('config') or {}
    seed = cfg.get('seed')
    name = f'{cell}_seed{seed}'
    if cell not in dr['cells']:
        _refuse(f'{name}: cell {cell!r} is not in protocol.yaml (cells {sorted(dr["cells"])})')
    expected = dr['cells'][cell]
    stored = expected['hash']
    if cell_hash({k: expected[k] for k in CELL_FIELDS}) != stored:
        _refuse(f'{name}: protocol.yaml is not self-consistent for cell {cell} (its stored hash '
                f'{stored!r} is not the hash of its stored fields)')
    fields = {k: cfg.get(k) for k in CELL_FIELDS}
    if cell_hash(fields) != stored:
        _refuse(f'{name}: cell fields {fields} hash to {cell_hash(fields)!r}, not the frozen '
                f'{stored!r} in protocol.yaml')
    if cfg.get('total_timesteps') != dr['budget']:
        _refuse(f"{name}: budget (total_timesteps) {cfg.get('total_timesteps')!r} is not the "
                f"protocol budget {dr['budget']!r}")
    if world != dr['world']:
        _refuse(f"{name}: world {world!r} is not the protocol world {dr['world']!r}")
    if seed not in dr['seeds']:
        _refuse(f"{name}: seed {seed!r} is not a protocol seed {dr['seeds']}")
    return seed


def _run_world(run_dir: Path):
    p = run_dir / 'configs' / 'environment_params.yaml'
    if not p.exists():
        _refuse(f'{run_dir.name}: {p} is missing, so the world it trained on cannot be verified')
    return (yaml.safe_load(p.read_text(encoding='utf-8')) or {}).get('WORLD_NAME')


def check_deepracer_root(root: Path, protocol: dict) -> set:
    """Every run directory matches the protocol; every present cell has every
    protocol seed and ran to the end. Returns the set of present cells."""
    from analysis import deepracer_verdicts as dv
    seeds_by_cell: dict = {}
    for d in sorted(Path(root).glob('*_seed*')):
        cell = d.name.split('_seed')[0]
        manifest = _read_json(d / 'manifest.json')
        seed = check_deepracer_run(cell, manifest, protocol, world=_run_world(d))
        if d.name != f'{cell}_seed{seed}':
            _refuse(f'{d.name}: its manifest records seed {seed}')
        with open(d / 'episodes.csv', newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        last = int(rows[-1]['global_step']) if rows else 0
        if last < dv.MIN_FINAL_STEP:
            _refuse(f'{cell}_seed{seed}: stopped at global_step {last} < {dv.MIN_FINAL_STEP} '
                    '(spec §6: no early stopping; record a deviation)')
        seeds_by_cell.setdefault(cell, []).append(seed)
    for cell, seeds in seeds_by_cell.items():
        if sorted(seeds) != sorted(protocol['deepracer']['seeds']):
            _refuse(f"deepracer cell {cell} has seeds {sorted(seeds)}, not the protocol seeds "
                    f"{protocol['deepracer']['seeds']}")
    return set(seeds_by_cell)


def _deepracer(root: Path, protocol: dict, geometry: Path) -> dict:
    if not Path(root).exists() or not any(Path(root).glob('*_seed*')):
        return {}
    from analysis import deepracer_verdicts as dv
    from analysis.geometry_prediction import passes
    present = check_deepracer_root(root, protocol)
    runs = dv.load_runs(root)
    try:
        out = dict(verdicts=dv.cell_verdicts(runs))
        if present == set(protocol['deepracer']['cells']):
            rng = _rng()
            comps = dv.comparisons(runs, rng)
            out.update(comparisons=comps, hypotheses=dv.hypothesis_table(out['verdicts'], comps, rng))
    except ValueError as e:
        _refuse(f'deepracer: {e}')
    if 'C' in present and Path(geometry).exists():
        predicted = float(_read_json(geometry)['predicted_steps'])
        observed = stats.iqm(out['verdicts']['C']['endpoints'])
        out['geometry'] = dict(predicted_steps=predicted, observed_c_iqm=observed,
                               passes=passes(predicted, observed), source=Path(geometry).name)
    return out


# ------------------------------------------------------------------- testbed

def check_testbed_experiment(experiment: str, directory: Path, protocol: dict) -> dict:
    """Every record's config hash is the protocol's frozen cell hash, its
    budget is the protocol budget, and every protocol cell has exactly the
    protocol seeds. Returns {cell_id: [record, ...]} ordered by seed."""
    tb = protocol['testbed']
    grid = tb['grids'][experiment]
    records: dict = {}
    for p in sorted(Path(directory).glob('*.json')):
        m = _TB_NAME.match(p.name)
        rec = _read_json(p)
        cell, seed = rec.get('cell_id'), rec.get('seed')
        if not m or m['cell'] != cell or int(m['seed']) != seed:
            _refuse(f'{p}: file name does not match its cell_id {cell!r} / seed {seed!r}')
        if cell not in grid:
            _refuse(f'{p}: cell {cell!r} is not in protocol.yaml testbed.grids.{experiment}')
        h = cell_hash(rec.get('config') or {})
        if h != grid[cell]['hash']:
            _refuse(f"{p}: config hash {h!r} is not the frozen {grid[cell]['hash']!r} for "
                    f'{experiment}/{cell}')
        if rec.get('budget') != tb['budget']:
            _refuse(f"{p}: budget {rec.get('budget')!r} is not the protocol budget {tb['budget']!r}")
        records.setdefault(cell, []).append(rec)
    for cell in grid:
        seeds = sorted(r['seed'] for r in records.get(cell, []))
        if seeds != sorted(tb['seeds']):
            _refuse(f"{experiment}/{cell} is incomplete or off-protocol: seeds {seeds}, protocol "
                    f"seeds {sorted(tb['seeds'])} ({directory})")
    return {cell: sorted(recs, key=lambda r: r['seed']) for cell, recs in records.items()}


def _testbed(root: Path, protocol: dict) -> dict:
    from analysis import testbed_v8_verdicts as tv
    present = [e for e in TESTBED_EXPERIMENTS if (Path(root) / e).is_dir()]
    if not present:
        return {}
    recs = {e: check_testbed_experiment(e, Path(root) / e, protocol) for e in present}
    if 'T3v8' in recs and 'T2v8' not in recs:
        _refuse("T3v8 is present without T2v8: T3's blind k=1 baseline is T2v8's k1 cell "
                f"(protocol t3_baseline {protocol['testbed'].get('t3_baseline')!r})")
    out = {}
    for e, r in recs.items():
        if e == 'T2v8':
            out[e] = tv.t2(r, _rng())
        elif e == 'T3v8':
            out[e] = tv.t3(r, _rng(), k1_records=recs['T2v8']['k1'])
        elif e == 'T4v8':
            out[e] = tv.t4(r, _rng())
        else:
            preds = protocol['testbed'].get('t5_predictions')
            if not preds:
                _refuse('protocol.yaml records no testbed.t5_predictions')
            out[e] = tv.t5(r, preds, _rng())
    return out


# ---------------------------------------------------------------- benchmarks

def check_benchmark_root(root: Path, protocol: dict) -> dict:
    """Every record is a protocol env at its protocol variant; every present
    env has every arm x seed. Returns {env: {arm: [final_window_return, ...]}}."""
    b = protocol['benchmarks']
    out: dict = {}
    seen: dict = {}
    for p in sorted(Path(root).glob('*.json')):
        m = _BENCH_NAME.match(p.name)
        prov = _read_json(p).get('provenance') or {}
        env, arm, seed = prov.get('env'), prov.get('arm'), prov.get('seed')
        if not m or (m['env'], m['arm'], int(m['seed'])) != (env, arm, seed):
            _refuse(f'{p}: file name does not match its provenance env/arm/seed '
                    f'({env!r}, {arm!r}, {seed!r})')
        if env not in b['envs']:
            _refuse(f'{p}: environment {env!r} is not a protocol benchmark env {sorted(b["envs"])}')
        if prov.get('variant') != b['envs'][env]:
            _refuse(f"{p}: variant {prov.get('variant')!r} is not the protocol's "
                    f"{b['envs'][env]!r} for {env}")
        if arm not in b['arms'] or seed not in b['seeds']:
            _refuse(f'{p}: arm {arm!r} / seed {seed!r} is not in the protocol grid')
        seen.setdefault(env, set()).add((arm, seed))
    for env, got in seen.items():
        missing = sorted({(a, s) for a in b['arms'] for s in b['seeds']} - got)
        if missing:
            _refuse(f'benchmark env {env} is incomplete: missing (arm, seed) {missing}')
    if seen:
        from analysis import benchmark_verdicts as bvm
        out = bvm.load(root)
    return out


def _benchmarks(root: Path, protocol: dict) -> dict:
    if not Path(root).exists() or not any(Path(root).glob('*.json')):
        return {}
    from analysis import benchmark_verdicts as bvm
    data = check_benchmark_root(root, protocol)
    return {env: bvm.env_verdict(recs, _rng()) for env, recs in data.items()}


# ------------------------------------------------------------------- summary

def _holds(v: dict) -> str:
    return CONFIRMED if v['prediction_holds'] else REFUTED


def _summary_rows(protocol: dict, tb: dict, bv: dict, dv: dict) -> list[tuple[str, str, str]]:
    preds = protocol.get('predictions') or {}
    rows = []
    for k, text in (preds.get('testbed') or {}).items():
        if f'{k}v8' not in TESTBED_EXPERIMENTS:
            _refuse(f'registered testbed prediction {k!r} has no evaluator in analysis/all.py')
        v = tb.get(f'{k}v8')
        status = (NOT_YET_RUN if v is None else
                  NOT_TESTABLE if v.get('status') == 'not testable' else _holds(v))
        rows.append((f'testbed {k}', status, text))
    envs = (protocol.get('benchmarks') or {}).get('envs') or {}
    text = preds.get('benchmarks', '')
    if not envs:
        rows.append(('benchmarks', NOT_YET_RUN, text))
    for env in envs:
        rows.append((f'benchmarks {env}', NOT_YET_RUN if env not in bv else _holds(bv[env]), text))
    hyps, geometry = dv.get('hypotheses', {}), dv.get('geometry')
    gates_pass = dv.get('verdicts', {}).get('gates_pass')
    for h, text in (preds.get('deepracer') or {}).items():
        if h == 'geometry':
            status = NOT_YET_RUN if geometry is None else (CONFIRMED if geometry['passes'] else REFUTED)
        elif h in ('H_obs', 'H_reward', 'H_capacity', 'H_dones', 'none'):
            # Spec §6: if C does not reproduce or P does not escape, every
            # other cell is descriptive only.
            status = (NOT_YET_RUN if h not in hyps else NOT_TESTABLE if not gates_pass else
                      CONFIRMED if hyps[h]['consistent'] else REFUTED)
        else:
            _refuse(f'registered deepracer prediction {h!r} has no evaluator in analysis/all.py')
        rows.append((f'deepracer {h}', status, text))
    return rows


def _cell(s) -> str:
    return str(s).replace('|', '\\|').replace('\n', ' ')


def run(results, protocol, testbed_root, bench_root, deepracer_root, geometry=GEOMETRY) -> dict:
    results = Path(results)
    tb = _testbed(testbed_root, protocol)
    bv = _benchmarks(bench_root, protocol)
    dv = _deepracer(deepracer_root, protocol, geometry)
    rows = _summary_rows(protocol, tb, bv, dv)       # refuses before anything is written

    results.mkdir(parents=True, exist_ok=True)
    if tb:
        _write_json(results / 'testbed_verdicts.json', tb)
    if bv:
        _write_json(results / 'benchmark_verdicts.json', bv)
    if dv:
        _write_json(results / 'deepracer_verdicts.json', dv)
    lines = ['| prediction | status | registered prediction |', '|---|---|---|']
    lines += [f'| {_cell(a)} | {_cell(b)} | {_cell(c)} |' for a, b, c in rows]
    _write_text(results / 'summary.md', '\n'.join(lines) + '\n')
    return dict(summary_rows=len(rows), testbed=sorted(tb), benchmarks=sorted(bv),
                deepracer=sorted(dv))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', default=str(REPO / 'results'))
    p.add_argument('--testbed-root', default=str(TESTBED_ROOT))
    p.add_argument('--bench-root', default=str(BENCH_ROOT))
    p.add_argument('--deepracer-root', default=str(DEEPRACER_ROOT))
    p.add_argument('--geometry', default=str(GEOMETRY))
    a = p.parse_args(argv)
    if bp.main(['--check']) != 0:
        _refuse('protocol/protocol.yaml is missing or differs from its inputs '
                '(python protocol/build_protocol.py --check)')
    protocol = yaml.safe_load((Path(bp.REPO) / 'protocol' / 'protocol.yaml').read_text(encoding='utf-8'))
    from analysis import revision_audit
    Path(a.results).mkdir(parents=True, exist_ok=True)
    revision_audit.main(a.results)
    out = run(a.results, protocol, Path(a.testbed_root), Path(a.bench_root), Path(a.deepracer_root),
              Path(a.geometry))
    print(f"wrote {a.results}: {out['summary_rows']} predictions in summary.md")
    return 0


if __name__ == '__main__':
    sys.exit(main())
