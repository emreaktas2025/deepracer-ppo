"""
One command regenerates every result (Revision 8 spec §3):

    python -m analysis.all [--results results]

It first runs `protocol/build_protocol.py --check` and refuses to continue
unless protocol/protocol.yaml exists and is exactly what its committed inputs
produce. Frozen means the tag: once `prereg-v8` exists, protocol.yaml must also
be byte-identical to `git show prereg-v8:protocol/protocol.yaml` (a post-freeze
input edit plus a rebuild passes --check but not this); before the tag, any
outcome data in any tier is refused. Then it reads only raw run records plus
that protocol.yaml, and refuses (SystemExit naming the file, cell or run)
anything that does not match the pre-registration:

  testbed     every T*v8 record's config hash equals the protocol's frozen
              cell hash, its budget equals the protocol budget, and every
              cell of a present experiment has exactly the protocol seeds.
              An absent experiment directory is "not yet run"; a present but
              incomplete one is refused. T3's blind k=1 baseline is T2v8's k1
              cell, so T3v8 without T2v8 is refused.
  benchmarks  every record's env is a protocol env run with the protocol's
              variant, its provenance is exactly benchmarks.sweep._provenance
              for it and carries the frozen budget, zoo settings and eval
              episodes, and each present env has every arm x seed.
  deepracer   every run's cell fields hash to the protocol's FROZEN cell
              hash (and that stored hash is self-consistent), its PPO
              hyperparameters, budget and world are the protocol's, its
              racing_line_world is unset, its seed is a protocol seed, every
              session's git_sha descends from prereg-v8 (never 'unknown'),
              and each present cell has every protocol seed and ran to the
              end -- except a run protocol/deviations.yaml records as
              `kind: run failed` (cell, seed, reason): that cell is analysed
              on its remaining seeds as descriptive, and every clause that
              depends on it is "not testable".
  geometry    the prediction file must match protocol/deviations.yaml's single
              "input arrived" entry (spec §0.6); without that entry the
              geometry row is "not yet run".

Refusals are per tier (final-review ruling I4): the freeze and protocol
checks above refuse everything, but a data refusal refuses only its tier
(testbed, benchmarks or deepracer). Every tier is analysed, each refused
tier's verdict file records only {"refused": reason}, summary.md lists the
refused tiers and their reasons, and the command exits 1 at the end if any
tier was refused. Off-protocol data are never analysed.

Outputs, all written atomically (temp file + os.replace) in UTF-8, into
--results: revision_audit.csv, testbed_verdicts.json, benchmark_verdicts.json,
deepracer_verdicts.json (each only when its data exists or its tier was
refused) and summary.md: one row per registered prediction (confirmed /
refuted / inconclusive / not testable / not yet run / refused), then every
clause with its three-way label, estimate and interval. JSON is strict
(allow_nan=False): a non-finite number is written as the string "inf", "-inf"
or "nan" (e.g. an infinite predicted plateau, which never passes).

Each tier's bootstrap uses a fresh generator seeded with stats.RNG_SEED, so a
verdict never depends on which other tiers happen to have data yet.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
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
from benchmarks.sweep import RAW as BENCH_ROOT, _provenance as bench_provenance  # noqa: E402
from testbed.sweep import SWEEP_DIR as TESTBED_ROOT  # noqa: E402

# Where the ICE run directories (pace/run_cell.sh's
# $DR_RUN_ROOT/cells/<cell>_seed<seed>, copied whole, configs/ included) go.
DEEPRACER_ROOT = REPO / 'deepracer' / 'sweeps' / 'rev8' / 'deepracer'
# analysis/geometry_prediction.py's output (the registered procedure applied
# to the ICE probe's geometry.csv).
GEOMETRY = REPO / 'results' / 'geometry_prediction.json'
# Every change after the freeze, including the geometry "input arrived" entry.
DEVIATIONS = REPO / 'protocol' / 'deviations.yaml'
PREREG_TAG = 'prereg-v8'
# geometry_prediction.json fields a deviations.yaml "input arrived" entry may
# record; each one it records must match. predicted_steps is required.
GEOMETRY_INPUT_KEYS = ('predicted_steps', 'min_radius_m', 'step_dist_m', 'radius_action', 'tolerance')

CELL_FIELDS = ('reward', 'num_frames', 'stack_mode', 'fix_dones')
TESTBED_EXPERIMENTS = ('T2v8', 'T3v8', 'T4v8', 'T5v8')
NOT_YET_RUN, REFUSED = 'not yet run', 'refused'
NOT_TESTABLE, CONFIRMED, REFUTED = stats.NOT_TESTABLE, stats.CONFIRMED, stats.REFUTED
TIER_FILES = dict(testbed='testbed_verdicts.json', benchmarks='benchmark_verdicts.json',
                  deepracer='deepracer_verdicts.json')
_TB_NAME = re.compile(r'^(?P<cell>.+)__seed(?P<seed>\d+)\.json$')
_BENCH_NAME = re.compile(r'^(?P<env>.+?)__(?P<arm>.+)__seed(?P<seed>\d+)\.json$')


class Refused(SystemExit):
    """A refusal; `reason` is the message without the 'analysis refused: ' prefix."""
    def __init__(self, reason: str):
        super().__init__(f'analysis refused: {reason}')
        self.reason = reason


def _refuse(msg: str):
    raise Refused(msg)


def _rng():
    return np.random.default_rng(stats.RNG_SEED)


def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _finite(o):
    """JSON-ready copy: numpy scalars/arrays to Python, and every non-finite
    float to the string 'inf', '-inf' or 'nan' (strict JSON has no Infinity/NaN)."""
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    if isinstance(o, np.ndarray):
        return _finite(o.tolist())
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return 'nan' if math.isnan(o) else ('inf' if o > 0 else '-inf')
    return o


def _write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, path)


def _write_json(path: Path, obj) -> None:
    _write_text(path, json.dumps(_finite(obj), indent=2, allow_nan=False, ensure_ascii=False) + '\n')


# --------------------------------------------------------------- the freeze

def outcome_data_present(testbed_root, bench_root, deepracer_root) -> bool:
    """Any outcome data in any tier: a T*v8 experiment directory, a benchmark
    record, or a DeepRacer run directory."""
    return (any((Path(testbed_root) / e).is_dir() for e in TESTBED_EXPERIMENTS)
            or (Path(bench_root).is_dir() and any(Path(bench_root).glob('*.json')))
            or (Path(deepracer_root).is_dir() and any(d.is_dir() for d in Path(deepracer_root).glob('*_seed*'))))


def check_frozen(protocol_path, data_present: bool) -> None:
    """Frozen means the tag. With prereg-v8: protocol.yaml must be byte-identical
    to the tagged one. Without it: nothing is frozen yet, so any outcome data
    is refused."""
    repo = Path(bp.REPO)
    tags = subprocess.run(['git', 'tag', '--list', PREREG_TAG], capture_output=True, text=True, cwd=repo)
    if PREREG_TAG not in tags.stdout.split():
        if data_present:
            _refuse(f'outcome data is present but the {PREREG_TAG} tag does not exist '
                    '(spec §3: nothing is analysed before the freeze)')
        return
    shown = subprocess.run(['git', 'show', f'{PREREG_TAG}:protocol/protocol.yaml'], capture_output=True,
                           cwd=repo)
    if shown.returncode != 0 or shown.stdout != Path(protocol_path).read_bytes():
        _refuse(f'{protocol_path} is not byte-identical to {PREREG_TAG}:protocol/protocol.yaml '
                '(a post-freeze change must be recorded in protocol/deviations.yaml, not rebuilt)')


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
    if 'racing_line_world' not in cfg or cfg['racing_line_world'] is not None:
        _refuse(f"{name}: racing_line_world is {cfg.get('racing_line_world', '<absent>')!r}; the cells "
                'train with WORLD_NAME unset (pace/run_cell.sh), so it must be recorded as null')
    ppo = dr.get('ppo')
    if not ppo:
        _refuse(f'{name}: protocol.yaml records no deepracer.ppo hyperparameters to check against')
    diff = {k: (cfg.get(k, '<absent>'), v) for k, v in ppo.items() if k not in cfg or cfg[k] != v}
    if diff:
        _refuse(f'{name}: PPO hyperparameters differ from protocol.yaml deepracer.ppo '
                f'(run vs frozen): ' + ', '.join(f'{k}: {a!r} vs {b!r}' for k, (a, b) in diff.items()))
    if cfg.get('total_timesteps') != dr['budget']:
        _refuse(f"{name}: budget (total_timesteps) {cfg.get('total_timesteps')!r} is not the "
                f"protocol budget {dr['budget']!r}")
    if world != dr['world']:
        _refuse(f"{name}: world {world!r} is not the protocol world {dr['world']!r}")
    if seed not in dr['seeds']:
        _refuse(f"{name}: seed {seed!r} is not a protocol seed {dr['seeds']}")
    _check_sessions_descend_from_freeze(name, manifest)
    return seed


COMMIT_MAP = REPO / 'protocol' / 'commit-map.tsv'


def _resolve_commit(sha: str, commit_map: Path | None = None) -> str:
    """The run manifests are raw records and keep the commit id they were written
    with, from the original history. This repository's history is a filtered copy
    of that one (same commits in the same order, third-party files removed), so an
    id listed in protocol/commit-map.tsv (old id, new id) is translated before the
    ancestry check. Any other id is returned unchanged and checked as it is."""
    path = COMMIT_MAP if commit_map is None else commit_map
    if not path.exists():
        return sha
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.startswith('#') or not line.strip():
            continue
        old, new = line.split()
        if old == sha and set(new) != {'0'}:
            return new
    return sha


def _check_sessions_descend_from_freeze(name: str, manifest: dict) -> None:
    """Every session (src.run_record.start_session) recorded the commit it ran
    at; each must be a known descendant of prereg-v8 -- a run launched before
    the freeze, or from an unknown commit, is not the pre-registered run."""
    sessions = manifest.get('sessions') or []
    if not sessions:
        _refuse(f'{name}: the manifest records no session, so the commit it ran at cannot be verified')
    for i, session in enumerate(sessions):
        sha = session.get('git_sha')
        if not sha or sha == 'unknown':
            _refuse(f'{name}: session {i} records git_sha {sha!r}, so it cannot be shown to descend '
                    f'from {PREREG_TAG}')
        if not re.fullmatch(r'[0-9a-f]{40}', sha):
            _refuse(f'{name}: session {i} records git_sha {sha!r}, which is not a 40-character lowercase '
                    'hex commit id, so it is refused before any git ancestry check')
        anc = subprocess.run(['git', 'merge-base', '--is-ancestor', PREREG_TAG, _resolve_commit(sha)],
                             capture_output=True, text=True, cwd=Path(bp.REPO))
        if anc.returncode != 0:
            _refuse(f'{name}: session {i} ran at {sha}, which is not a known descendant of {PREREG_TAG} '
                    '(launched before the freeze, or a commit this repository does not have)')


def _run_world(run_dir: Path):
    p = run_dir / 'configs' / 'environment_params.yaml'
    if not p.exists():
        _refuse(f'{run_dir.name}: {p} is missing, so the world it trained on cannot be verified')
    return (yaml.safe_load(p.read_text(encoding='utf-8')) or {}).get('WORLD_NAME')


def _run_dirs(root) -> list[Path]:
    return [d for d in sorted(Path(root).glob('*_seed*')) if d.is_dir()]


def check_deepracer_root(root: Path, protocol: dict, failed: dict | None = None) -> set:
    """Every run directory matches the protocol; every present cell has every
    protocol seed and ran to the end, except the runs `failed`
    ({(cell, seed): reason}, from deviations.yaml) records as failed. Returns
    the set of present cells."""
    from analysis import deepracer_verdicts as dv
    failed = failed or {}
    seeds_by_cell: dict = {}
    present: set = set()
    for d in _run_dirs(root):
        missing = [f for f in ('manifest.json', 'episodes.csv', 'configs/environment_params.yaml')
                   if not (d / f).is_file()]
        if missing:
            _refuse(f'{d.name}: run directory {d} has no {", ".join(missing)} (the manifest, the '
                    'episodes and the world it trained on must all be verifiable)')
        cell = d.name.split('_seed')[0]
        manifest = _read_json(d / 'manifest.json')
        seed = check_deepracer_run(cell, manifest, protocol, world=_run_world(d))
        if d.name != f'{cell}_seed{seed}':
            _refuse(f'{d.name}: its manifest records seed {seed}')
        with open(d / 'episodes.csv', newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        last = int(rows[-1]['global_step']) if rows else 0
        present.add(cell)
        if (cell, seed) in failed:
            if last >= dv.MIN_FINAL_STEP:
                _refuse(f'{cell}_seed{seed}: recorded as "run failed" in deviations.yaml but ran to '
                        f'global_step {last}; a complete run is analysed, never dropped')
            continue
        if last < dv.MIN_FINAL_STEP:
            _refuse(f'{cell}_seed{seed}: stopped at global_step {last} < {dv.MIN_FINAL_STEP} '
                    '(spec §6: no early stopping; record a "run failed" deviation)')
        seeds_by_cell.setdefault(cell, []).append(seed)
    for cell in present:
        seeds = sorted(seeds_by_cell.get(cell, []))
        expected = sorted(s for s in protocol['deepracer']['seeds'] if (cell, s) not in failed)
        if seeds != expected:
            _refuse(f"deepracer cell {cell} has complete seeds {seeds}, not the protocol seeds "
                    f"{protocol['deepracer']['seeds']} less its recorded run failures")
    return present


def _load_deviations(deviations: Path) -> list:
    if not Path(deviations).exists():
        _refuse(f'{deviations} is missing')
    return [d for d in (yaml.safe_load(Path(deviations).read_text(encoding='utf-8')) or []) if isinstance(d, dict)]


def _run_failures(entries: list, protocol: dict, deviations: Path) -> dict:
    """{(cell, seed): reason} for every deviations.yaml `kind: run failed` entry;
    each must name a protocol DeepRacer cell and seed and give a reason, once."""
    out: dict = {}
    for e in (d for d in entries if d.get('kind') == 'run failed'):
        dr = protocol.get('deepracer') or {}
        cell, seed, reason = e.get('cell'), e.get('seed'), e.get('reason')
        if (cell not in (dr.get('cells') or {}) or seed not in (dr.get('seeds') or [])
                or not isinstance(reason, str) or not reason.strip()):
            _refuse(f'{deviations}: "run failed" entry {e!r} must name a protocol DeepRacer cell, a '
                    'protocol seed and a reason')
        if (cell, seed) in out:
            _refuse(f'{deviations}: two "run failed" entries for {cell}_seed{seed}')
        out[(cell, seed)] = reason
    return out


def _geometry_input(geometry: Path, deviations: Path, loaded: list):
    """The geometry prediction, if protocol/deviations.yaml records it as
    arrived (spec §0.6): None without that entry; refused if the entry and
    the prediction file disagree, or if there is more than one entry."""
    entries = [d for d in loaded if d.get('kind') == 'input arrived' and d.get('input') == 'geometry_prediction']
    if not entries:
        return None
    if len(entries) > 1:
        _refuse(f'geometry: {deviations} has {len(entries)} "input arrived" entries for the geometry '
                'prediction; exactly one is allowed')
    entry = entries[0]
    if 'predicted_steps' not in entry:
        _refuse(f'geometry: the {deviations} "input arrived" entry records no predicted_steps')
    if not Path(geometry).exists():
        _refuse(f'geometry: {deviations} records the input as arrived but {geometry} is missing')
    pred = _read_json(geometry)
    for k in GEOMETRY_INPUT_KEYS:
        if k in entry and not _same(entry[k], pred.get(k)):
            _refuse(f'geometry: {geometry} has {k}={pred.get(k)!r} but the {deviations} "input arrived" '
                    f'entry records {entry[k]!r}')
    return pred


def _same(a, b) -> bool:
    numeric = (int, float)
    if isinstance(a, numeric) and isinstance(b, numeric) and not isinstance(a, bool) and not isinstance(b, bool):
        return float(a) == float(b)
    return a == b


def _deepracer(root: Path, protocol: dict, geometry: Path, deviations: Path) -> dict:
    entries = _load_deviations(deviations)
    geometry_input = _geometry_input(geometry, deviations, entries)
    failed = _run_failures(entries, protocol, deviations)
    if not Path(root).is_dir() or not _run_dirs(root):
        return {}
    from analysis import deepracer_verdicts as dv
    from analysis.geometry_prediction import passes
    present = check_deepracer_root(root, protocol, failed)
    runs = {c: [r for r in rs if (c, r['manifest']['config']['seed']) not in failed]
            for c, rs in dv.load_runs(root).items()}
    failed_by_cell = {c: sorted(s for fc, s in failed if fc == c) for c in present}
    failed_by_cell = {c: s for c, s in failed_by_cell.items() if s}
    try:
        out = dict(verdicts=dv.cell_verdicts(runs, failed=failed_by_cell))
        if failed:
            out['run_failures'] = [dict(cell=c, seed=s, reason=r) for (c, s), r in sorted(failed.items())]
        if present == set(protocol['deepracer']['cells']):
            rng = _rng()
            comps = dv.comparisons(runs, rng, descriptive=tuple(failed_by_cell))
            out.update(comparisons=comps, hypotheses=dv.hypothesis_table(out['verdicts'], comps))
    except ValueError as e:
        _refuse(f'deepracer: {e}')
    if 'C' in present and geometry_input is not None:
        predicted = float(geometry_input['predicted_steps'])
        c = out['verdicts']['C']
        observed = stats.iqm(c['endpoints'])
        if c.get('descriptive'):
            out['geometry'] = dict(predicted_steps=predicted, observed_c_iqm=observed, passes=None,
                                   label=NOT_TESTABLE, reason='cell C has a recorded run failure',
                                   source=Path(geometry).name)
        else:
            ok = passes(predicted, observed)
            out['geometry'] = dict(predicted_steps=predicted, observed_c_iqm=observed, passes=ok,
                                   label=CONFIRMED if ok else REFUTED, source=Path(geometry).name)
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
        expected = bench_provenance(env, arm, seed, b['envs'][env])
        if prov != expected:
            keys = sorted(k for k in set(prov) | set(expected) if prov.get(k) != expected.get(k))
            _refuse(f'{p}: provenance differs from benchmarks.sweep._provenance in {keys}')
        frozen = dict(budget=(b.get('budget') or {}).get(env), zoo=(b.get('zoo') or {}).get(env),
                      eval_episodes=b.get('eval_episodes'))
        for k, v in frozen.items():
            if prov[k] != v:
                _refuse(f'{p}: provenance {k} {prov[k]!r} is not the frozen protocol {k} {v!r} for {env}')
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
    out = {}
    for env, recs in data.items():
        try:
            out[env] = bvm.env_verdict(recs, _rng())
        except ValueError as e:
            _refuse(f'benchmark env {env}: {e}')
    return out


# ------------------------------------------------------------------- summary

def _label(v: dict) -> str:
    return v['label']


def _summary_rows(protocol: dict, tb: dict, bv: dict, dv: dict, refused=None) -> list[tuple[str, str, str]]:
    refused = refused or {}
    preds = protocol.get('predictions') or {}
    rows = []
    for k, text in (preds.get('testbed') or {}).items():
        if f'{k}v8' not in TESTBED_EXPERIMENTS:
            _refuse(f'registered testbed prediction {k!r} has no evaluator in analysis/all.py')
        v = tb.get(f'{k}v8')
        status = REFUSED if 'testbed' in refused else NOT_YET_RUN if v is None else _label(v)
        rows.append((f'testbed {k}', status, text))
    envs = (protocol.get('benchmarks') or {}).get('envs') or {}
    text = preds.get('benchmarks', '')
    if not envs:
        rows.append(('benchmarks', REFUSED if 'benchmarks' in refused else NOT_YET_RUN, text))
    for env in envs:
        status = REFUSED if 'benchmarks' in refused else NOT_YET_RUN if env not in bv else _label(bv[env])
        rows.append((f'benchmarks {env}', status, text))
    hyps, geometry = dv.get('hypotheses', {}), dv.get('geometry')
    verdicts = dv.get('verdicts', {})
    # Spec §6: if C does not reproduce or P does not escape (with complete data,
    # or with a recorded run failure), every other cell is descriptive only --
    # known as soon as C or P is in, whether or not the other cells have run.
    gates_failed = (('C' in verdicts and not verdicts['C'].get('reproduces'))
                    or ('P' in verdicts and not verdicts['P'].get('escapes')))
    for h, text in (preds.get('deepracer') or {}).items():
        if h not in ('geometry', 'H_obs', 'H_reward', 'H_capacity', 'H_dones', 'none'):
            _refuse(f'registered deepracer prediction {h!r} has no evaluator in analysis/all.py')
        if 'deepracer' in refused:
            status = REFUSED
        elif h == 'geometry':
            status = NOT_YET_RUN if geometry is None else geometry['label']
        else:
            status = (hyps[h]['label'] if h in hyps else NOT_TESTABLE if gates_failed else NOT_YET_RUN)
        rows.append((f'deepracer {h}', status, text))
    return rows


def _num(x) -> str:
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return f'{x:.4g}'
    return str(x)


def _interval(c: dict) -> str:
    if 'level' in c and 'lo' in c:
        return (f"[{_num(c['lo'])}, {_num(c['hi'])}], one-sided bounds at {_num(c['level'])} "
                f"(Holm step {c['step'] + 1}, p = {_num(c['p'])})")
    if 'lo' in c and 'ci' in c:
        return f"{_num(100 * c['ci'])}% CI [{_num(c['lo'])}, {_num(c['hi'])}]"
    if 'lo' in c:
        return f"[{_num(c['lo'])}, {_num(c['hi'])}]"
    return ''


def _clause_detail(c: dict) -> tuple[str, str]:
    if c.get('test') == 'between':
        return '', '; '.join(f"{side} side {c[k]['label']} {_interval(c[k])}".rstrip()
                             for side, k in (('lower', 'lo_side'), ('upper', 'hi_side')))
    if 'diff' in c:
        return _num(c['diff']), _interval(c)
    if 'slope' in c:
        return f"slope {_num(c['slope'])}", _interval(c)
    if 'n_escaped' in c:
        return f"{c['n_escaped']}/{c['n']} seeds escaped", ''
    return '', c.get('reason', '')


def _clause_rows(tb: dict, bv: dict, dv: dict) -> list[tuple[str, ...]]:
    """(prediction, clause, label, estimate, interval) for every clause of every evaluated prediction."""
    rows = []

    def add(prediction, clauses):
        for name, c in (clauses or {}).items():
            rows.append((prediction, name, c['label'], *_clause_detail(c)))
    for e, v in tb.items():
        add(f"testbed {e.removesuffix('v8')}", v.get('clauses'))
    for env, v in bv.items():
        add(f'benchmarks {env}', v.get('clauses'))
    for h, v in dv.get('hypotheses', {}).items():
        add(f'deepracer {h}', v.get('clauses'))
    g = dv.get('geometry')
    if g is not None:
        detail = (f"C IQM {_num(g['observed_c_iqm'])} vs predicted {_num(g['predicted_steps'])}",
                  g.get('reason', ''))
        rows.append(('deepracer geometry', 'C IQM within ±20% of the prediction', g['label'], *detail))
    return rows


def _cell(s) -> str:
    return str(s).replace('|', '\\|').replace('\n', ' ')


def analyse(protocol, testbed_root, bench_root, deepracer_root, geometry=GEOMETRY,
            deviations=DEVIATIONS) -> dict:
    """Every refusal check and every verdict; writes nothing. A data refusal
    refuses only its tier (`refused`: {tier: reason}); the others still run."""
    refused: dict = {}

    def tier(name, fn):
        try:
            return fn()
        except Refused as e:
            refused[name] = e.reason
            return {}
    tb = tier('testbed', lambda: _testbed(testbed_root, protocol))
    bv = tier('benchmarks', lambda: _benchmarks(bench_root, protocol))
    dv = tier('deepracer', lambda: _deepracer(deepracer_root, protocol, geometry, deviations))
    return dict(tb=tb, bv=bv, dv=dv, refused=refused, rows=_summary_rows(protocol, tb, bv, dv, refused),
                clauses=_clause_rows(tb, bv, dv))


def _refusal_message(refused: dict) -> str:
    return '; '.join(f'{t}: {r}' for t, r in refused.items())


def run(results, protocol, testbed_root, bench_root, deepracer_root, geometry=GEOMETRY,
        deviations=DEVIATIONS) -> dict:
    """analyse + write; then, if any tier was refused, raise Refused naming each."""
    analysis = analyse(protocol, testbed_root, bench_root, deepracer_root, geometry, deviations)
    out = write(results, analysis)
    if analysis['refused']:
        raise Refused(_refusal_message(analysis['refused']))
    return out


def write(results, analysis: dict) -> dict:
    results = Path(results)
    tb, bv, dv, rows = analysis['tb'], analysis['bv'], analysis['dv'], analysis['rows']
    refused = analysis.get('refused') or {}
    results.mkdir(parents=True, exist_ok=True)
    for tier_name, data in (('testbed', tb), ('benchmarks', bv), ('deepracer', dv)):
        if tier_name in refused:
            # Overwrite any earlier verdicts: a refused tier has none.
            _write_json(results / TIER_FILES[tier_name], dict(refused=refused[tier_name]))
        elif data:
            _write_json(results / TIER_FILES[tier_name], data)
    lines = ['| prediction | status | registered prediction |', '|---|---|---|']
    lines += [f'| {_cell(a)} | {_cell(b)} | {_cell(c)} |' for a, b, c in rows]
    lines += ['', '## Clauses', '',
              'Superiority: confirmed if the lower bound > 0, refuted if the upper bound <= 0, else '
              'inconclusive. Equivalence: confirmed if the CI lies inside (-m, m), refuted if it misses '
              '[-m, m], else inconclusive. A prediction is refuted if any clause is refuted and confirmed '
              'only if every clause is confirmed.', '',
              '| prediction | clause | label | estimate | interval |', '|---|---|---|---|---|']
    lines += ['| ' + ' | '.join(_cell(x) for x in row) + ' |' for row in analysis.get('clauses') or []]
    if refused:
        lines += ['', '## Refused tiers', '']
        lines += [f'- {t}: {_cell(r)}' for t, r in refused.items()]
    _write_text(results / 'summary.md', '\n'.join(lines) + '\n')
    return dict(summary_rows=len(rows), testbed=sorted(tb), benchmarks=sorted(bv),
                deepracer=sorted(dv), refused=sorted(refused))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', default=str(REPO / 'results'))
    p.add_argument('--testbed-root', default=str(TESTBED_ROOT))
    p.add_argument('--bench-root', default=str(BENCH_ROOT))
    p.add_argument('--deepracer-root', default=str(DEEPRACER_ROOT))
    p.add_argument('--geometry', default=str(GEOMETRY))
    p.add_argument('--deviations', default=str(DEVIATIONS))
    a = p.parse_args(argv)
    if bp.main(['--check']) != 0:
        _refuse('protocol/protocol.yaml is missing or differs from its inputs '
                '(python protocol/build_protocol.py --check)')
    protocol_path = Path(bp.REPO) / 'protocol' / 'protocol.yaml'
    roots = (Path(a.testbed_root), Path(a.bench_root), Path(a.deepracer_root))
    check_frozen(protocol_path, outcome_data_present(*roots))
    protocol = yaml.safe_load(protocol_path.read_text(encoding='utf-8'))
    analysis = analyse(protocol, *roots, Path(a.geometry), Path(a.deviations))   # every tier, refusals kept
    from analysis import revision_audit
    Path(a.results).mkdir(parents=True, exist_ok=True)
    revision_audit.main(a.results)
    out = write(a.results, analysis)
    print(f"wrote {a.results}: {out['summary_rows']} predictions in summary.md")
    if analysis['refused']:
        print(f"analysis refused: {_refusal_message(analysis['refused'])}", file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
