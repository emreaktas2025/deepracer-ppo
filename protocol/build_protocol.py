"""
Assemble protocol/protocol.yaml from committed inputs (Revision 8 spec §3, §0.6).
It refuses to build when any input is missing, when the ceiling search
verdict is 'blocked' (results/ceiling_gate_blocked.json exists), when the
learnability gate did not pass, or when every benchmark environment was
dropped. `--check` verifies that the committed file is exactly what the
inputs produce.

The real protocol/protocol.yaml is built and committed in Plan 4 Task 10,
not here -- this module only assembles the dict/text; it never runs against
results/ as part of this task's own test suite.

    python protocol/build_protocol.py [--check]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / 'deepracer'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from src.run_record import config_hash  # noqa: E402
from testbed.gates import THRESHOLDS, v8_config  # noqa: E402
from testbed.sweep import V8_CELL_EXTRAS  # noqa: E402


def cell_hash(fields: dict) -> str:
    return config_hash(fields)


def _load(results: Path, name: str) -> dict:
    p = results / name
    if not p.exists():
        raise SystemExit(f'protocol build refused: {p} is missing')
    return json.loads(p.read_text())


def build(results, repo=REPO) -> dict:
    results, repo = Path(results), Path(repo)

    if (results / 'ceiling_gate_blocked.json').exists():
        raise SystemExit('protocol build refused: ceiling gate blocked')

    adopted = _load(results, 'ceiling_gate_adopted.json')
    learn = _load(results, 'learnability_gate.json')
    if not learn.get('passed'):
        raise SystemExit('protocol build refused: learnability gate did not pass')
    power = _load(results, 'testbed_power.json')
    bench = _load(results, 'benchmark_gate.json')
    envs = {e: v['variant_used'] for e, v in bench.items() if not v.get('dropped')}
    if not envs:
        raise SystemExit('protocol build refused: every benchmark environment was dropped')
    dr_power = _load(results, 'deepracer_power.json')

    cells = yaml.safe_load((repo / 'pace' / 'cells.yaml').read_text())
    preds = yaml.safe_load((repo / 'protocol' / 'predictions.yaml').read_text())
    seeds = list(range(int(power['n'])))

    # Testbed grid ids and hashes come from testbed/sweep.py's V8_CELL_EXTRAS
    # (Plan 4 Task 8 controller ruling 1), never a copy hardcoded here. Each
    # cell's hash is over the defining TestbedConfig produced by v8_config
    # with the adopted overrides plus that cell's extra -- v8_config is
    # imported directly from testbed.gates, and the grid_v8_* functions
    # themselves are never called, so this never touches results/ a second
    # time or re-derives seeds from anywhere but `power` above.
    grids = {
        experiment: {
            cell_id: dict(
                extra=extra,
                hash=cell_hash(dataclasses.asdict(v8_config(**adopted['overrides'], **extra))),
            )
            for cell_id, extra in cell_extras.items()
        }
        for experiment, cell_extras in V8_CELL_EXTRAS.items()
    }

    from benchmarks.envs import ARMS
    from benchmarks.sweep import SEEDS as BENCH_SEEDS

    return {
        'testbed': dict(
            overrides=adopted['overrides'],
            overrides_hash=cell_hash(adopted['overrides']),
            budget=int(learn['budget']),
            seeds=seeds,
            grids=grids,
            margin=0.05,
            thresholds=THRESHOLDS,
            t5_predictions=adopted.get('t5_predictions'),
            t3_baseline='T2v8/k1',
            reference_check_ok=adopted.get('reference_check_ok'),
            max_class_over_reference=adopted.get('max_class_over_reference'),
            reference_check_by_inertia=adopted.get('reference_check_by_inertia'),
        ),
        'benchmarks': dict(
            envs=envs,
            arms=list(ARMS),
            seeds=list(BENCH_SEEDS),
            margin=0.05,
        ),
        'deepracer': dict(
            budget=int(cells['budget']), seeds=cells['seeds'], world=cells['world'],
            cells={c: dict(f, hash=cell_hash(f)) for c, f in cells['cells'].items()},
            bin_steps=30_000, plateau_band=[28, 42], escape_primary_mean=50,
            escape_secondary_rise=15, cell_escape_min=3, c_reproduce_min=4,
            family=['A', 'D', 'E', 'B', 'F'], d_equiv_a_margin_steps=10.0,
            geometry_procedure='analysis/geometry_prediction.py', geometry_tolerance=0.20,
            power=dr_power,
            significance=dict(method='Holm over one-sided bootstrap p-values',
                               family_alpha=0.05, mde_ci=0.98),
        ),
        'statistics': dict(n_boot=10_000, ci=0.95, rng_seed=0, equivalence='CI inside ±margin',
                           superiority='CI lower bound > 0', multiplicity='Holm within declared families'),
        'predictions': preds,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true')
    a = p.parse_args(argv)
    text = yaml.safe_dump(build(REPO / 'results'), sort_keys=True, allow_unicode=True)
    target = REPO / 'protocol' / 'protocol.yaml'
    if a.check:
        ok = target.exists() and target.read_text() == text
        print('protocol.yaml matches its inputs' if ok else 'protocol.yaml DIFFERS from its inputs')
        return 0 if ok else 1
    target.write_text(text)
    print(f'wrote {target}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
