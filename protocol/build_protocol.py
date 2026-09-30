"""
Assemble protocol/protocol.yaml from committed inputs (Revision 8 spec §3, §0.6).
It refuses to build when any input is missing, when the ceiling search
verdict is 'blocked' (results/ceiling_gate_blocked.json exists), when the
adopted ceiling gate records no t5_predictions (a failed reference check is
recorded, not refused), when the learnability gate did not pass, when the three testbed gate outputs fail
testbed.sweep.check_gate_inputs, when the benchmark gate does not cover
exactly the declared environments, or when every benchmark environment was
dropped. `--check` verifies that the committed file is exactly what the
inputs produce.

Every threshold this file records is imported from the analysis/testbed
module that actually applies it during confirmation, never retyped here --
that is what makes protocol.yaml a faithful record of what the confirmatory
analysis does, rather than a second, driftable copy of it (Plan 4 Task 8 fix
round 1).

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

from src.run_record import HYPER_PARAMS_FILE, config_hash, manifest_hparams  # noqa: E402
from testbed.gates import T5_ABSENT_GAP, T5_PRESENT_GAP, THRESHOLDS, v8_config  # noqa: E402
from testbed.sweep import V8_CELL_EXTRAS, check_gate_inputs  # noqa: E402

from analysis import stats  # noqa: E402
from analysis.benchmark_verdicts import MARGIN as BENCHMARK_MARGIN  # noqa: E402
from analysis.deepracer_power import CI as MDE_CI  # noqa: E402
from analysis.deepracer_verdicts import (  # noqa: E402
    BIN, C_REPRODUCE_MIN, CELL_ESCAPE_MIN, ENDPOINT_FRACTION, EQ_MARGIN_STEPS,
    ESCAPE_PRIMARY_MEAN, ESCAPE_SECONDARY_RISE, FAMILY, FAMILY_ALPHA as DR_FAMILY_ALPHA, MIN_FINAL_STEP,
    PLATEAU_BAND, PLATEAU_MAX_RISE, REQUIRED_SEEDS,
)
from analysis.geometry_prediction import GEOMETRY_TOLERANCE  # noqa: E402
from analysis.testbed_power import FAMILY_SIZE as TESTBED_POWER_FAMILY_SIZE  # noqa: E402
from analysis.testbed_v8_verdicts import (  # noqa: E402
    MARGIN as TESTBED_MARGIN, T3_BASELINE, T3_FAMILY, T3_FAMILY_ALPHA, T4_CI_QUANTILES,
    T4_MIN_CRASH_RATE, T4_N_BOOT, T4_SLOPE_BAND,
)
from benchmarks.envs import ARMS, ENV_SPECS  # noqa: E402
from benchmarks.sweep import EVAL_EPISODES as BENCH_EVAL_EPISODES, SEEDS as BENCH_SEEDS  # noqa: E402


def cell_hash(fields: dict) -> str:
    """
    The protocol's DeepRacer cell identity: `src.run_record.config_hash` over
    only the 4 `pace/cells.yaml` fields (`reward`, `stack_mode`, `num_frames`,
    `fix_dones`). This is deliberately narrower than a real run's manifest
    `config_hash`, which additionally covers the PPO hyperparameters
    (`learning_rate`, `ent_coef`, `gamma`, `gae_lambda`, `clip_coef`,
    `num_steps`, `num_epochs`, `minibatch_size`, `vf_coef`, `max_grad_norm`,
    `anneal_lr`) and `racing_line_world` (`deepracer/src/run.py`'s
    `manifest_config`). A protocol cell hash and a run manifest's
    `config_hash` are therefore never expected to be equal, even for runs of
    that same cell -- they hash different dictionaries through the same
    function.
    """
    return config_hash(fields)


def _load(results: Path, name: str) -> dict:
    p = results / name
    if not p.exists():
        raise SystemExit(f'protocol build refused: {p} is missing')
    return json.loads(p.read_text(encoding='utf-8'))


def build(results, repo=REPO) -> dict:
    results, repo = Path(results), Path(repo)

    if (results / 'ceiling_gate_blocked.json').exists():
        raise SystemExit('protocol build refused: ceiling gate blocked')

    adopted = _load(results, 'ceiling_gate_adopted.json')
    # T5's predictions are derived by the ceiling gate; without them T5 has no
    # registered prediction. A failed reference check is recorded, not refused
    # (spec §0.6: "reported with the gate").
    if not adopted.get('t5_predictions'):
        raise SystemExit('protocol build refused: ceiling_gate_adopted.json records no t5_predictions')
    learn = _load(results, 'learnability_gate.json')
    if not learn.get('passed'):
        raise SystemExit('protocol build refused: learnability gate did not pass')
    power = _load(results, 'testbed_power.json')
    # The same cross-provenance checks the v8 sweep applies before training
    # (dominance ceiling_rule, learnability ran on the adopted overrides and
    # its dominated sighted ceiling, power computed from that budget and
    # those overrides) -- imported, never copied (Plan 4 Task 9 ruling 7).
    check_gate_inputs(adopted, learn, power)
    bench = _load(results, 'benchmark_gate.json')
    if set(bench) != set(ENV_SPECS):
        raise SystemExit(
            'protocol build refused: benchmark_gate.json does not cover exactly '
            f'{sorted(ENV_SPECS)} (found {sorted(bench)})')
    envs = {e: v['variant_used'] for e, v in bench.items() if not v.get('dropped')}
    if not envs:
        raise SystemExit('protocol build refused: every benchmark environment was dropped')
    dr_power = _load(results, 'deepracer_power.json')

    cells = yaml.safe_load((repo / 'pace' / 'cells.yaml').read_text(encoding='utf-8'))
    preds = yaml.safe_load((repo / 'protocol' / 'predictions.yaml').read_text(encoding='utf-8'))
    # The PPO hyperparameters every DeepRacer manifest records, from the file
    # and key list src/run.py itself uses (src.run_record), never retyped.
    hparams = yaml.safe_load((repo / 'deepracer' / HYPER_PARAMS_FILE).read_text(encoding='utf-8'))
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

    return {
        'testbed': dict(
            overrides=adopted['overrides'],
            overrides_hash=cell_hash(adopted['overrides']),
            budget=int(learn['budget']),
            seeds=seeds,
            grids=grids,
            margin=TESTBED_MARGIN,
            # G1-G5: the instrument-validity thresholds already applied by the
            # ceiling gate that adopted `overrides` above. Kept as provenance,
            # not re-applied here.
            ceiling_gate_thresholds=THRESHOLDS,
            # The thresholds the T2-T5 confirmatory verdicts (analysis/
            # testbed_v8_verdicts.py) actually apply at analysis time.
            analysis_thresholds=dict(
                margin=TESTBED_MARGIN,
                t4_slope_band=list(T4_SLOPE_BAND),
                t4_min_crash_rate=T4_MIN_CRASH_RATE,
                t4_n_boot=T4_N_BOOT,
                t4_ci_quantiles=list(T4_CI_QUANTILES),
                t5_present_gap=T5_PRESENT_GAP,
                t5_absent_gap=T5_ABSENT_GAP,
            ),
            t5_predictions=adopted['t5_predictions'],
            t3_baseline=T3_BASELINE,
            reference_check_ok=adopted.get('reference_check_ok'),
            max_class_over_reference=adopted.get('max_class_over_reference'),
            reference_check_by_inertia=adopted.get('reference_check_by_inertia'),
        ),
        'benchmarks': dict(
            envs=envs,
            arms=list(ARMS),
            seeds=list(BENCH_SEEDS),
            margin=BENCHMARK_MARGIN,
            # What benchmarks/sweep.py's per-record provenance carries, per
            # env in use, imported from benchmarks.envs / benchmarks.sweep.
            budget={e: ENV_SPECS[e]['zoo']['n_timesteps'] for e in envs},
            zoo={e: ENV_SPECS[e]['zoo'] for e in envs},
            eval_episodes=BENCH_EVAL_EPISODES,
        ),
        'deepracer': dict(
            budget=int(cells['budget']), seeds=cells['seeds'], world=cells['world'],
            cells={c: dict(f, hash=cell_hash(f)) for c, f in cells['cells'].items()},
            ppo=manifest_hparams(hparams),
            bin_steps=BIN,
            plateau_band=list(PLATEAU_BAND),
            plateau_max_rise=PLATEAU_MAX_RISE,
            escape_primary_mean=ESCAPE_PRIMARY_MEAN,
            escape_secondary_rise=ESCAPE_SECONDARY_RISE,
            cell_escape_min=CELL_ESCAPE_MIN,
            c_reproduce_min=C_REPRODUCE_MIN,
            endpoint_fraction=ENDPOINT_FRACTION,
            min_final_step=MIN_FINAL_STEP,
            required_seeds=REQUIRED_SEEDS,
            family=list(FAMILY),
            d_equiv_a_margin_steps=EQ_MARGIN_STEPS,
            geometry_procedure='analysis/geometry_prediction.py',
            geometry_tolerance=GEOMETRY_TOLERANCE,
            power=dr_power,
            significance=dict(method='Holm over one-sided bootstrap p-values',
                               family_alpha=DR_FAMILY_ALPHA, mde_ci=MDE_CI),
        ),
        'statistics': dict(
            n_boot=stats.N_BOOT, ci=stats.CI, rng_seed=stats.RNG_SEED,
            # Three-way clause labels and their combination (final review I1).
            superiority=stats.LABEL_RULES['superiority'],
            equivalence=stats.LABEL_RULES['equivalence'],
            prediction=stats.LABEL_RULES['prediction'],
            # The only Holm families; everything else is intersection-union (I2, I3).
            multiplicity=dict(
                method=stats.LABEL_RULES['holm_family'],
                families=dict(
                    deepracer=dict(members=list(FAMILY), versus='C', one_sided_alpha=DR_FAMILY_ALPHA),
                    testbed_T3=dict(members=list(T3_FAMILY), versus=T3_BASELINE,
                                    one_sided_alpha=T3_FAMILY_ALPHA),
                ),
                single_comparisons=stats.LABEL_RULES['single_comparison'],
                other_predictions=stats.LABEL_RULES['other_predictions'],
                testbed_power_family_size=TESTBED_POWER_FAMILY_SIZE,
                testbed_power_note=(f'testbed seeds are sized at family {TESTBED_POWER_FAMILY_SIZE}, '
                                    f'conservative relative to the T3 family of {len(T3_FAMILY)}'),
            ),
        ),
        'predictions': preds,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true')
    a = p.parse_args(argv)
    text = yaml.safe_dump(build(REPO / 'results', REPO), sort_keys=True, allow_unicode=True)
    target = REPO / 'protocol' / 'protocol.yaml'
    if a.check:
        ok = target.exists() and target.read_text(encoding='utf-8') == text
        print('protocol.yaml matches its inputs' if ok else 'protocol.yaml DIFFERS from its inputs')
        return 0 if ok else 1
    target.write_text(text, encoding='utf-8')
    print(f'wrote {target}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
