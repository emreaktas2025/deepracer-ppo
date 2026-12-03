"""
Tests for `analysis/all.py` (Plan 4 Task 9): the one command that regenerates
every result from raw run records plus the frozen protocol/protocol.yaml, and
refuses any run that does not match the pre-registration.

Every test runs against tmp directories and a fixture protocol dict; nothing
here reads or writes the real results/, sweeps/ or protocol/protocol.yaml.
"""
import csv
import dataclasses
import json
from pathlib import Path

import pytest
import yaml

import analysis.all as aa
from protocol.build_protocol import cell_hash
from benchmarks.envs import ARMS, ENV_SPECS
from benchmarks.sweep import EVAL_EPISODES, _provenance as bench_provenance
from src.run_record import manifest_hparams

ROOT = Path(__file__).resolve().parents[1]
OVERRIDES = dict(speed_noise_sigma=0.02, mean_corner_spacing=40.0, num_rays=52)
TB_BUDGET = 1_000_000
TB_SEEDS = [0, 1, 2, 3, 4]
DR_CELLS = yaml.safe_load((ROOT / 'pace' / 'cells.yaml').read_text())
PPO = yaml.safe_load((ROOT / 'deepracer' / 'configs' / 'hyper_params.yaml').read_text())
FIXTURE_SHA = 'f' * 40            # a session git_sha the fake git treats as descending from prereg-v8


def _no_deviations(tmp_path):
    """An empty deviations log. These tests exercise other behaviour; the
    real protocol/deviations.yaml records the geometry input after the freeze
    (commit 30f3ea3), which would make every geometry-less fixture refuse."""
    p = tmp_path / 'no_deviations.yaml'
    p.write_text('[]\n', encoding='utf-8')
    return p


@pytest.fixture(autouse=True)
def _fake_git(monkeypatch):
    # Every DeepRacer run's session git_sha is checked with `git merge-base
    # --is-ancestor prereg-v8 <sha>` (final review I5); answer it with the fake.
    monkeypatch.setattr(aa.subprocess, 'run', _git())


# ---------------------------------------------------------------- fixtures

def _testbed_section():
    from testbed.gates import v8_config
    from testbed.sweep import V8_CELL_EXTRAS
    grids = {exp: {cid: dict(extra=extra,
                             hash=cell_hash(dataclasses.asdict(v8_config(**OVERRIDES, **extra))))
                   for cid, extra in cells.items()}
             for exp, cells in V8_CELL_EXTRAS.items()}
    return dict(overrides=OVERRIDES, budget=TB_BUDGET, seeds=list(TB_SEEDS), grids=grids,
                t5_predictions={'0.0': 'absent', '0.75': 'descriptive', '0.96': 'present'},
                t3_baseline='T2v8/k1')


def _protocol(**sections):
    p = dict(
        testbed=_testbed_section(),
        benchmarks=dict(envs={'CartPole-v1': 'zoo'}, arms=list(ARMS), seeds=[0, 1, 2],
                        budget={'CartPole-v1': ENV_SPECS['CartPole-v1']['zoo']['n_timesteps']},
                        zoo={'CartPole-v1': json.loads(json.dumps(ENV_SPECS['CartPole-v1']['zoo']))},
                        eval_episodes=EVAL_EPISODES),
        deepracer=dict(budget=DR_CELLS['budget'], world=DR_CELLS['world'], seeds=DR_CELLS['seeds'],
                       cells={c: dict(f, hash=cell_hash(f)) for c, f in DR_CELLS['cells'].items()},
                       ppo=manifest_hparams(PPO)),
        predictions=yaml.safe_load((ROOT / 'protocol' / 'predictions.yaml').read_text(encoding='utf-8')),
    )
    p.update(sections)
    return p


def _tb_record(exp, cell, seed, nd=0.5, **changes):
    from testbed.gates import v8_config
    from testbed.sweep import V8_CELL_EXTRAS
    cfg = json.loads(json.dumps(dataclasses.asdict(v8_config(**OVERRIDES, **V8_CELL_EXTRAS[exp][cell]))))
    rec = dict(experiment=exp, sweep_dir=exp, cell_id=cell, seed=seed, config=cfg, budget=TB_BUDGET,
               normalized_distance=nd, crash_rate_final_window=0.5,
               mean_crash_position_final_window=float(seed))
    rec.update(changes)
    return rec


def _write_tb(root, exp, cells=None, seeds=TB_SEEDS, nd=None):
    from testbed.sweep import V8_CELL_EXTRAS
    d = root / exp
    d.mkdir(parents=True, exist_ok=True)
    for cell in (cells or V8_CELL_EXTRAS[exp]):
        for s in seeds:
            value = nd(cell, s) if nd else 0.5
            (d / f'{cell}__seed{s}.json').write_text(json.dumps(_tb_record(exp, cell, s, value)))
    return d


def _bench_record(env, arm, seed, variant='zoo', ret=1.0):
    return dict(final_window_return=ret, eval_return=ret, episodes=10,
                provenance=bench_provenance(env, arm, seed, variant))


def _write_bench(root, protocol, env='CartPole-v1', skip=None, ret=None):
    root.mkdir(parents=True, exist_ok=True)
    for arm in protocol['benchmarks']['arms']:
        for s in protocol['benchmarks']['seeds']:
            if skip == (arm, s):
                continue
            r = ret(arm, s) if ret else 100.0 + s
            (root / f'{env}__{arm}__seed{s}.json').write_text(json.dumps(_bench_record(env, arm, s, ret=r)))


def _manifest(cell, seed, **config_changes):
    cfg = dict(DR_CELLS['cells'][cell], seed=seed, total_timesteps=DR_CELLS['budget'], obs_dim=256,
               racing_line_world=None, **manifest_hparams(PPO))
    cfg.update(config_changes)
    session = dict(start_step=0, last_step=DR_CELLS['budget'], sps=100.0, host='atl1', cpu='x',
                   git_sha=FIXTURE_SHA, slurm_job='1', started_at='2026-10-10T00:00:00')
    return dict(config=cfg, config_hash='x' * 16, sessions=[session], completed=True)


def _write_dr_run(root, cell, seed, length=35, world=None, manifest=None, last_step=700_000,
                  dirname=None):
    d = root / (dirname or f'{cell}_seed{seed}')
    (d / 'configs').mkdir(parents=True)
    (d / 'manifest.json').write_text(json.dumps(manifest or _manifest(cell, seed)))
    (d / 'configs' / 'environment_params.yaml').write_text(
        yaml.safe_dump(dict(WORLD_NAME=world or DR_CELLS['world'], NUMBER_OF_BOT_CARS='0')))
    with open(d / 'episodes.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['global_step', 'update', 'length', 'ret', 'progress', 'terminated',
                    'truncated', 'is_offtrack'])
        for step in range(1000, last_step + 1, 1000):
            w.writerow([step, step // 1000, length, 1.0, 10.0, 1, 0, 1])
    return d


def _run(tmp_path, protocol, deviations=(), **roots):
    dev = tmp_path / 'deviations.yaml'
    if not dev.exists():
        dev.write_text(yaml.safe_dump(list(deviations)), encoding='utf-8')
    kw = dict(testbed_root=tmp_path / 'tb', bench_root=tmp_path / 'bench',
              deepracer_root=tmp_path / 'dr', geometry=tmp_path / 'geometry_prediction.json',
              deviations=dev)
    kw.update(roots)
    out = tmp_path / 'out'
    return aa.run(results=out, protocol=protocol, **kw), out


def _summary(out):
    rows = {}
    for line in (out / 'summary.md').read_text(encoding='utf-8').splitlines()[2:]:
        if not line.strip():
            break                                   # the prediction table ends at the first blank line
        cells = [c.strip() for c in line.strip('|').split('|')]
        rows[cells[0]] = cells[1]
    return rows


# ------------------------------------------------------ DeepRacer run check

def test_refuses_a_run_whose_cell_fields_do_not_match_the_protocol():
    protocol = _protocol()
    manifest = _manifest('C', 0, reward='v2')
    with pytest.raises(SystemExit, match='C_seed0'):
        aa.check_deepracer_run('C', manifest, protocol, world=DR_CELLS['world'])


def test_accepts_a_matching_run():
    protocol = _protocol()
    assert aa.check_deepracer_run('C', _manifest('C', 3), protocol, world=DR_CELLS['world']) == 3


def test_the_seed_in_the_message_comes_from_the_manifest():
    protocol = _protocol()
    with pytest.raises(SystemExit, match='C_seed3'):
        aa.check_deepracer_run('C', _manifest('C', 3, num_frames=4), protocol, world=DR_CELLS['world'])


def test_compares_against_the_frozen_stored_hash():
    # The stored hash is what was frozen; a protocol entry whose fields no
    # longer reproduce it has been edited after the freeze.
    protocol = _protocol()
    protocol['deepracer']['cells']['C']['hash'] = 'abc'
    with pytest.raises(SystemExit, match='C.*not self-consistent'):
        aa.check_deepracer_run('C', _manifest('C', 0), protocol, world=DR_CELLS['world'])
    protocol = _protocol()
    protocol['deepracer']['cells']['C']['reward'] = 'v2'      # fields edited, hash kept
    with pytest.raises(SystemExit, match='not self-consistent'):
        aa.check_deepracer_run('C', _manifest('C', 0, reward='v2'), protocol, world=DR_CELLS['world'])


@pytest.mark.parametrize('changes,world,match', [
    (dict(total_timesteps=500_000), None, 'budget'),
    (dict(total_timesteps=None), None, 'budget'),
    ({}, 'Other_track', 'world'),
    ({}, '', 'world'),
    (dict(seed=7), None, 'seed'),
    (dict(seed=None), None, 'seed'),
])
def test_refuses_budget_world_or_seed_outside_the_protocol(changes, world, match):
    protocol = _protocol()
    w = DR_CELLS['world'] if world is None else (world or None)
    manifest = _manifest('C', 0)
    manifest['config'].update(changes)
    with pytest.raises(SystemExit, match=match):
        aa.check_deepracer_run('C', manifest, protocol, world=w)


def test_refuses_a_cell_the_protocol_does_not_declare():
    with pytest.raises(SystemExit, match='Z_seed0'):
        aa.check_deepracer_run('Z', _manifest('C', 0), _protocol(), world=DR_CELLS['world'])


def test_run_refuses_a_mismatching_deepracer_run_dir_before_any_verdict(tmp_path):
    protocol = _protocol()
    for s in DR_CELLS['seeds']:
        _write_dr_run(tmp_path / 'dr', 'C', s,
                      manifest=_manifest('C', s, fix_dones=True) if s == 2 else None)
    with pytest.raises(SystemExit, match='C_seed2'):
        _run(tmp_path, protocol)
    dv = json.loads((tmp_path / 'out' / 'deepracer_verdicts.json').read_text(encoding='utf-8'))
    assert set(dv) == {'refused'} and 'C_seed2' in dv['refused']      # no verdict for a refused tier


def test_run_refuses_a_run_dir_whose_name_disagrees_with_its_manifest(tmp_path):
    protocol = _protocol()
    _write_dr_run(tmp_path / 'dr', 'C', 1, dirname='C_seed0')
    with pytest.raises(SystemExit, match='C_seed0'):
        _run(tmp_path, protocol)


def test_run_refuses_a_run_dir_without_its_recorded_world(tmp_path):
    protocol = _protocol()
    d = _write_dr_run(tmp_path / 'dr', 'C', 0)
    (d / 'configs' / 'environment_params.yaml').rename(d / 'configs' / 'moved.yaml')
    with pytest.raises(SystemExit, match='world'):
        _run(tmp_path, protocol)


def test_run_refuses_a_cell_without_every_protocol_seed(tmp_path):
    protocol = _protocol()
    for s in DR_CELLS['seeds'][:-1]:
        _write_dr_run(tmp_path / 'dr', 'C', s)
    with pytest.raises(SystemExit, match='C'):
        _run(tmp_path, protocol)


def test_run_refuses_a_run_that_stopped_early(tmp_path):
    protocol = _protocol()
    for s in DR_CELLS['seeds']:
        _write_dr_run(tmp_path / 'dr', 'C', s, last_step=600_000 if s == 4 else 700_000)
    with pytest.raises(SystemExit, match='C_seed4'):
        _run(tmp_path, protocol)


def test_partial_deepracer_cells_give_cell_verdicts_but_no_hypotheses(tmp_path):
    protocol = _protocol()
    for s in DR_CELLS['seeds']:
        _write_dr_run(tmp_path / 'dr', 'C', s, length=35)
        _write_dr_run(tmp_path / 'dr', 'P', s, length=60)
    _run(tmp_path, protocol)
    dv = json.loads((tmp_path / 'out' / 'deepracer_verdicts.json').read_text(encoding='utf-8'))
    assert dv['verdicts']['C']['reproduces'] and dv['verdicts']['P']['escapes']
    assert 'hypotheses' not in dv
    rows = _summary(tmp_path / 'out')
    assert rows['deepracer H_obs'] == 'not yet run'
    assert rows['deepracer none'] == 'not yet run'
    assert rows['deepracer geometry'] == 'not yet run'          # no geometry prediction file


def test_all_deepracer_cells_give_hypotheses_and_geometry(tmp_path):
    protocol = _protocol()
    lengths = dict(C=35, P=60, A=60, D=60, E=35, B=35, F=35)   # H_obs as predicted
    for cell, length in lengths.items():
        for s in DR_CELLS['seeds']:
            _write_dr_run(tmp_path / 'dr', cell, s, length=length)
    (tmp_path / 'geometry_prediction.json').write_text(json.dumps(dict(predicted_steps=34.0)))
    _run(tmp_path, protocol, deviations=[_arrived(34.0)])
    rows = _summary(tmp_path / 'out')
    assert rows['deepracer H_obs'] == 'confirmed'
    assert rows['deepracer H_reward'] == 'refuted'
    assert rows['deepracer H_dones'] == 'refuted'
    assert rows['deepracer none'] == 'refuted'
    assert rows['deepracer geometry'] == 'confirmed'            # |35 - 34| <= 0.2 * 34
    dv = json.loads((tmp_path / 'out' / 'deepracer_verdicts.json').read_text(encoding='utf-8'))
    assert set(dv['hypotheses']) == {'H_obs', 'H_reward', 'H_capacity', 'H_dones', 'none'}
    assert dv['geometry']['observed_c_iqm'] == 35.0


def test_deepracer_hypotheses_are_not_testable_when_the_gates_fail(tmp_path):
    protocol = _protocol()
    for cell in DR_CELLS['cells']:
        for s in DR_CELLS['seeds']:
            _write_dr_run(tmp_path / 'dr', cell, s, length=60 if cell != 'P' else 35)  # C escapes
    _run(tmp_path, protocol)
    rows = _summary(tmp_path / 'out')
    for h in ('H_obs', 'H_reward', 'H_capacity', 'H_dones', 'none'):
        assert rows[f'deepracer {h}'] == 'not testable'


def test_gates_failing_marks_every_clause_descriptive_in_verdicts_and_summary(tmp_path):
    protocol = _protocol()
    for cell in DR_CELLS['cells']:
        for s in DR_CELLS['seeds']:
            _write_dr_run(tmp_path / 'dr', cell, s, length=60 if cell != 'P' else 35)  # C, P both fail
    _run(tmp_path, protocol)
    dv = json.loads((tmp_path / 'out' / 'deepracer_verdicts.json').read_text(encoding='utf-8'))
    assert not dv['verdicts']['gates_pass']
    clause_labels = {label for h in dv['hypotheses'].values() for label in
                     (c['label'] for c in h['clauses'].values())}
    assert clause_labels == {'descriptive'}
    text = (tmp_path / 'out' / 'summary.md').read_text(encoding='utf-8')
    clauses_section = text.split('## Clauses', 1)[1]
    for line in clauses_section.splitlines():
        if line.startswith('| deepracer '):
            cells = [c.strip() for c in line.strip('|').split('|')]
            assert cells[2] == 'descriptive', line


# ------------------------------------------------------------- testbed gate

def test_testbed_gate_accepts_a_complete_experiment(tmp_path):
    protocol = _protocol()
    d = _write_tb(tmp_path / 'tb', 'T2v8')
    recs = aa.check_testbed_experiment('T2v8', d, protocol)
    assert set(recs) == {'k1', 'k2', 'k3', 'k4'}
    assert [r['seed'] for r in recs['k1']] == TB_SEEDS


def _mutate(path, **changes):
    rec = json.loads(path.read_text())
    rec.update(changes)
    path.write_text(json.dumps(rec))


@pytest.mark.parametrize('changes', [
    dict(config=dict(_tb_record('T2v8', 'k2', 0)['config'])),      # k2's config in a k1 file
    dict(budget=TB_BUDGET // 2),
    dict(budget=None),
])
def test_testbed_gate_refuses_a_record_off_the_protocol(tmp_path, changes):
    protocol = _protocol()
    d = _write_tb(tmp_path / 'tb', 'T2v8')
    _mutate(d / 'k1__seed3.json', **changes)
    with pytest.raises(SystemExit, match='k1__seed3.json'):
        aa.check_testbed_experiment('T2v8', d, protocol)


def test_testbed_gate_refuses_a_changed_config_field(tmp_path):
    protocol = _protocol()
    d = _write_tb(tmp_path / 'tb', 'T2v8')
    cfg = _tb_record('T2v8', 'k1', 0)['config']
    _mutate(d / 'k1__seed0.json', config=dict(cfg, inertia=0.9))
    with pytest.raises(SystemExit, match='k1__seed0.json'):
        aa.check_testbed_experiment('T2v8', d, protocol)


def test_testbed_gate_refuses_a_record_whose_name_disagrees_with_its_contents(tmp_path):
    protocol = _protocol()
    d = _write_tb(tmp_path / 'tb', 'T2v8')
    _mutate(d / 'k1__seed3.json', seed=4)
    with pytest.raises(SystemExit, match='k1__seed3.json'):
        aa.check_testbed_experiment('T2v8', d, protocol)


def test_testbed_gate_refuses_an_incomplete_or_unknown_cell(tmp_path):
    protocol = _protocol()
    d = _write_tb(tmp_path / 'tb', 'T2v8', cells=['k1', 'k2', 'k3', 'k4'], seeds=TB_SEEDS[:-1])
    with pytest.raises(SystemExit, match='T2v8/k1'):
        aa.check_testbed_experiment('T2v8', d, protocol)

    d = _write_tb(tmp_path / 'tb2', 'T2v8', cells=['k1', 'k2', 'k3'])
    with pytest.raises(SystemExit, match='T2v8/k4'):
        aa.check_testbed_experiment('T2v8', d, protocol)

    d = _write_tb(tmp_path / 'tb3', 'T2v8')
    (d / 'k1__seed9.json').write_text(json.dumps(_tb_record('T2v8', 'k1', 9)))
    with pytest.raises(SystemExit, match='T2v8/k1'):
        aa.check_testbed_experiment('T2v8', d, protocol)

    d = _write_tb(tmp_path / 'tb4', 'T2v8')
    (d / 'k9__seed0.json').write_text(json.dumps(_tb_record('T2v8', 'k1', 0, cell_id='k9')))
    with pytest.raises(SystemExit, match='k9__seed0.json'):
        aa.check_testbed_experiment('T2v8', d, protocol)


def test_testbed_gate_refuses_a_present_but_empty_experiment_dir(tmp_path):
    protocol = _protocol()
    (tmp_path / 'tb' / 'T2v8').mkdir(parents=True)
    with pytest.raises(SystemExit, match='T2v8'):
        _run(tmp_path, protocol)


def test_run_writes_testbed_verdicts_for_present_experiments(tmp_path):
    protocol = _protocol()
    _write_tb(tmp_path / 'tb', 'T2v8', nd=lambda c, s: {'k1': 0.3}.get(c, 0.8) + 0.001 * s)
    _run(tmp_path, protocol)
    tv = json.loads((tmp_path / 'out' / 'testbed_verdicts.json').read_text(encoding='utf-8'))
    assert set(tv) == {'T2v8'} and tv['T2v8']['prediction_holds'] is True
    rows = _summary(tmp_path / 'out')
    assert rows['testbed T2'] == 'confirmed'
    assert rows['testbed T3'] == rows['testbed T4'] == rows['testbed T5'] == 'not yet run'


def test_t3_gets_t2v8s_k1_cell_as_its_baseline(tmp_path, monkeypatch):
    from analysis import testbed_v8_verdicts as tv
    protocol = _protocol()
    _write_tb(tmp_path / 'tb', 'T2v8')
    _write_tb(tmp_path / 'tb', 'T3v8')
    seen = {}

    def fake_t3(records, rng, k1_records=None):
        seen['k1'] = k1_records
        return dict(prediction_holds=False, label='refuted', clauses={})
    monkeypatch.setattr(tv, 't2', lambda records, rng: dict(prediction_holds=True, label='confirmed', clauses={}))
    monkeypatch.setattr(tv, 't3', fake_t3)
    _run(tmp_path, protocol)
    assert [r['cell_id'] for r in seen['k1']] == ['k1'] * len(TB_SEEDS)
    assert [r['experiment'] for r in seen['k1']] == ['T2v8'] * len(TB_SEEDS)
    assert _summary(tmp_path / 'out')['testbed T3'] == 'refuted'


def test_t3_without_t2v8_is_refused(tmp_path):
    protocol = _protocol()
    _write_tb(tmp_path / 'tb', 'T3v8')
    with pytest.raises(SystemExit, match='T2v8'):
        _run(tmp_path, protocol)


def test_t4_not_testable_and_t5_uses_the_protocols_predictions(tmp_path, monkeypatch):
    from analysis import testbed_v8_verdicts as tv
    protocol = _protocol()
    _write_tb(tmp_path / 'tb', 'T4v8')
    _write_tb(tmp_path / 'tb', 'T5v8')
    seen = {}
    monkeypatch.setattr(tv, 't4', lambda records, rng: dict(status='not testable', min_arm_crash_rate=0.0,
                                                            label='not testable', clauses={}))
    monkeypatch.setattr(tv, 't5', lambda records, preds, rng: seen.setdefault('p', preds) and
                        dict(prediction_holds=True, label='confirmed', clauses={}))
    _run(tmp_path, protocol)
    rows = _summary(tmp_path / 'out')
    assert rows['testbed T4'] == 'not testable' and rows['testbed T5'] == 'confirmed'
    assert seen['p'] == protocol['testbed']['t5_predictions']


# ----------------------------------------------------------- benchmark gate

def test_benchmark_gate_accepts_a_complete_env_and_writes_verdicts(tmp_path):
    protocol = _protocol()
    _write_bench(tmp_path / 'bench', protocol)
    _run(tmp_path, protocol)
    bv = json.loads((tmp_path / 'out' / 'benchmark_verdicts.json').read_text(encoding='utf-8'))
    assert set(bv) == {'CartPole-v1'} and 'prediction_holds' in bv['CartPole-v1']
    assert _summary(tmp_path / 'out')['benchmarks CartPole-v1'] in ('confirmed', 'refuted', 'inconclusive')


def test_benchmark_gate_refuses_an_env_outside_the_protocol(tmp_path):
    protocol = _protocol()
    _write_bench(tmp_path / 'bench', protocol)
    _write_bench(tmp_path / 'bench', protocol, env='Acrobot-v1')
    with pytest.raises(SystemExit, match='Acrobot-v1'):
        _run(tmp_path, protocol)


def test_benchmark_gate_refuses_another_variant(tmp_path):
    protocol = _protocol()
    _write_bench(tmp_path / 'bench', protocol)
    p = tmp_path / 'bench' / 'CartPole-v1__full__seed1.json'
    rec = json.loads(p.read_text())
    rec['provenance']['variant'] = 'rewnorm'
    p.write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match='CartPole-v1__full__seed1.json'):
        _run(tmp_path, protocol)


def test_benchmark_gate_refuses_a_missing_arm_seed(tmp_path):
    protocol = _protocol()
    _write_bench(tmp_path / 'bench', protocol, skip=('masked_k2', 2))
    with pytest.raises(SystemExit, match='CartPole-v1'):
        _run(tmp_path, protocol)


def test_benchmark_gate_refuses_a_name_that_disagrees_with_its_provenance(tmp_path):
    protocol = _protocol()
    _write_bench(tmp_path / 'bench', protocol)
    p = tmp_path / 'bench' / 'CartPole-v1__full__seed1.json'
    rec = json.loads(p.read_text())
    rec['provenance']['seed'] = 2
    p.write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match='CartPole-v1__full__seed1.json'):
        _run(tmp_path, protocol)


# ------------------------------------------------------------------ summary

def test_summary_lists_not_yet_run_when_there_is_no_data(tmp_path):
    out = aa.run(results=tmp_path, protocol={'predictions': {'testbed': {'T2': 'x'}, 'benchmarks': 'y',
                                                             'deepracer': {'H_obs': 'z'}}},
                 testbed_root=tmp_path / 'none', bench_root=tmp_path / 'none', deepracer_root=tmp_path / 'none',
                 geometry=tmp_path / 'none' / 'geometry_prediction.json',
                 deviations=_no_deviations(tmp_path))
    text = (tmp_path / 'summary.md').read_text(encoding='utf-8')
    assert 'not yet run' in text and out['summary_rows'] >= 3


def test_summary_has_a_row_for_every_registered_prediction(tmp_path):
    protocol = _protocol()
    out, res = _run(tmp_path, protocol)
    rows = _summary(res)
    preds = protocol['predictions']
    expected = ({f'testbed {k}' for k in preds['testbed']} | {f'deepracer {k}' for k in preds['deepracer']}
                | {f"benchmarks {e}" for e in protocol['benchmarks']['envs']})
    assert set(rows) == expected
    assert {'deepracer none', 'deepracer geometry'} <= set(rows)
    assert set(rows.values()) == {'not yet run'} and out['summary_rows'] == len(expected)
    text = (res / 'summary.md').read_text(encoding='utf-8')
    assert preds['deepracer']['geometry'] in text                 # verbatim, utf-8 (±)
    assert not list(res.glob('*.tmp'))


def test_a_registered_prediction_without_an_evaluator_is_refused(tmp_path):
    protocol = _protocol()
    protocol['predictions']['deepracer']['H_new'] = 'something'
    with pytest.raises(SystemExit, match='H_new'):
        _run(tmp_path, protocol)


# --------------------------------------------------------------------- main

def test_main_refuses_when_protocol_yaml_is_missing_or_stale(tmp_path, monkeypatch):
    import protocol.build_protocol as bp
    monkeypatch.setattr(bp, 'main', lambda argv=None: 1)
    with pytest.raises(SystemExit, match='protocol.yaml'):
        aa.main(['--results', str(tmp_path / 'out')])
    assert not (tmp_path / 'out').exists()


def test_main_end_to_end_against_a_tmp_repo(tmp_path, monkeypatch):
    # A freshly built protocol.yaml in a tmp repo tree (bp.REPO patched), then
    # the one command with every data root empty: it checks the protocol,
    # writes the revision audit into --results, and a summary of not-yet-run rows.
    import protocol.build_protocol as bp
    from tests.test_build_protocol import _write_repo_tree
    repo = tmp_path / 'repo'
    (repo / 'results').mkdir(parents=True)
    _write_repo_tree(repo, repo / 'results')
    monkeypatch.setattr(bp, 'REPO', repo)
    monkeypatch.setattr(aa.subprocess, 'run', _git(tag=''))        # before the freeze
    assert bp.main([]) == 0
    out = tmp_path / 'out'
    empty = tmp_path / 'empty'
    assert aa.main(['--results', str(out), '--testbed-root', str(empty), '--bench-root', str(empty),
                    '--deepracer-root', str(empty), '--geometry', str(empty / 'g.json'),
                    '--deviations', str(_no_deviations(tmp_path))]) == 0
    assert (out / 'revision_audit.csv').read_text(encoding='utf-8').startswith('revision,')
    rows = _summary(out)
    assert rows and set(rows.values()) == {'not yet run'}
    assert not list(out.glob('*.tmp'))

    target = repo / 'protocol' / 'protocol.yaml'
    target.write_text(target.read_text(encoding='utf-8') + '# tampered\n', encoding='utf-8')
    with pytest.raises(SystemExit, match='protocol.yaml'):
        aa.main(['--results', str(out), '--testbed-root', str(empty), '--bench-root', str(empty),
                 '--deepracer-root', str(empty), '--geometry', str(empty / 'g.json'),
                 '--deviations', str(_no_deviations(tmp_path))])


def test_default_data_roots_are_the_writers_own():
    import benchmarks.sweep as bsweep
    import testbed.sweep as tsweep
    assert aa.TESTBED_ROOT == tsweep.SWEEP_DIR
    assert tsweep.result_path('T2v8', 'k1', 0) == aa.TESTBED_ROOT / 'T2v8' / 'k1__seed0.json'
    assert aa.BENCH_ROOT == bsweep.RAW
    assert aa.GEOMETRY == ROOT / 'results' / 'geometry_prediction.json'


# ============================================================ fix round 1

import subprocess  # noqa: E402

_REAL_RUN = subprocess.run


def _git(tag='prereg-v8\n', shown=None, show_rc=0, descendants=(FIXTURE_SHA,), merge_base_rc=1):
    """A fake subprocess.run for `git tag --list`, `git show <tag>:protocol/protocol.yaml` and
    `git merge-base --is-ancestor prereg-v8 <sha>` (0 for `descendants`, else `merge_base_rc`);
    every other command (the revision audit's read-only `git log`) runs for real."""
    def fake_run(cmd, **kw):
        if cmd[:2] == ['git', 'log']:
            return _REAL_RUN(cmd, **kw)
        if cmd[:3] == ['git', 'merge-base', '--is-ancestor']:
            assert cmd[3] == 'prereg-v8'
            return subprocess.CompletedProcess(cmd, 0 if cmd[4] in descendants else merge_base_rc,
                                               stdout='', stderr='')
        if cmd[:3] == ['git', 'tag', '--list']:
            return subprocess.CompletedProcess(cmd, 0, stdout=tag, stderr='')
        if cmd[:2] == ['git', 'show']:
            assert cmd[2] == 'prereg-v8:protocol/protocol.yaml'
            return subprocess.CompletedProcess(cmd, show_rc, stdout=shown or b'', stderr=b'')
        raise AssertionError(f'unexpected command {cmd}')
    return fake_run


# item 1: frozen means the tag

def test_frozen_check_passes_when_protocol_yaml_is_the_tagged_one(tmp_path, monkeypatch):
    target = tmp_path / 'protocol.yaml'
    target.write_bytes(b'frozen: 1\n')
    monkeypatch.setattr(aa.subprocess, 'run', _git(shown=b'frozen: 1\n'))
    aa.check_frozen(target, data_present=True)


@pytest.mark.parametrize('shown,rc', [(b'frozen: 2\n', 0), (b'', 128)])
def test_frozen_check_refuses_a_protocol_yaml_other_than_the_tagged_one(tmp_path, monkeypatch, shown, rc):
    target = tmp_path / 'protocol.yaml'
    target.write_bytes(b'frozen: 1\n')
    monkeypatch.setattr(aa.subprocess, 'run', _git(shown=shown, show_rc=rc))
    with pytest.raises(SystemExit, match='prereg-v8'):
        aa.check_frozen(target, data_present=False)


def test_frozen_check_without_the_tag_refuses_only_when_outcome_data_exists(tmp_path, monkeypatch):
    target = tmp_path / 'protocol.yaml'
    target.write_bytes(b'x: 1\n')
    monkeypatch.setattr(aa.subprocess, 'run', _git(tag=''))
    aa.check_frozen(target, data_present=False)
    with pytest.raises(SystemExit, match='prereg-v8'):
        aa.check_frozen(target, data_present=True)


def test_outcome_data_presence_covers_every_tier(tmp_path):
    roots = dict(testbed_root=tmp_path / 'tb', bench_root=tmp_path / 'bench', deepracer_root=tmp_path / 'dr')
    assert not aa.outcome_data_present(**roots)
    (tmp_path / 'tb' / 'T4v8').mkdir(parents=True)
    assert aa.outcome_data_present(**roots)
    (tmp_path / 'tb' / 'T4v8').rename(tmp_path / 'tb' / 'moved')
    (tmp_path / 'bench').mkdir()
    (tmp_path / 'bench' / 'CartPole-v1__full__seed0.json').write_text('{}')
    assert aa.outcome_data_present(**roots)
    (tmp_path / 'bench' / 'CartPole-v1__full__seed0.json').rename(tmp_path / 'bench' / 'x.txt')
    _write_dr_run(tmp_path / 'dr', 'C', 0)
    assert aa.outcome_data_present(**roots)


def _main_args(out, tb, bench, dr, geometry, deviations):
    return ['--results', str(out), '--testbed-root', str(tb), '--bench-root', str(bench),
            '--deepracer-root', str(dr), '--geometry', str(geometry), '--deviations', str(deviations)]


def _tmp_repo(tmp_path, monkeypatch):
    import protocol.build_protocol as bp
    from tests.test_build_protocol import _write_repo_tree
    repo = tmp_path / 'repo'
    (repo / 'results').mkdir(parents=True)
    _write_repo_tree(repo, repo / 'results')
    monkeypatch.setattr(bp, 'REPO', repo)
    monkeypatch.setattr(aa.subprocess, 'run', _git(tag=''))
    assert bp.main([]) == 0
    return repo


def test_main_refuses_outcome_data_before_the_tag(tmp_path, monkeypatch):
    _tmp_repo(tmp_path, monkeypatch)
    (tmp_path / 'tb' / 'T2v8').mkdir(parents=True)
    with pytest.raises(SystemExit, match='prereg-v8'):
        aa.main(_main_args(tmp_path / 'out', tmp_path / 'tb', tmp_path / 'e', tmp_path / 'e',
                           tmp_path / 'e' / 'g.json', _no_deviations(tmp_path)))
    assert not (tmp_path / 'out' / 'revision_audit.csv').exists()


def test_main_refuses_a_rebuilt_protocol_that_is_not_the_tagged_one(tmp_path, monkeypatch):
    repo = _tmp_repo(tmp_path, monkeypatch)
    tagged = (repo / 'protocol' / 'protocol.yaml').read_bytes()
    monkeypatch.setattr(aa.subprocess, 'run', _git(shown=tagged))
    e = tmp_path / 'e'
    args = _main_args(tmp_path / 'out', e, e, e, e / 'g.json', _no_deviations(tmp_path))
    assert aa.main(args) == 0
    # A post-freeze edit to an input plus a rebuild passes --check but not the tag.
    cells = yaml.safe_load((repo / 'pace' / 'cells.yaml').read_text())
    cells['budget'] = 800_000
    (repo / 'pace' / 'cells.yaml').write_text(yaml.safe_dump(cells))
    import protocol.build_protocol as bp
    assert bp.main([]) == 0 and bp.main(['--check']) == 0
    with pytest.raises(SystemExit, match='prereg-v8'):
        aa.main(args)


# item 4 (superseded by final review I4): refusals are per tier -- every tier
# runs, the refused ones are listed in summary.md, and main exits 1 at the end.

def test_main_runs_every_tier_and_exits_1_when_a_tier_is_refused(tmp_path, monkeypatch):
    repo = _tmp_repo(tmp_path, monkeypatch)
    monkeypatch.setattr(aa.subprocess, 'run', _git(shown=(repo / 'protocol' / 'protocol.yaml').read_bytes()))
    (tmp_path / 'tb' / 'T2v8').mkdir(parents=True)            # present, incomplete
    e = tmp_path / 'e'
    assert aa.main(_main_args(tmp_path / 'out', tmp_path / 'tb', e, e, e / 'g.json',
                              _no_deviations(tmp_path))) == 1
    assert (tmp_path / 'out' / 'revision_audit.csv').exists()
    text = (tmp_path / 'out' / 'summary.md').read_text(encoding='utf-8')
    assert '## Refused tiers' in text and 'T2v8' in text
    assert _summary(tmp_path / 'out')['testbed T2'] == 'refused'


# item 2a: DeepRacer provenance

_DROP_KEY = object()


@pytest.mark.parametrize('value', ['reInvent2019_wide', _DROP_KEY])
def test_refuses_a_run_whose_racing_line_world_is_not_unset(value):
    manifest = _manifest('C', 0)
    if value is _DROP_KEY:
        manifest['config'].pop('racing_line_world')
    else:
        manifest['config']['racing_line_world'] = value
    with pytest.raises(SystemExit, match='C_seed0.*racing_line_world'):
        aa.check_deepracer_run('C', manifest, _protocol(), world=DR_CELLS['world'])


@pytest.mark.parametrize('key', ['learning_rate', 'ent_coef', 'anneal_lr'])
def test_refuses_a_run_whose_ppo_hyperparameter_differs(key):
    manifest = _manifest('C', 2)
    manifest['config'][key] = not PPO[key] if isinstance(PPO[key], bool) else PPO[key] * 2
    with pytest.raises(SystemExit, match=f'C_seed2.*{key}'):
        aa.check_deepracer_run('C', manifest, _protocol(), world=DR_CELLS['world'])


def test_refuses_when_the_protocol_records_no_ppo_hyperparameters():
    protocol = _protocol()
    del protocol['deepracer']['ppo']
    with pytest.raises(SystemExit, match='ppo'):
        aa.check_deepracer_run('C', _manifest('C', 0), protocol, world=DR_CELLS['world'])


# item 2b: benchmark provenance

@pytest.mark.parametrize('field,value', [('budget', 50_000), ('eval_episodes', 5),
                                         ('zoo', {'n_envs': 1})])
def test_benchmark_gate_refuses_a_record_with_other_provenance(tmp_path, field, value):
    protocol = _protocol()
    _write_bench(tmp_path / 'bench', protocol)
    p = tmp_path / 'bench' / 'CartPole-v1__masked_k2__seed0.json'
    rec = json.loads(p.read_text())
    rec['provenance'][field] = value
    p.write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match='CartPole-v1__masked_k2__seed0.json'):
        _run(tmp_path, protocol)


def test_benchmark_gate_refuses_when_the_code_no_longer_matches_the_frozen_budget(tmp_path):
    # Records made by today's code, but the protocol froze another budget.
    protocol = _protocol()
    protocol['benchmarks']['budget']['CartPole-v1'] = 50_000
    _write_bench(tmp_path / 'bench', protocol)
    with pytest.raises(SystemExit, match='budget'):
        _run(tmp_path, protocol)


# item 3: the geometry input is the deviations.yaml "input arrived" entry

def _arrived(predicted, **extra):
    return dict(date='2026-10-10', kind='input arrived', input='geometry_prediction',
                what='geometry probe measured on ICE', predicted_steps=predicted,
                outcome_data_seen=False, **extra)


def _c_cell(tmp_path, length=35):
    for s in DR_CELLS['seeds']:
        _write_dr_run(tmp_path / 'dr', 'C', s, length=length)


def test_geometry_is_not_yet_run_without_the_input_arrived_entry(tmp_path):
    _c_cell(tmp_path)
    (tmp_path / 'geometry_prediction.json').write_text(json.dumps(dict(predicted_steps=34.0)))
    _run(tmp_path, _protocol())
    assert _summary(tmp_path / 'out')['deepracer geometry'] == 'not yet run'


def test_geometry_is_evaluated_when_the_entry_matches(tmp_path):
    _c_cell(tmp_path)
    (tmp_path / 'geometry_prediction.json').write_text(
        json.dumps(dict(predicted_steps=50.0, min_radius_m=0.7, step_dist_m=0.05)))
    _run(tmp_path, _protocol(), deviations=[_arrived(50.0, min_radius_m=0.7, step_dist_m=0.05)])
    assert _summary(tmp_path / 'out')['deepracer geometry'] == 'refuted'      # 35 vs 50 +- 10


@pytest.mark.parametrize('entry,write_json', [
    (_arrived(34.0), False),                                  # entry, but no prediction file
    (_arrived(33.0), True),                                   # predicted_steps differs
    (_arrived(34.0, min_radius_m=0.9), True),                 # a recorded input differs
])
def test_geometry_refuses_a_prediction_that_is_not_the_recorded_input(tmp_path, entry, write_json):
    _c_cell(tmp_path)
    if write_json:
        (tmp_path / 'geometry_prediction.json').write_text(
            json.dumps(dict(predicted_steps=34.0, min_radius_m=0.7)))
    with pytest.raises(SystemExit, match='geometry'):
        _run(tmp_path, _protocol(), deviations=[entry])


def test_geometry_refuses_two_input_arrived_entries(tmp_path):
    (tmp_path / 'geometry_prediction.json').write_text(json.dumps(dict(predicted_steps=34.0)))
    with pytest.raises(SystemExit, match='geometry'):
        _run(tmp_path, _protocol(), deviations=[_arrived(34.0), _arrived(34.0)])


# item 6: non-finite values are written as the strings "inf" / "-inf" / "nan"

def test_an_infinite_geometry_prediction_is_written_as_the_string_inf(tmp_path):
    _c_cell(tmp_path)
    # geometry_prediction.main writes json.dumps(out) -> the non-standard token Infinity
    (tmp_path / 'geometry_prediction.json').write_text(json.dumps(dict(predicted_steps=float('inf'))))
    _run(tmp_path, _protocol(), deviations=[_arrived(float('inf'))])
    text = (tmp_path / 'out' / 'deepracer_verdicts.json').read_text(encoding='utf-8')
    assert 'Infinity' not in text and 'NaN' not in text
    dv = json.loads(text)
    assert dv['geometry']['predicted_steps'] == 'inf' and dv['geometry']['passes'] is False
    assert _summary(tmp_path / 'out')['deepracer geometry'] == 'refuted'


def test_write_json_converts_every_non_finite_value(tmp_path):
    import numpy as np
    aa._write_json(tmp_path / 'x.json', dict(a=float('nan'), b=[np.float64('-inf'), np.float32(1.5)],
                                             c=(np.inf,), d=np.array([1.0, np.nan]), e=np.bool_(True)))
    assert json.loads((tmp_path / 'x.json').read_text()) == dict(
        a='nan', b=['-inf', 1.5], c=['inf'], d=[1.0, 'nan'], e=True)


# item 5: run-dir discovery

def test_non_directories_named_like_runs_are_ignored(tmp_path):
    (tmp_path / 'dr').mkdir()
    (tmp_path / 'dr' / 'C_seed0.tar').write_text('archive')
    _run(tmp_path, _protocol())
    assert not (tmp_path / 'out' / 'deepracer_verdicts.json').exists()


@pytest.mark.parametrize('missing', ['manifest.json', 'episodes.csv', 'configs/environment_params.yaml'])
def test_a_run_dir_missing_a_record_is_refused_by_name(tmp_path, missing):
    d = _write_dr_run(tmp_path / 'dr', 'C', 0)
    (d / missing).rename(d / 'moved_aside')
    with pytest.raises(SystemExit, match='C_seed0'):
        _run(tmp_path, _protocol())


def test_run_dirs_next_to_a_non_directory_named_like_a_run_still_load(tmp_path):
    _c_cell(tmp_path)
    (tmp_path / 'dr' / 'P_seed0.tar').write_text('archive')
    _run(tmp_path, _protocol())
    dv = json.loads((tmp_path / 'out' / 'deepracer_verdicts.json').read_text(encoding='utf-8'))
    assert set(dv['verdicts']) == {'C', 'gates_pass'}


# ============================================================ final fix wave

# I5: a DeepRacer run must have been launched from a descendant of prereg-v8

@pytest.mark.parametrize('sha', ['unknown', None, ''])
def test_refuses_a_session_whose_git_sha_is_unknown(sha):
    manifest = _manifest('C', 1)
    manifest['sessions'][0]['git_sha'] = sha
    with pytest.raises(SystemExit, match='C_seed1.*git_sha'):
        aa.check_deepracer_run('C', manifest, _protocol(), world=DR_CELLS['world'])


def test_refuses_a_non_full_hex_sha_such_as_head_before_any_git_call(monkeypatch):
    # 'HEAD' (or a short hash, or anything not exactly 40 lowercase hex chars)
    # must be refused before the git ancestry check ever runs.
    def _no_merge_base(cmd, **kw):
        if cmd[:3] == ['git', 'merge-base', '--is-ancestor']:
            raise AssertionError('git merge-base must not run for a non-hex sha')
        return _git()(cmd, **kw)
    monkeypatch.setattr(aa.subprocess, 'run', _no_merge_base)
    manifest = _manifest('C', 1)
    manifest['sessions'][0]['git_sha'] = 'HEAD'
    with pytest.raises(SystemExit, match='C_seed1.*git_sha'):
        aa.check_deepracer_run('C', manifest, _protocol(), world=DR_CELLS['world'])


@pytest.mark.parametrize('rc', [1, 128])     # not an ancestor; a commit this repo does not know
def test_refuses_a_run_launched_before_the_freeze(monkeypatch, rc):
    monkeypatch.setattr(aa.subprocess, 'run', _git(descendants=(), merge_base_rc=rc))
    with pytest.raises(SystemExit, match='C_seed1.*prereg-v8'):
        aa.check_deepracer_run('C', _manifest('C', 1), _protocol(), world=DR_CELLS['world'])


def test_a_manifest_commit_from_the_original_history_is_resolved_through_the_map(tmp_path, monkeypatch):
    # the public history is a filtered copy; raw manifests keep the original ids
    old, new = 'b' * 40, FIXTURE_SHA
    cmap = tmp_path / 'commit-map.tsv'
    cmap.write_text(f'# old\tnew\n{old}\t{new}\n{"c" * 40}\t{"0" * 40}\n', encoding='utf-8')
    assert aa._resolve_commit(old, cmap) == new
    assert aa._resolve_commit('c' * 40, cmap) == 'c' * 40      # dropped commit: not translated
    assert aa._resolve_commit('d' * 40, cmap) == 'd' * 40      # unknown id: unchanged
    monkeypatch.setattr(aa, 'COMMIT_MAP', cmap)
    monkeypatch.setattr(aa.subprocess, 'run', _git())
    manifest = _manifest('C', 1)
    manifest['sessions'][0]['git_sha'] = old
    aa.check_deepracer_run('C', manifest, _protocol(), world=DR_CELLS['world'])   # no refusal


def test_the_committed_map_translates_the_commit_the_cluster_runs_recorded():
    recorded = json.loads((aa.REPO / 'deepracer/sweeps/rev8/deepracer/C_seed0/manifest.json')
                          .read_text(encoding='utf-8'))['sessions'][0]['git_sha']
    resolved = aa._resolve_commit(recorded)
    assert resolved != recorded
    anc = _REAL_RUN(['git', 'merge-base', '--is-ancestor', 'prereg-v8', resolved], cwd=aa.REPO)
    assert anc.returncode == 0


def test_every_session_is_checked():
    manifest = _manifest('C', 1)
    manifest['sessions'].append(dict(manifest['sessions'][0], git_sha='a' * 40, start_step=300_000))
    with pytest.raises(SystemExit, match='C_seed1.*' + 'a' * 40):
        aa.check_deepracer_run('C', manifest, _protocol(), world=DR_CELLS['world'])


def test_refuses_a_run_that_records_no_session():
    manifest = _manifest('C', 1)
    manifest['sessions'] = []
    with pytest.raises(SystemExit, match='C_seed1.*session'):
        aa.check_deepracer_run('C', manifest, _protocol(), world=DR_CELLS['world'])


def test_the_session_field_is_the_one_run_record_writes(tmp_path, monkeypatch):
    from src import run_record
    monkeypatch.setattr(run_record, '_git_sha', lambda: FIXTURE_SHA)
    monkeypatch.setattr(run_record, '_cpu_model', lambda: 'x')
    run_record.start_session(tmp_path / 'manifest.json', dict(seed=0), 0)
    written = json.loads((tmp_path / 'manifest.json').read_text())
    manifest = _manifest('C', 1)
    assert set(manifest['sessions'][0]) == set(written['sessions'][0])
    assert written['sessions'][0]['git_sha'] == FIXTURE_SHA


# I4: a recorded run failure; refusals per tier

H_OBS_LENGTHS = dict(C=35, P=60, A=60, D=60, E=35, B=35, F=35)


def _failed(cell, seed, reason='simulator crashed at 412k steps; resubmission exhausted', **extra):
    return dict(date='2026-10-12', kind='run failed', cell=cell, seed=seed, reason=reason,
                outcome_data_seen=False, **extra)


def _all_cells(tmp_path, short=None, skip=None):
    for cell, length in H_OBS_LENGTHS.items():
        for s in DR_CELLS['seeds']:
            if (cell, s) == skip:
                continue
            _write_dr_run(tmp_path / 'dr', cell, s, length=length,
                          last_step=400_000 if (cell, s) == short else 700_000)


def test_a_recorded_run_failure_lets_its_cell_through_as_descriptive(tmp_path):
    _all_cells(tmp_path, short=('D', 3))
    with pytest.raises(SystemExit, match='D_seed3'):
        _run(tmp_path, _protocol())                                      # without the entry: refused
    (tmp_path / 'deviations.yaml').unlink()
    _run(tmp_path, _protocol(), deviations=[_failed('D', 3)])
    dv = json.loads((tmp_path / 'out' / 'deepracer_verdicts.json').read_text(encoding='utf-8'))
    assert dv['verdicts']['D']['descriptive'] and dv['verdicts']['D']['n'] == 4
    assert dv['run_failures'] == [dict(cell='D', seed=3, reason=_failed('D', 3)['reason'])]
    h_obs = dv['hypotheses']['H_obs']
    assert h_obs['clauses']['D escapes']['label'] == 'not testable'
    assert h_obs['clauses']['A escapes']['label'] == 'confirmed'
    rows = _summary(tmp_path / 'out')
    assert rows['deepracer H_obs'] == 'inconclusive'                    # nothing refuted, D not testable
    assert rows['deepracer H_dones'] == 'refuted'                       # does not depend on D


def test_a_failed_run_may_have_left_no_directory(tmp_path):
    _all_cells(tmp_path, skip=('B', 0))
    _run(tmp_path, _protocol(), deviations=[_failed('B', 0)])
    dv = json.loads((tmp_path / 'out' / 'deepracer_verdicts.json').read_text(encoding='utf-8'))
    assert dv['verdicts']['B']['descriptive'] and dv['verdicts']['B']['failed_seeds'] == [0]


def test_a_run_failed_entry_for_a_complete_run_is_refused(tmp_path):
    _all_cells(tmp_path)
    with pytest.raises(SystemExit, match='D_seed3.*ran to'):
        _run(tmp_path, _protocol(), deviations=[_failed('D', 3)])


@pytest.mark.parametrize('entry', [
    dict(_failed('Z', 3)), dict(_failed('D', 9)), dict(_failed('D', 3), reason=''),
    {k: v for k, v in _failed('D', 3).items() if k != 'seed'},
])
def test_a_run_failed_entry_needs_a_protocol_cell_seed_and_reason(tmp_path, entry):
    _all_cells(tmp_path, short=('D', 3))
    with pytest.raises(SystemExit, match='run failed'):
        _run(tmp_path, _protocol(), deviations=[entry])


def test_two_entries_for_one_run_are_refused(tmp_path):
    _all_cells(tmp_path, short=('D', 3))
    with pytest.raises(SystemExit, match='run failed'):
        _run(tmp_path, _protocol(), deviations=[_failed('D', 3), _failed('D', 3)])


def test_refusals_are_per_tier(tmp_path):
    protocol = _protocol()
    _write_tb(tmp_path / 'tb', 'T2v8', seeds=TB_SEEDS[:-1])             # testbed: incomplete
    _write_bench(tmp_path / 'bench', protocol)                            # benchmarks: fine
    _all_cells(tmp_path)                                                  # deepracer: fine
    with pytest.raises(SystemExit, match='testbed.*T2v8'):
        _run(tmp_path, protocol)
    out = tmp_path / 'out'
    assert json.loads((out / 'testbed_verdicts.json').read_text())['refused']
    assert 'CartPole-v1' in json.loads((out / 'benchmark_verdicts.json').read_text())
    assert 'hypotheses' in json.loads((out / 'deepracer_verdicts.json').read_text())
    rows = _summary(out)
    assert {rows[f'testbed {k}'] for k in ('T2', 'T3', 'T4', 'T5')} == {'refused'}
    assert rows['deepracer H_obs'] == 'confirmed'
    text = (out / 'summary.md').read_text(encoding='utf-8')
    refused = text.split('## Refused tiers', 1)[1]
    assert 'testbed' in refused and 'T2v8' in refused and 'deepracer' not in refused


def test_a_benchmark_full_arm_with_zero_iqm_refuses_the_benchmark_tier(tmp_path):
    protocol = _protocol()
    _write_bench(tmp_path / 'bench', protocol, ret=lambda arm, s: 0.0 if arm == 'full' else 1.0)
    with pytest.raises(SystemExit, match='benchmarks.*IQM'):
        _run(tmp_path, protocol)
    assert _summary(tmp_path / 'out')['benchmarks CartPole-v1'] == 'refused'


# minor: C or P failing with complete data makes the hypotheses not testable, not "not yet run"

def test_failed_gates_with_only_c_and_p_present_are_not_testable(tmp_path):
    for s in DR_CELLS['seeds']:
        _write_dr_run(tmp_path / 'dr', 'C', s, length=60)                 # C does not plateau
        _write_dr_run(tmp_path / 'dr', 'P', s, length=60)
    _run(tmp_path, _protocol())
    rows = _summary(tmp_path / 'out')
    for h in ('H_obs', 'H_reward', 'H_capacity', 'H_dones', 'none'):
        assert rows[f'deepracer {h}'] == 'not testable'


# I1: per-clause results in summary.md; inconclusive is a status

def test_summary_lists_every_clause_with_its_label(tmp_path):
    protocol = _protocol()
    _write_tb(tmp_path / 'tb', 'T2v8', nd=lambda c, s: {'k1': 0.3}.get(c, 0.8) + 0.001 * s)
    _all_cells(tmp_path)
    _run(tmp_path, protocol)
    text = (tmp_path / 'out' / 'summary.md').read_text(encoding='utf-8')
    clauses = text.split('## Clauses', 1)[1]
    for clause in ('k2 > k1', 'k3 equivalent to k2', 'D equivalent to A', 'D between C and A',
                   'F does not escape'):
        assert f'| {clause} |' in clauses
    assert 'Holm step' in clauses                                        # the family members' bounds


def test_an_underpowered_equivalence_makes_the_prediction_inconclusive(tmp_path):
    protocol = _protocol()
    spread = lambda c, s: {'k1': 0.3}.get(c, 0.8) + (0.15 if c == 'k3' else 0.0) * (s - 2)  # noqa: E731
    _write_tb(tmp_path / 'tb', 'T2v8', nd=spread)
    _run(tmp_path, protocol)
    assert _summary(tmp_path / 'out')['testbed T2'] == 'inconclusive'
