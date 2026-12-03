"""
Tests for the Revision 8 grid (T2v8-T5v8) in `testbed/sweep.py` and the
pre-registration guard that gates it.

The Revision 8 configuration, budget and seed count are read from the
committed gate outputs (`ceiling_gate_adopted.json`, `learnability_gate.json`,
`testbed_power.json`) rather than from constants in this module -- `results`
below points `sweep.RESULTS_DIR` at a fixture directory so these tests never
touch the real `results/` tree.
"""
import json
import subprocess

import pytest

import testbed.sweep as sweep
from src.run_record import config_hash
from testbed.gates import CEILING_RULE

OVERRIDES = dict(speed_noise_sigma=0.02, mean_corner_spacing=40.0, num_rays=12)


SIGHTED_CEILING = 0.95


@pytest.fixture
def results(tmp_path, monkeypatch):
    (tmp_path / 'ceiling_gate_adopted.json').write_text(json.dumps(
        {'overrides': OVERRIDES, 'ceiling_rule': CEILING_RULE,
         'ceilings': {'sighted_k1': SIGHTED_CEILING}}))
    (tmp_path / 'learnability_gate.json').write_text(json.dumps(
        {'budget': 2_000_000, 'passed': True, 'overrides': OVERRIDES,
         'overrides_hash': config_hash(OVERRIDES), 'ceiling': SIGHTED_CEILING}))
    (tmp_path / 'testbed_power.json').write_text(json.dumps(
        {'n': 12, 'budget': 2_000_000, 'overrides_hash': config_hash(OVERRIDES)}))
    monkeypatch.setattr(sweep, 'RESULTS_DIR', tmp_path)
    return tmp_path


def test_v8_grids_have_the_spec_arms_and_the_power_seed_count(results):
    counts = {name: len(fn()) for name, fn in sweep.GRIDS_V8.items()}
    assert counts == {'T2v8': 4 * 12, 'T3v8': 5 * 12, 'T4v8': 3 * 12, 'T5v8': 6 * 12}
    t3 = {cell for cell, cfg, seed in sweep.GRIDS_V8['T3v8']()}
    assert t3 == {'sighted_k1', 'gru_k1', 'ordered_k4', 'repeated_k4', 'shuffled_k4'}
    cfg = sweep.GRIDS_V8['T3v8']()[0][1]
    assert cfg.random_track and cfg.speed_noise_sigma == 0.02 and cfg.cap_mode == 'timeout'


def test_repeated_arm_uses_the_repeated_stack(results):
    arms = {cell: cfg for cell, cfg, _ in sweep.GRIDS_V8['T3v8']()}
    assert arms['repeated_k4'].stack_mode == 'repeated' and arms['repeated_k4'].num_frames == 4


def test_t4_places_the_severe_corner(results):
    corners = sorted({cfg.first_severe_corner_at for _, cfg, _ in sweep.GRIDS_V8['T4v8']()})
    assert corners == [100, 150, 200]


def test_guard_refuses_without_the_prereg_tag(monkeypatch):
    def fake_run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, stdout='', stderr='')
    monkeypatch.setattr(sweep.subprocess, 'run', fake_run)
    with pytest.raises(SystemExit, match='prereg-v8'):
        sweep.assert_preregistered()


def test_guard_refuses_when_head_does_not_descend_from_the_tag(monkeypatch):
    def fake_run(cmd, **kw):
        if 'tag' in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout='prereg-v8\n', stderr='')
        return subprocess.CompletedProcess(cmd, 1, stdout='', stderr='')
    monkeypatch.setattr(sweep.subprocess, 'run', fake_run)
    with pytest.raises(SystemExit, match='descend'):
        sweep.assert_preregistered()


def test_v8_cell_extras_match_the_pre_refactor_grid_functions():
    # Hardcoded from grid_v8_t2..t5 as they read before the Task 8 refactor
    # (Plan 4 Task 8 controller ruling 1): this is the ground truth the
    # refactored GRIDS_V8 functions must keep reproducing via V8_CELL_EXTRAS.
    assert sweep.V8_CELL_EXTRAS == {
        'T2v8': {f'k{k}': dict(num_frames=k) for k in (1, 2, 3, 4)},
        'T3v8': {
            'sighted_k1': dict(num_frames=1, include_velocity=True),
            'gru_k1': dict(num_frames=1, policy='gru'),
            'ordered_k4': dict(num_frames=4),
            'repeated_k4': dict(num_frames=4, stack_mode='repeated'),
            'shuffled_k4': dict(num_frames=4, stack_mode='shuffled'),
        },
        'T4v8': {f'severe{fs}': dict(num_frames=1, first_severe_corner_at=fs) for fs in (100, 150, 200)},
        'T5v8': {f'inertia{i}_k{k}': dict(inertia=i, num_frames=k)
                 for i in (0.0, 0.75, 0.96) for k in (1, 4)},
    }
    # Order matters too -- it is what makes grid_v8_t3's arm ordering and
    # grid_v8_t5's inertia-then-k ordering reproducible.
    assert list(sweep.V8_CELL_EXTRAS['T3v8']) == [
        'sighted_k1', 'gru_k1', 'ordered_k4', 'repeated_k4', 'shuffled_k4',
    ]
    assert list(sweep.V8_CELL_EXTRAS['T5v8'])[:4] == [
        'inertia0.0_k1', 'inertia0.0_k4', 'inertia0.75_k1', 'inertia0.75_k4',
    ]


def test_grid_v8_functions_build_from_v8_cell_extras_in_order(results):
    fns = {'T2v8': sweep.grid_v8_t2, 'T3v8': sweep.grid_v8_t3,
           'T4v8': sweep.grid_v8_t4, 'T5v8': sweep.grid_v8_t5}
    for experiment, fn in fns.items():
        cells = fn()
        seen = []
        for cell_id, _, _ in cells:
            if cell_id not in seen:
                seen.append(cell_id)
        assert seen == list(sweep.V8_CELL_EXTRAS[experiment])
        # Each cell's TestbedConfig actually reflects its extra overrides.
        by_cell = {cell_id: cfg for cell_id, cfg, _ in cells}
        for cell_id, extra in sweep.V8_CELL_EXTRAS[experiment].items():
            cfg = by_cell[cell_id]
            for field, value in extra.items():
                assert getattr(cfg, field) == value


def test_legacy_build_jobs_output_is_unchanged_by_the_budget_default_change():
    # The --budget default moved from a fixed constant to None (falling back
    # to BUDGET for legacy experiments) so v8 experiments can default to the
    # learnability-gate budget instead. build_jobs itself takes an explicit
    # budget argument regardless, so passing sweep.BUDGET here must produce
    # exactly what it always has.
    jobs = sweep.build_jobs(['T1'], sweep.BUDGET)
    assert len(jobs) == 40
    for sweep_dir, experiment, cell_id, cfg_dict, seed, budget in jobs:
        assert sweep_dir == 'T1'
        assert experiment == 'T1'
        assert budget == sweep.BUDGET
    assert {cell_id for _, _, cell_id, _, _, _ in jobs} == {
        'ratio_k1', 'ratio_k4', 'absolute_k1', 'absolute_k4',
    }


# ---------------------------------------------------------------------------
# Final-review ruling I1: the guard freezes budget, seeds and configuration.

def _git(tag='prereg-v8\n', ancestor=0, shown=None, porcelain=''):
    """A fake `subprocess.run` for the git calls the guard makes. `shown`
    maps a repo-relative path to the bytes `git show prereg-v8:<path>` prints."""
    def fake_run(cmd, **kw):
        if cmd[:2] == ['git', 'tag']:
            return subprocess.CompletedProcess(cmd, 0, stdout=tag, stderr='')
        if cmd[:2] == ['git', 'merge-base']:
            return subprocess.CompletedProcess(cmd, ancestor, stdout='', stderr='')
        if cmd[:2] == ['git', 'show']:
            path = cmd[2].split(':', 1)[1]
            if shown is None or path not in shown:
                return subprocess.CompletedProcess(cmd, 128, stdout=b'', stderr=b'fatal: missing')
            return subprocess.CompletedProcess(cmd, 0, stdout=shown[path], stderr=b'')
        if cmd[:2] == ['git', 'status']:
            return subprocess.CompletedProcess(cmd, 0, stdout=porcelain, stderr='')
        raise AssertionError(f'unexpected command {cmd}')
    return fake_run


def _tagged(results):
    return {f'results/{n}': (results / n).read_bytes() for n in sweep.FROZEN_INPUTS}


def test_guard_passes_when_inputs_match_the_tag_and_are_clean(results, monkeypatch):
    monkeypatch.setattr(sweep.subprocess, 'run', _git(shown=_tagged(results)))
    sweep.assert_preregistered()


@pytest.mark.parametrize('name', ['ceiling_gate_adopted.json', 'learnability_gate.json',
                                  'testbed_power.json'])
def test_guard_refuses_an_input_that_differs_from_the_tag(results, monkeypatch, name):
    shown = _tagged(results)
    shown[f'results/{name}'] = b'{"something": "else"}'
    monkeypatch.setattr(sweep.subprocess, 'run', _git(shown=shown))
    with pytest.raises(SystemExit, match=name):
        sweep.assert_preregistered()


def test_guard_refuses_an_input_missing_at_the_tag(results, monkeypatch):
    shown = _tagged(results)
    del shown['results/testbed_power.json']
    monkeypatch.setattr(sweep.subprocess, 'run', _git(shown=shown))
    with pytest.raises(SystemExit, match='testbed_power.json'):
        sweep.assert_preregistered()


def test_guard_refuses_a_modified_working_tree_input(results, monkeypatch):
    monkeypatch.setattr(sweep.subprocess, 'run', _git(
        shown=_tagged(results), porcelain=' M results/learnability_gate.json\n'))
    with pytest.raises(SystemExit, match='learnability_gate.json'):
        sweep.assert_preregistered()


def test_budget_override_is_refused_for_v8_experiments(results, monkeypatch):
    monkeypatch.setattr(sweep.subprocess, 'run', _git(shown=_tagged(results)))
    monkeypatch.setattr(sweep.sys, 'argv', ['sweep.py', '--experiment', 'T3v8', '--budget', '1000'])
    with pytest.raises(SystemExit, match='--budget'):
        sweep.main()
    monkeypatch.setattr(sweep.sys, 'argv', ['sweep.py', '--experiment', 'T3v8', '--budget', '1000',
                                            '--dry-run'])
    with pytest.raises(SystemExit, match='--budget'):
        sweep.main()


# v8_inputs cross-provenance: each refusal is a clear SystemExit, never a TypeError.

def _rewrite(results, name, **changes):
    d = json.loads((results / name).read_text())
    for k, v in changes.items():
        if v is _DROP:
            d.pop(k, None)
        else:
            d[k] = v
    (results / name).write_text(json.dumps(d))


_DROP = object()


@pytest.mark.parametrize('name,changes,match', [
    ('learnability_gate.json', dict(passed=False, budget=None), 'BLOCKED'),
    ('learnability_gate.json', dict(budget=None), 'BLOCKED'),
    ('learnability_gate.json', dict(passed=False), 'BLOCKED'),
    ('learnability_gate.json', dict(overrides=_DROP), 'overrides'),
    ('learnability_gate.json', dict(overrides=dict(OVERRIDES, speed_noise_sigma=0.04)), 'overrides'),
    ('testbed_power.json', dict(budget=_DROP), 'budget'),
    ('testbed_power.json', dict(budget=1_000_000), 'budget'),
    ('testbed_power.json', dict(overrides_hash='0' * 16), 'overrides_hash'),
])
def test_v8_inputs_refuses_inconsistent_gate_outputs(results, name, changes, match):
    _rewrite(results, name, **changes)
    with pytest.raises(SystemExit, match=match):
        sweep.v8_inputs()


def test_v8_inputs_refuses_a_missing_adopted_gate(results):
    (results / 'ceiling_gate_adopted.json').rename(results / 'ceiling_gate_blocked.json')
    with pytest.raises(SystemExit, match='ceiling_gate_adopted.json'):
        sweep.v8_inputs()


def test_v8_inputs_returns_the_frozen_triple(results):
    overrides, budget, seeds = sweep.v8_inputs()
    assert overrides == OVERRIDES and budget == 2_000_000 and seeds == tuple(range(12))


# Resume: a cached run file is reused only if its config and budget match the job.

def _job(results):
    return sweep.build_jobs(['T2v8'], 2_000_000)[0]


def _cache(tmp_path, monkeypatch, job, **changes):
    monkeypatch.setattr(sweep, 'SWEEP_DIR', tmp_path / 'sweeps')
    sweep_dir, experiment, cell_id, cfg_dict, seed, budget = job
    path = sweep.result_path(sweep_dir, cell_id, seed)
    path.parent.mkdir(parents=True)
    rec = dict(experiment=experiment, cell_id=cell_id, seed=seed,
               config=json.loads(json.dumps(cfg_dict)), budget=budget)
    rec.update(changes)
    path.write_text(json.dumps(rec))
    return path


def test_resume_reuses_a_matching_cached_run(results, tmp_path, monkeypatch):
    job = _job(results)
    path = _cache(tmp_path, monkeypatch, job)
    before = path.read_bytes()
    assert sweep.cached_run_ok(job) is True
    assert sweep._run_one(job) == (str(path), 'skipped')
    assert path.read_bytes() == before


def test_resume_reports_a_missing_run_as_not_cached(results, tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, 'SWEEP_DIR', tmp_path / 'sweeps')
    assert sweep.cached_run_ok(_job(results)) is False


@pytest.mark.parametrize('changes', [dict(budget=1_000_000),
                                     dict(config={'num_frames': 99}),
                                     dict(budget=_DROP)])
def test_resume_refuses_a_cached_run_with_another_config_or_budget(results, tmp_path, monkeypatch, changes):
    job = _job(results)
    changes = {k: v for k, v in changes.items() if v is not _DROP}
    path = _cache(tmp_path, monkeypatch, job, **changes)
    if 'budget' not in changes and len(changes) == 0:
        rec = json.loads(path.read_text()); rec.pop('budget'); path.write_text(json.dumps(rec))
    before = path.read_bytes()
    with pytest.raises(SystemExit, match=path.name):
        sweep.cached_run_ok(job)
    with pytest.raises(SystemExit, match=path.name):
        sweep._run_one(job)
    assert path.read_bytes() == before


# Round 2 (concern 4): the cross-checks are importable for build_protocol.

def test_check_gate_inputs_is_reusable_and_accepts_a_consistent_triple(results):
    load = lambda n: json.loads((results / n).read_text())  # noqa: E731
    adopted, learn, power = (load('ceiling_gate_adopted.json'), load('learnability_gate.json'),
                             load('testbed_power.json'))
    assert sweep.check_gate_inputs(adopted, learn, power) is None
    with pytest.raises(SystemExit, match='BLOCKED'):
        sweep.check_gate_inputs(adopted, dict(learn, budget=None), power)
    with pytest.raises(SystemExit, match='budget'):
        sweep.check_gate_inputs(adopted, learn, dict(power, budget=1))
    with pytest.raises(SystemExit, match='overrides'):
        sweep.check_gate_inputs({}, learn, power)


# Plan 2 re-review minor 1 (Plan 4 Task 9 ruling 6): the adopted file must
# carry the dominance rule the search now applies, and the learnability gate
# must have run against that file's dominated sighted ceiling.

def _triple(results):
    load = lambda n: json.loads((results / n).read_text())  # noqa: E731
    return (load('ceiling_gate_adopted.json'), load('learnability_gate.json'),
            load('testbed_power.json'))


@pytest.mark.parametrize('rule', [_DROP, None, 'raw ceilings'])
def test_check_gate_inputs_refuses_an_adopted_file_without_the_dominance_rule(results, rule):
    adopted, learn, power = _triple(results)
    if rule is _DROP:
        adopted.pop('ceiling_rule')
    else:
        adopted['ceiling_rule'] = rule
    with pytest.raises(SystemExit, match='ceiling_rule'):
        sweep.check_gate_inputs(adopted, learn, power)


@pytest.mark.parametrize('ceiling', [_DROP, None, SIGHTED_CEILING - 0.01])
def test_check_gate_inputs_refuses_a_learnability_ceiling_other_than_the_dominated_one(results, ceiling):
    adopted, learn, power = _triple(results)
    if ceiling is _DROP:
        learn.pop('ceiling')
    else:
        learn['ceiling'] = ceiling
    with pytest.raises(SystemExit, match='dominated sighted_k1 ceiling'):
        sweep.check_gate_inputs(adopted, learn, power)


def test_check_gate_inputs_refuses_the_pre_dominance_adopted_verdict(results):
    # 724fe6d committed the first search's verdict, adopted on RAW ceilings
    # before the dominance rule existed: it records no ceiling_rule.
    old = json.loads(subprocess.run(
        ['git', 'show', '724fe6d:results/ceiling_gate_adopted.json'], capture_output=True,
        text=True, check=True, cwd=sweep._TESTBED_ROOT.parent).stdout)
    assert 'ceiling_rule' not in old
    _, learn, power = _triple(results)
    learn = dict(learn, overrides=old['overrides'], ceiling=old['ceilings']['sighted_k1'])
    power = dict(power, overrides_hash=config_hash(old['overrides']))
    with pytest.raises(SystemExit, match='ceiling_rule'):
        sweep.check_gate_inputs(old, learn, power)


def test_t5_cells_use_the_gates_own_inertias():
    # Final review minor: V8_CELL_EXTRAS imports T5_INERTIAS from testbed.gates
    # (the inertias the T5 predictions were derived at), never a retyped copy.
    import testbed.gates as gates
    import testbed.sweep as sweep
    assert sweep.T5_INERTIAS is gates.T5_INERTIAS
    assert sorted({e['inertia'] for e in sweep.V8_CELL_EXTRAS['T5v8'].values()}) == sorted(gates.T5_INERTIAS)
