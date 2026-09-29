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


@pytest.fixture
def results(tmp_path, monkeypatch):
    (tmp_path / 'ceiling_gate_adopted.json').write_text(json.dumps(
        {'overrides': dict(speed_noise_sigma=0.02, mean_corner_spacing=40.0, num_rays=12)}))
    (tmp_path / 'learnability_gate.json').write_text(json.dumps({'budget': 2_000_000, 'passed': True}))
    (tmp_path / 'testbed_power.json').write_text(json.dumps({'n': 12}))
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
