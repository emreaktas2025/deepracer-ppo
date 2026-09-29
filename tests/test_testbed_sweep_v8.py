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
