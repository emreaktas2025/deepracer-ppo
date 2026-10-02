"""
analysis/exploratory_dones.py -- the exploratory dones-mechanism follow-up
(docs/exploratory/2026-10-02-dones-mechanism.md). Every test writes to a tmp
dir only; nothing here touches results/ or the sweep directories.
"""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

import analysis.exploratory_dones as ed
from analysis import stats

LABEL = 'EXPLORATORY (post-hoc)'
BANNED = ('confirmed', 'refuted', 'inconclusive', 'significan', 'p-value', 'p =')


def _read_csv(path: Path) -> list[dict]:
    lines = path.read_text().splitlines()
    assert lines[0].startswith('#') and LABEL in lines[0]
    return list(csv.DictReader(lines[1:]))


def _assert_labelled(paths):
    for p in paths:
        if p.suffix in ('.csv', '.tex', '.txt'):
            assert LABEL in p.read_text(), p


# ------------------------------------------------------------------ E1

def _write_run(root: Path, cell: str, seed: int, fix_dones: bool, episodes: list[tuple]):
    """episodes: (global_step, length, progress, terminated, truncated, is_offtrack)."""
    d = root / f'{cell}_seed{seed}'
    d.mkdir(parents=True)
    with open(d / 'episodes.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['global_step', 'update', 'length', 'ret', 'progress', 'terminated', 'truncated',
                    'is_offtrack'])
        for step, length, prog, te, tr, off in episodes:
            w.writerow([step, 1, length, 1.0, prog, te, tr, off])
    (d / 'manifest.json').write_text(json.dumps({'config': {'fix_dones': fix_dones}}))


def _synthetic_deepracer(root: Path):
    # Budget 90K = three 30K bins. C: 30-step off-track episodes throughout.
    # F: off-track in bin 1, then 100-step lap completions in bins 2-3 (seed 0)
    # or only in bin 3 (seed 1).
    for seed in (0, 1):
        _write_run(root, 'C', seed, False,
                   [(s, 30, 10.0, True, False, True) for s in range(10_000, 90_001, 10_000)])
    _write_run(root, 'F', 0, True,
               [(10_000, 30, 10.0, True, False, True), (20_000, 30, 12.0, True, False, True)]
               + [(s, 100, 100.0, True, False, False) for s in (40_000, 50_000, 70_000, 80_000)])
    _write_run(root, 'F', 1, True,
               [(10_000, 30, 10.0, True, False, True), (40_000, 40, 50.0, False, True, False),
                (50_000, 30, 20.0, True, False, False), (70_000, 100, 100.0, True, False, False)])


def test_e1_on_synthetic_runs(tmp_path):
    root = tmp_path / 'deepracer'
    _synthetic_deepracer(root)
    out = tmp_path / 'out'
    written = ed.e1(root=root, out=out, budget=90_000)
    names = {p.name for p in written}
    for n in ('e1_bins.csv', 'e1_cells.csv', 'e1_cells.tex', 'e1_escape.csv', 'e1_descriptives.pdf',
              'e1_descriptives.png'):
        assert n in names
    _assert_labelled(written)

    esc = {(r['cell'], r['seed']): r for r in _read_csv(out / 'e1_escape.csv')}
    assert esc[('F', '0')]['escape_step'] == '60000'         # bin 2 mean 100 > 50
    assert esc[('F', '1')]['escape_step'] == '90000'         # bin 2 mean (40+30)/2 = 35; bin 3 = 100
    assert esc[('C', '0')]['escape_step'] == '' and esc[('C', '0')]['escaped'] == 'no'

    bins = {(r['cell'], r['seed'], r['bin_end']): r for r in _read_csv(out / 'e1_bins.csv')}
    b = bins[('F', '1', '60000')]
    assert float(b['offtrack_frac']) == 0.0
    assert float(b['lap_or_truncation_frac']) == 0.5         # the truncation; the other is neither
    assert float(b['other_frac']) == 0.5
    assert float(b['mean_progress']) == 35.0
    assert float(bins[('C', '0', '30000')]['offtrack_frac']) == 1.0

    cells = {r['cell']: r for r in _read_csv(out / 'e1_cells.csv')}
    assert cells['C']['dones'] == 'archived (bug)' and cells['F']['dones'] == 'fixed'
    assert float(cells['C']['offtrack_frac']) == 1.0
    # F seed 0: 2/6 off-track; seed 1: 1/4; mean over seeds.
    assert float(cells['F']['offtrack_frac']) == pytest.approx((2 / 6 + 1 / 4) / 2)
    assert cells['F']['n_escaped'] == '2' and cells['C']['n_escaped'] == '0'


def test_e1_is_deterministic(tmp_path):
    root = tmp_path / 'deepracer'
    _synthetic_deepracer(root)
    a = ed.e1(root=root, out=tmp_path / 'a', budget=90_000)
    b = ed.e1(root=root, out=tmp_path / 'b', budget=90_000)
    for pa, pb in zip(a, b):
        assert pa.name == pb.name
        if pa.suffix != '.png':
            assert pa.read_bytes() == pb.read_bytes(), pa.name


# ------------------------------------------------------------------ E2

def test_e2_reproduces_the_i3_fixture_sign_flip():
    from tests.test_run_config import _REWARDS, _VALUES
    import torch
    assert torch.equal(torch.tensor(ed.I3_REWARDS, dtype=torch.float32), _REWARDS)
    assert torch.equal(torch.tensor(ed.I3_VALUES, dtype=torch.float32), _VALUES)
    res = ed.e2_compute()
    i3 = res['i3']
    assert i3['adv_fixed'] == pytest.approx(-6.0, abs=1e-4)
    assert i3['adv_bug'] == pytest.approx(1.4741, abs=1e-4)
    assert i3['adv_fixed'] < 0 < i3['adv_bug']
    # The shift decomposes exactly into gamma*V(s_0') plus the chained next-episode advantage.
    assert i3['adv_bug'] - i3['adv_fixed'] == pytest.approx(i3['gamma_v0'] + i3['chained'], abs=1e-9)


def test_e2_terminal_grid_matches_the_closed_form():
    res = ed.e2_compute()
    g, rows = ed.GAMMA, res['terminal']
    assert rows
    for r in rows:
        assert r['adv_fixed'] == pytest.approx(r['r_T'] - r['V_T'], abs=1e-9)
        assert r['adv_bug'] == pytest.approx(r['r_T'] + g * r['V_0'] - r['V_T'], abs=1e-9)
        assert r['sign_flip'] == (r['adv_fixed'] < 0 < r['adv_bug'])
    assert any(r['sign_flip'] for r in rows) and not all(r['sign_flip'] for r in rows)


def test_e2_crash_preference_follows_the_derived_condition():
    res = ed.e2_compute()
    g = ed.GAMMA
    rows = res['crash_vs_continue']
    assert rows
    for r in rows:
        bug_prefers = g * (r['V_0'] - r['V_next']) > r['r_continue'] - r['r_crash']
        fixed_prefers = r['r_crash'] > r['r_continue'] + g * r['V_next']
        assert r['crash_preferred_bug'] == bug_prefers
        assert r['crash_preferred_fixed'] == fixed_prefers
    # The grid holds rows where only the bug prefers the crash.
    assert any(r['crash_preferred_bug'] and not r['crash_preferred_fixed'] for r in rows)
    assert 'V(s_0' in res['condition'] and 'gamma' in res['condition']


def test_e2_writes_labelled_tables_and_condition(tmp_path):
    written = ed.e2(out=tmp_path)
    names = {p.name for p in written}
    for n in ('e2_terminal.csv', 'e2_terminal.tex', 'e2_crash_vs_continue.csv', 'e2_crash_vs_continue.tex',
              'e2_condition.txt'):
        assert n in names
    _assert_labelled(written)
    again = ed.e2(out=tmp_path / 'again')
    assert [p.read_bytes() for p in written] == [p.read_bytes() for p in again]


# ------------------------------------------------------------------ E3 jobs / run

def test_e3_jobs_are_the_declared_40_runs_on_the_adopted_configuration(tmp_path):
    from testbed import sweep
    from testbed.gates import v8_config
    import dataclasses
    overrides, budget, _ = sweep.v8_inputs()
    jobs = ed.e3_jobs(tmp_path, budget)
    assert len(jobs) == 40 and budget == 1_000_000
    arms = {(j.cell_id, j.archived_dones_bug, j.cfg['num_frames']) for j in jobs}
    assert arms == {('k1_fixed', False, 1), ('k1_bug', True, 1), ('k4_fixed', False, 4), ('k4_bug', True, 4)}
    assert sorted({j.seed for j in jobs}) == list(range(10))
    # The fixed arms are exactly the confirmatory T2v8 k1 / k4 configurations.
    for k in (1, 4):
        want = dataclasses.asdict(v8_config(**overrides, **sweep.V8_CELL_EXTRAS['T2v8'][f'k{k}']))
        assert all(j.cfg == want for j in jobs if j.cfg['num_frames'] == k)
    recorded = json.loads((ed.REPO / 'deepracer/sweeps/T2v8/k1__seed0.json').read_text())['config']
    k1 = next(j for j in jobs if j.cell_id == 'k1_fixed')
    assert json.loads(json.dumps(k1.cfg)) == recorded


def test_e3_cached_runs_are_skipped_only_when_config_budget_and_flag_match(tmp_path):
    job = ed.e3_jobs(tmp_path, 512)[0]
    assert ed.cached_ok(job) is False
    path = ed.result_path(tmp_path, job.cell_id, job.seed)
    rec = dict(config=job.cfg, budget=job.budget, archived_dones_bug=job.archived_dones_bug)
    path.write_text(json.dumps(rec))
    assert ed.cached_ok(job) is True
    for bad in (dict(rec, budget=1024), dict(rec, archived_dones_bug=not job.archived_dones_bug),
                dict(rec, config=dict(job.cfg, num_frames=7))):
        path.write_text(json.dumps(bad))
        with pytest.raises(SystemExit, match='refusing'):
            ed.cached_ok(job)


def test_e3_run_refuses_budget_or_limit_on_the_default_output(monkeypatch):
    monkeypatch.setattr(ed, '_execute', lambda *a, **k: pytest.fail('must not run'))
    for argv in (['e3-run', '--budget', '512'], ['e3-run', '--limit', '2'],
                 ['e3-run', '--budget', '512', '--out', str(ed.E3_DIR)]):
        with pytest.raises(SystemExit):
            ed.main(argv)


def test_e3_run_does_not_use_the_prereg_guard(tmp_path, monkeypatch):
    from testbed import sweep
    monkeypatch.setattr(sweep, 'assert_preregistered', lambda: pytest.fail('prereg guard used'))
    seen = []
    monkeypatch.setattr(ed, '_execute', lambda jobs, workers: seen.extend(jobs))
    assert ed.main(['e3-run', '--out', str(tmp_path), '--budget', '512', '--limit', '2']) == 0
    assert len(seen) == 2 and all(j.budget == 512 for j in seen)


def test_e3_run_one_writes_an_atomic_record_in_the_sweep_schema(tmp_path):
    job = next(j for j in ed.e3_jobs(tmp_path, 512) if j.cell_id == 'k1_bug' and j.seed == 0)
    path, status = ed.run_one(job)
    assert status == 'done'
    rec = json.loads(Path(path).read_text())
    for key in ('experiment', 'cell_id', 'seed', 'config', 'budget', 'window_fraction', 'finish_rate',
                'mean_length_final_window', 'crash_rate_final_window', 'mean_crash_position_final_window',
                'total_episodes', 'global_steps', 'wall_clock_seconds', 'normalized_distance'):
        assert key in rec, key
    assert rec['archived_dones_bug'] is True and rec['status'] == LABEL
    assert not list(tmp_path.glob('*.tmp'))
    assert ed.run_one(job)[1] == 'skipped'


# ------------------------------------------------------------------ E3 analyse

def _synthetic_e3(root: Path, n: int = 6):
    rng = np.random.default_rng(123)
    centre = {'k1_fixed': 0.63, 'k1_bug': 0.40, 'k4_fixed': 0.70, 'k4_bug': 0.45}
    values = {}
    for cell, c in centre.items():
        k = int(cell[1])
        values[cell] = list(np.round(c + 0.03 * rng.standard_normal(n), 6))
        for s, v in enumerate(values[cell]):
            rec = dict(experiment=ed.EXPERIMENT, cell_id=cell, seed=s, budget=1000,
                       archived_dones_bug=cell.endswith('bug'), config={'num_frames': k},
                       normalized_distance=float(v), status=LABEL)
            ed.result_path(root, cell, s).parent.mkdir(parents=True, exist_ok=True)
            ed.result_path(root, cell, s).write_text(json.dumps(rec))
    return values


def test_e3_analyse_on_synthetic_records(tmp_path):
    root, out = tmp_path / 'runs', tmp_path / 'out'
    values = _synthetic_e3(root)
    written = ed.e3_analyse(root=root, out=out)
    names = {p.name for p in written}
    for n in ('e3_arms.csv', 'e3_arms.tex', 'e3_differences.csv', 'e3_differences.tex', 'e3_runs.csv',
              'e3_testbed.pdf', 'e3_testbed.png'):
        assert n in names
    _assert_labelled(written)
    for p in written:
        if p.suffix in ('.csv', '.tex'):
            low = p.read_text().lower()
            assert not any(b in low for b in BANNED), (p.name, [b for b in BANNED if b in low])

    arms = {r['arm']: r for r in _read_csv(out / 'e3_arms.csv')}
    m, lo, hi = stats.iqm_ci(values['k1_bug'], rng=np.random.default_rng(0))
    assert float(arms['k1_bug']['iqm']) == pytest.approx(m)
    assert float(arms['k1_bug']['ci_lo']) == pytest.approx(lo) and float(arms['k1_bug']['ci_hi']) == pytest.approx(hi)
    assert arms['k1_bug']['n'] == '6'

    diffs = {r['contrast']: r for r in _read_csv(out / 'e3_differences.csv')}
    d, lo, hi = stats.iqm_diff_ci(values['k4_bug'], values['k4_fixed'], rng=np.random.default_rng(0))
    row = diffs['bug - fixed, k=4']
    assert float(row['estimate']) == pytest.approx(d)
    assert float(row['ci_lo']) == pytest.approx(lo) and float(row['ci_hi']) == pytest.approx(hi)
    assert set(diffs) == set(ed.CONTRAST_NAMES)
    gain = stats.iqm(values['k4_fixed']) - stats.iqm(values['k1_fixed'])
    cost1 = stats.iqm(values['k1_fixed']) - stats.iqm(values['k1_bug'])
    assert float(diffs['bug cost at k=1 - observability gain']['estimate']) == pytest.approx(cost1 - gain)

    again = ed.e3_analyse(root=root, out=tmp_path / 'again')
    for pa, pb in zip(written, again):
        if pa.suffix != '.png':
            assert pa.read_bytes() == pb.read_bytes(), pa.name


def test_e3_analyse_refuses_a_record_whose_flag_contradicts_its_arm(tmp_path):
    root = tmp_path / 'runs'
    _synthetic_e3(root)
    p = ed.result_path(root, 'k1_bug', 0)
    rec = json.loads(p.read_text())
    rec['archived_dones_bug'] = False
    p.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match='archived_dones_bug'):
        ed.e3_analyse(root=root, out=tmp_path / 'out')


def test_e3_fixed_arm_reproduces_the_confirmatory_sweep_record(tmp_path, monkeypatch):
    # A fixed-arm run must be the confirmatory T2v8 run: same endpoint numbers as
    # testbed.sweep._run_one for the same config, seed and budget.
    from testbed import sweep
    job = next(j for j in ed.e3_jobs(tmp_path / 'e3', 512) if j.cell_id == 'k1_fixed' and j.seed == 0)
    monkeypatch.setattr(sweep, 'SWEEP_DIR', tmp_path / 'sweeps')
    sweep_path, _ = sweep._run_one(('T2v8', 'T2v8', 'k1', job.cfg, 0, 512))
    ours = json.loads(Path(ed.run_one(job)[0]).read_text())
    theirs = json.loads(Path(sweep_path).read_text())
    for key in ('config', 'budget', 'window_fraction', 'finish_rate', 'mean_length_final_window',
                'crash_rate_final_window', 'mean_crash_position_final_window', 'total_episodes', 'global_steps',
                'normalized_distance'):
        assert ours[key] == theirs[key], key
