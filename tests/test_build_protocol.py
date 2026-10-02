"""
Tests for the deterministic `protocol/protocol.yaml` builder (Plan 4 Task 8,
spec §3, §0.6). The real `protocol/protocol.yaml` is built in Task 10, not
here -- these tests only ever call `build()` against a tmp `results` fixture,
never the real `results/` tree, and never invoke the CLI against real inputs.
"""
import dataclasses
import json
import shutil
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_OVERRIDES = {'speed_noise_sigma': 0.04, 'mean_corner_spacing': 40.0, 'num_rays': 52}
FIXTURE_SIGHTED = 0.95


def _write_results_fixture(dst: Path) -> None:
    """The standard set of committed gate inputs `build()` consumes. Factored
    out so both the `results` fixture and the main()/--check round-trip test
    (which needs its own tmp results dir alongside a tmp repo tree) write the
    identical content."""
    from src.run_record import config_hash
    from testbed.gates import CEILING_RULE

    (dst / 'ceiling_gate_adopted.json').write_text(json.dumps(
        {'overrides': FIXTURE_OVERRIDES, 'ceiling_rule': CEILING_RULE,
         'ceilings': {'sighted_k1': FIXTURE_SIGHTED},
         't5_predictions': {'0.0': 'absent', '0.75': 'descriptive', '0.96': 'present'}}),
        encoding='utf-8')
    (dst / 'learnability_gate.json').write_text(json.dumps(
        {'passed': True, 'budget': 2_000_000, 'overrides': FIXTURE_OVERRIDES,
         'overrides_hash': config_hash(FIXTURE_OVERRIDES), 'ceiling': FIXTURE_SIGHTED}),
        encoding='utf-8')
    (dst / 'testbed_power.json').write_text(json.dumps(
        {'n': 12, 'budget': 2_000_000, 'overrides_hash': config_hash(FIXTURE_OVERRIDES)}),
        encoding='utf-8')
    (dst / 'benchmark_gate.json').write_text(json.dumps({
        'CartPole-v1': {'passed': True, 'dropped': False, 'variant_used': 'zoo'},
        'Acrobot-v1': {'passed': True, 'dropped': False, 'variant_used': 'zoo'},
        'LunarLander-v3': {'passed': False, 'dropped': True, 'variant_used': None}}),
        encoding='utf-8')
    (dst / 'deepracer_power.json').write_text(json.dumps({'mde_steps': {'x1': 1.0}}), encoding='utf-8')


@pytest.fixture
def results(tmp_path):
    _write_results_fixture(tmp_path)
    return tmp_path


def _build(results):
    import protocol.build_protocol as bp
    return bp.build(results, ROOT)


def test_builds_every_section_deterministically(results):
    a, b = _build(results), _build(results)
    assert a == b
    assert set(a) >= {'testbed', 'benchmarks', 'deepracer', 'statistics', 'predictions'}
    assert a['testbed']['budget'] == 2_000_000 and a['testbed']['seeds'] == list(range(12))
    assert set(a['benchmarks']['envs']) == {'CartPole-v1', 'Acrobot-v1'}
    assert set(a['deepracer']['cells']) == {'C', 'P', 'A', 'D', 'E', 'B', 'F'}
    assert all(len(c['hash']) == 16 for c in a['deepracer']['cells'].values())


def test_refuses_blocked_or_missing_inputs(results):
    (results / 'learnability_gate.json').write_text(json.dumps({'passed': False}))
    with pytest.raises(SystemExit):
        _build(results)
    (results / 'learnability_gate.json').unlink()
    with pytest.raises(SystemExit):
        _build(results)


@pytest.mark.parametrize('name,key,value,match', [
    ('ceiling_gate_adopted.json', 'ceiling_rule', None, 'ceiling_rule'),
    ('learnability_gate.json', 'ceiling', 0.5, 'dominated sighted_k1 ceiling'),
    ('learnability_gate.json', 'overrides', {'num_rays': 64}, 'overrides'),
    ('testbed_power.json', 'budget', 1_000_000, 'budget'),
    ('testbed_power.json', 'overrides_hash', '0' * 16, 'overrides_hash'),
])
def test_refuses_gate_inputs_that_fail_the_sweeps_cross_checks(results, name, key, value, match):
    # Plan 4 Task 9 ruling 7: build() applies testbed.sweep.check_gate_inputs
    # (imported, not copied) before building anything.
    d = json.loads((results / name).read_text())
    if value is None:
        d.pop(key)
    else:
        d[key] = value
    (results / name).write_text(json.dumps(d))
    with pytest.raises(SystemExit, match=match):
        _build(results)


def test_build_uses_the_sweeps_own_check_gate_inputs(results, monkeypatch):
    import protocol.build_protocol as bp
    import testbed.sweep as sweep
    assert bp.check_gate_inputs is sweep.check_gate_inputs
    seen = []
    monkeypatch.setattr(bp, 'check_gate_inputs', lambda *a: seen.append(a))
    _build(results)
    assert len(seen) == 1 and seen[0][0]['overrides'] == FIXTURE_OVERRIDES


def test_refuses_when_the_ceiling_gate_is_blocked(results):
    # Controller ruling 5: build() also refuses when the ceiling search
    # produced a 'blocked' verdict (results/ceiling_gate_blocked.json exists),
    # even if a stale ceiling_gate_adopted.json happens to be present too.
    (results / 'ceiling_gate_blocked.json').write_text('{}')
    with pytest.raises(SystemExit, match='ceiling gate blocked'):
        _build(results)


def test_refuses_when_every_benchmark_env_is_dropped(results):
    bench = json.loads((results / 'benchmark_gate.json').read_text())
    for env in bench:
        bench[env]['dropped'] = True
    (results / 'benchmark_gate.json').write_text(json.dumps(bench))
    with pytest.raises(SystemExit):
        _build(results)


def test_refuses_when_benchmark_gate_does_not_cover_every_declared_env(results):
    # Minor fix 4: results/benchmark_gate.json now carries all three envs in
    # the real repo, so a gate file missing one (or carrying a stray extra
    # key) is a data problem the builder should refuse rather than silently
    # treat the missing env as though it had never existed.
    bench = json.loads((results / 'benchmark_gate.json').read_text())
    del bench['LunarLander-v3']
    (results / 'benchmark_gate.json').write_text(json.dumps(bench))
    with pytest.raises(SystemExit):
        _build(results)

    bench = json.loads((results / 'benchmark_gate.json').read_text())
    bench['LunarLander-v3'] = {'passed': False, 'dropped': True, 'variant_used': None}
    bench['SomeOtherEnv-v1'] = {'passed': True, 'dropped': False, 'variant_used': 'zoo'}
    (results / 'benchmark_gate.json').write_text(json.dumps(bench))
    with pytest.raises(SystemExit):
        _build(results)


def test_cell_hash_matches_the_run_record_convention():
    import protocol.build_protocol as bp
    from src.run_record import config_hash
    f = {'reward': 'v1', 'num_frames': 1, 'stack_mode': 'ordered', 'fix_dones': False}
    assert bp.cell_hash(f) == config_hash(f)


def test_testbed_grids_come_from_sweep_v8_cell_extras(results):
    # Controller ruling 1: grid ids and hashes come from testbed/sweep.py's
    # V8_CELL_EXTRAS, not a hardcoded copy in the builder or its tests.
    from src.run_record import config_hash
    from testbed.gates import v8_config
    from testbed.sweep import V8_CELL_EXTRAS

    a = _build(results)
    overrides = json.loads((results / 'ceiling_gate_adopted.json').read_text())['overrides']
    grids = a['testbed']['grids']
    assert set(grids) == {'T2v8', 'T3v8', 'T4v8', 'T5v8'}
    for experiment, cells in grids.items():
        assert set(cells) == set(V8_CELL_EXTRAS[experiment])
        for cell_id, entry in cells.items():
            assert entry['extra'] == V8_CELL_EXTRAS[experiment][cell_id]
            assert len(entry['hash']) == 16
        # Fix round 1, item 1: the hash formula itself, for one cell, plus
        # distinctness within the experiment (a copy/paste bug that hashed
        # the same config for every cell would slip past a length-only check).
        one_cell, one_extra = next(iter(V8_CELL_EXTRAS[experiment].items()))
        expected = config_hash(dataclasses.asdict(v8_config(**overrides, **one_extra)))
        assert cells[one_cell]['hash'] == expected
        assert len({entry['hash'] for entry in cells.values()}) == len(cells)
    assert len(a['testbed']['overrides_hash']) == 16


def test_t3_baseline_is_t2v8_k1(results):
    # Controller ruling 1: T3v8 has no k1 cell of its own; its blind baseline
    # is T2v8's k1 cell (same config).
    a = _build(results)
    assert a['testbed']['t3_baseline'] == 'T2v8/k1'


def test_testbed_section_copies_reference_check_fields_with_get(results):
    # Controller ruling 3: the test fixture's ceiling_gate_adopted.json has no
    # reference_check_ok / max_class_over_reference / reference_check_by_inertia,
    # so the builder must use .get and not raise.
    a = _build(results)
    t = a['testbed']
    assert t.get('reference_check_ok') is None
    assert t.get('max_class_over_reference') is None
    assert t.get('reference_check_by_inertia') is None

    adopted = json.loads((results / 'ceiling_gate_adopted.json').read_text())
    adopted['reference_check_ok'] = True
    adopted['max_class_over_reference'] = 1.05
    adopted['reference_check_by_inertia'] = {'0.0': 1.05}
    (results / 'ceiling_gate_adopted.json').write_text(json.dumps(adopted))
    a2 = _build(results)
    assert a2['testbed']['reference_check_ok'] is True
    assert a2['testbed']['max_class_over_reference'] == 1.05
    assert a2['testbed']['reference_check_by_inertia'] == {'0.0': 1.05}


def test_benchmarks_section_uses_arms_and_seeds_constants(results):
    # Controller ruling 4: arms = list(ARMS) from benchmarks.envs, seeds =
    # list(SEEDS) from benchmarks.sweep (the 10-seed grid, not gate.py's 5).
    from benchmarks.envs import ARMS
    from benchmarks.sweep import SEEDS

    a = _build(results)
    assert a['benchmarks']['arms'] == list(ARMS)
    assert a['benchmarks']['seeds'] == list(SEEDS)
    assert len(a['benchmarks']['seeds']) == 10


def test_deepracer_section_has_significance_dict(results, monkeypatch):
    # Controller ruling 3; final review minor: family_alpha and mde_ci are
    # imported (analysis.deepracer_verdicts / analysis.deepracer_power), not literals.
    import protocol.build_protocol as bp
    from analysis.deepracer_power import CI as MDE_CI
    from analysis.deepracer_verdicts import FAMILY_ALPHA
    a = _build(results)
    assert a['deepracer']['significance'] == dict(
        method='Holm over one-sided bootstrap p-values', family_alpha=FAMILY_ALPHA, mde_ci=MDE_CI)
    assert a['deepracer']['power'] == {'mde_steps': {'x1': 1.0}}
    monkeypatch.setattr(bp, 'DR_FAMILY_ALPHA', 0.123)
    monkeypatch.setattr(bp, 'MDE_CI', 0.456)
    sig = _build(results)['deepracer']['significance']
    assert (sig['family_alpha'], sig['mde_ci']) == (0.123, 0.456)


def test_testbed_thresholds_are_split_and_imported(results):
    # Fix round 1, item 3: 'thresholds' is split into ceiling_gate_thresholds
    # (G1-G5, provenance of what the ceiling gate already applied) and
    # analysis_thresholds (what the T2-T5 confirmatory verdicts apply), both
    # imported from the modules that own them, not retyped.
    from testbed.gates import T5_ABSENT_GAP, T5_PRESENT_GAP, THRESHOLDS
    from analysis.testbed_v8_verdicts import (MARGIN, T4_CI_QUANTILES, T4_MIN_CRASH_RATE, T4_N_BOOT,
                                              T4_SLOPE_BAND)

    a = _build(results)
    t = a['testbed']
    assert 'thresholds' not in t
    assert t['ceiling_gate_thresholds'] == THRESHOLDS
    assert t['analysis_thresholds'] == dict(
        margin=MARGIN, t4_slope_band=list(T4_SLOPE_BAND), t4_min_crash_rate=T4_MIN_CRASH_RATE,
        t4_n_boot=T4_N_BOOT, t4_ci_quantiles=list(T4_CI_QUANTILES),
        t5_present_gap=T5_PRESENT_GAP, t5_absent_gap=T5_ABSENT_GAP)
    assert t['margin'] == MARGIN


def test_deepracer_section_has_every_analysis_constant_imported(results):
    # Fix round 1, item 2: the deepracer section must carry every literal
    # analysis/deepracer_verdicts.py applies, sourced from that module's own
    # constants, including the fields the original builder omitted
    # (plateau_max_rise, endpoint_fraction, min_final_step, required_seeds).
    from analysis.deepracer_verdicts import (
        BIN, C_REPRODUCE_MIN, CELL_ESCAPE_MIN, ENDPOINT_FRACTION, EQ_MARGIN_STEPS,
        ESCAPE_PRIMARY_MEAN, ESCAPE_SECONDARY_RISE, FAMILY, MIN_FINAL_STEP,
        PLATEAU_BAND, PLATEAU_MAX_RISE, REQUIRED_SEEDS,
    )
    from analysis.geometry_prediction import GEOMETRY_TOLERANCE

    a = _build(results)
    d = a['deepracer']
    assert d['bin_steps'] == BIN
    assert d['plateau_band'] == list(PLATEAU_BAND)
    assert d['plateau_max_rise'] == PLATEAU_MAX_RISE
    assert d['escape_primary_mean'] == ESCAPE_PRIMARY_MEAN
    assert d['escape_secondary_rise'] == ESCAPE_SECONDARY_RISE
    assert d['cell_escape_min'] == CELL_ESCAPE_MIN
    assert d['c_reproduce_min'] == C_REPRODUCE_MIN
    assert d['endpoint_fraction'] == ENDPOINT_FRACTION
    assert d['min_final_step'] == MIN_FINAL_STEP
    assert d['required_seeds'] == REQUIRED_SEEDS
    assert d['family'] == list(FAMILY)
    assert d['d_equiv_a_margin_steps'] == EQ_MARGIN_STEPS
    assert d['geometry_tolerance'] == GEOMETRY_TOLERANCE


def test_statistics_section_is_imported_from_analysis_stats(results):
    from analysis import stats

    a = _build(results)
    assert a['statistics']['n_boot'] == stats.N_BOOT
    assert a['statistics']['ci'] == stats.CI
    assert a['statistics']['rng_seed'] == stats.RNG_SEED


def test_benchmarks_margin_is_imported_from_benchmark_verdicts(results):
    from analysis.benchmark_verdicts import MARGIN

    a = _build(results)
    assert a['benchmarks']['margin'] == MARGIN


def test_predictions_yaml_has_verbatim_keys_and_operationalised():
    # Controller ruling 2.
    preds = yaml.safe_load((ROOT / 'protocol' / 'predictions.yaml').read_text())
    assert preds['testbed']['T2'] == (
        "k=2 > k=1 (superiority); k=3 and k=4 equivalent to k=2 within ±0.05")
    assert preds['testbed']['T3'] == (
        "repeated equivalent to k=1 within ±0.05; ordered k=4, sighted and GRU each > k=1; "
        "shuffled between k=1 and ordered k=4")
    assert preds['testbed']['T4'] == (
        "on crash episodes, regressing mean crash distance on corner position gives a slope "
        "in [0.8, 1.2]; not testable if blind crash rate < 5% in any arm")
    assert preds['testbed']['T5'] == (
        "the (k=4 − k=1) effect is present where the ceiling gap ≥ 0.10, equivalent to 0 "
        "within ±0.05 where the gap < 0.03, descriptive otherwise")
    assert preds['benchmarks'] == (
        "k=1 < full; k=2 and k=4 equivalent to full within ±0.05 normalised; repeated "
        "equivalent to k=1 within ±0.05; shuffled strictly between k=1 and ordered k=4")
    assert preds['deepracer']['H_obs'] == (
        "C plateaus; A and D escape and are equivalent; E does not escape; B shows at most a "
        "small effect; F does not escape")
    assert preds['deepracer']['H_reward'] == "B escapes; A does not"
    assert preds['deepracer']['H_capacity'] == "E escapes with A; D falls between C and A"
    assert preds['deepracer']['H_dones'] == "F escapes"
    assert preds['deepracer']['none'] == "no cell other than P escapes"
    assert preds['deepracer']['geometry'] == (
        "cell C's IQM endpoint within ±20% of the registered procedure's predicted step")

    ops = preds['operationalised']
    assert ops['H_obs_B'] == "B does not escape (cell-level escape rule)"
    assert ops['D_equiv_A'] == "D−A endpoint CI inside ±10 steps; outside the Holm family"
    assert ops['T3_baseline'] == "k=1 is T2v8's k1 cell (same config)"
    # Final review I1/I3: the three-way labels and the actual families are stated.
    assert 'inconclusive' in ops['labels'] and 'does not intersect [−m, m]' in ops['labels']
    assert 'A,D,E,B,F' in ops['families'] and 'intersection-union' in ops['families']
    assert 'family alpha 0.05' in ops['deepracer_significance']
    assert 'family alpha 0.025' in ops['T3_significance']
    assert 'run failed' in ops['run_failed'] and '|IQM(full)|' in ops['benchmark_normalisation']


def test_deviations_yaml_entries_are_well_formed():
    # Empty at the freeze; after it, only logged entries of a kind analysis/all.py
    # acts on, each with its date, reason and outcome_data_seen flag.
    entries = yaml.safe_load((ROOT / 'protocol' / 'deviations.yaml').read_text(encoding='utf-8'))
    assert isinstance(entries, list)
    for e in entries:
        assert e['kind'] in ('input arrived', 'run failed')
        assert {'date', 'what', 'reason', 'outcome_data_seen'} <= set(e)


def test_significance_text_family_alpha_and_size_match_the_registered_constants():
    # The deepracer_significance / T3_significance text names each family's
    # alpha and member count (m); these must match what the code actually
    # uses (analysis.deepracer_verdicts.FAMILY_ALPHA/FAMILY and
    # analysis.testbed_v8_verdicts.T3_FAMILY_ALPHA/T3_FAMILY), not just be
    # retyped by hand -- this is what makes the "Holm step j = 1..m, one-sided
    # level alpha/(m-j+1)" wording checkable against reality.
    import re
    from analysis.deepracer_verdicts import FAMILY, FAMILY_ALPHA
    from analysis.testbed_v8_verdicts import T3_FAMILY, T3_FAMILY_ALPHA
    preds = yaml.safe_load((ROOT / 'protocol' / 'predictions.yaml').read_text(encoding='utf-8'))
    ops = preds['operationalised']

    def _parse(text):
        alpha = float(re.search(r'family alpha ([\d.]+)', text).group(1))
        m = int(re.search(r'\(m=(\d+) members\)', text).group(1))
        return alpha, m

    dr_alpha, dr_m = _parse(ops['deepracer_significance'])
    assert dr_alpha == FAMILY_ALPHA and dr_m == len(FAMILY)
    t3_alpha, t3_m = _parse(ops['T3_significance'])
    assert t3_alpha == T3_FAMILY_ALPHA and t3_m == len(T3_FAMILY)
    # The text's "j = 1..m" / "alpha/(m-j+1)" wording is unambiguous only if
    # it agrees with what summary.md actually prints ("Holm step i+1" for the
    # 0-indexed step i the code assigns -- see analysis/all.py's _interval):
    # step j=1 (smallest p) must be tested at alpha/m, and step j=m at alpha.
    assert dr_alpha / dr_m == pytest.approx(FAMILY_ALPHA / len(FAMILY))
    assert dr_alpha / 1 == pytest.approx(FAMILY_ALPHA)


def _reorder(obj):
    """Recursively reverse every dict's key order, leaving values equal."""
    if isinstance(obj, dict):
        return {k: _reorder(obj[k]) for k in reversed(list(obj))}
    if isinstance(obj, list):
        return [_reorder(v) for v in obj]
    return obj


def test_build_is_deterministic_regardless_of_input_json_key_order(results, tmp_path):
    # Fix round 1, item 7: really shuffle the physical key order in the input
    # JSON files (not just call build() twice on the same fixture) and check
    # the resulting protocol content -- and its sorted-keys YAML text -- come
    # out identical either way.
    a = _build(results)

    shuffled = tmp_path / 'shuffled_results'
    shuffled.mkdir()
    for name in ('ceiling_gate_adopted.json', 'learnability_gate.json', 'testbed_power.json',
                 'benchmark_gate.json', 'deepracer_power.json'):
        obj = json.loads((results / name).read_text())
        (shuffled / name).write_text(json.dumps(_reorder(obj)), encoding='utf-8')

    b = _build(shuffled)
    assert a == b
    text_a = yaml.safe_dump(a, sort_keys=True, allow_unicode=True)
    text_b = yaml.safe_dump(b, sort_keys=True, allow_unicode=True)
    assert text_a == text_b


def _write_repo_tree(root: Path, results_dir: Path) -> None:
    """A minimal repo tree main()/--check can run against: the real
    pace/cells.yaml and protocol/predictions.yaml (read-only copies, never
    the real results/), plus a fixture results/ dir."""
    (root / 'pace').mkdir(parents=True)
    shutil.copy(ROOT / 'pace' / 'cells.yaml', root / 'pace' / 'cells.yaml')
    (root / 'protocol').mkdir(parents=True)
    shutil.copy(ROOT / 'protocol' / 'predictions.yaml', root / 'protocol' / 'predictions.yaml')
    (root / 'deepracer' / 'configs').mkdir(parents=True)
    shutil.copy(ROOT / 'deepracer' / 'configs' / 'hyper_params.yaml',
                root / 'deepracer' / 'configs' / 'hyper_params.yaml')
    _write_results_fixture(results_dir)


def test_main_check_round_trip(tmp_path, monkeypatch):
    # Minor fix 6: main()/--check against a tmp tree only -- never the real
    # repo's protocol/protocol.yaml or results/. bp.REPO is monkeypatched so
    # every path main() touches (results/, pace/cells.yaml,
    # protocol/predictions.yaml, and the protocol.yaml it writes/checks)
    # resolves under tmp_path.
    import protocol.build_protocol as bp

    repo = tmp_path / 'repo'
    results_dir = repo / 'results'
    results_dir.mkdir(parents=True)
    _write_repo_tree(repo, results_dir)
    monkeypatch.setattr(bp, 'REPO', repo)

    target = repo / 'protocol' / 'protocol.yaml'
    assert not target.exists()
    assert bp.main(['--check']) == 1          # nothing written yet -> differs

    assert bp.main([]) == 0                   # writes protocol.yaml
    assert target.exists()
    assert bp.main(['--check']) == 0          # matches what was just written

    target.write_text(target.read_text(encoding='utf-8') + '\n# tampered\n', encoding='utf-8')
    assert bp.main(['--check']) == 1          # tampered file no longer matches the inputs


def test_deepracer_ppo_hyperparameters_are_frozen_from_the_run_source(results):
    # Fix round 1, item 2a: the PPO hyperparameters run.py records in each
    # manifest, read through src.run_record's own key list and file path.
    from src.run_record import HYPER_PARAMS_FILE, MANIFEST_HPARAM_KEYS, manifest_hparams
    hp = yaml.safe_load((ROOT / 'deepracer' / HYPER_PARAMS_FILE).read_text())
    ppo = _build(results)['deepracer']['ppo']
    assert ppo == manifest_hparams(hp) and tuple(ppo) == MANIFEST_HPARAM_KEYS


def test_benchmark_budget_zoo_and_eval_episodes_are_frozen_per_env(results):
    # Fix round 1, item 2b: imported from benchmarks.envs / benchmarks.sweep.
    from benchmarks.envs import ENV_SPECS
    from benchmarks.sweep import EVAL_EPISODES
    b = _build(results)['benchmarks']
    assert set(b['budget']) == set(b['zoo']) == set(b['envs'])
    for env in b['envs']:
        assert b['budget'][env] == ENV_SPECS[env]['zoo']['n_timesteps']
        assert b['zoo'][env] == ENV_SPECS[env]['zoo']
    assert b['eval_episodes'] == EVAL_EPISODES


# ============================================================ final fix wave

def test_statistics_records_the_actual_families_imported(results):
    # Final review I3: the DeepRacer and T3 Holm families, the intersection-union
    # rule for everything else, and the testbed power's family size.
    from analysis import stats
    from analysis.deepracer_verdicts import FAMILY, FAMILY_ALPHA
    from analysis.testbed_power import FAMILY_SIZE
    from analysis.testbed_v8_verdicts import T3_BASELINE, T3_FAMILY, T3_FAMILY_ALPHA
    st = _build(results)['statistics']
    fam = st['multiplicity']['families']
    assert fam['deepracer'] == dict(members=list(FAMILY), versus='C', one_sided_alpha=FAMILY_ALPHA)
    assert fam['testbed_T3'] == dict(members=list(T3_FAMILY), versus=T3_BASELINE,
                                     one_sided_alpha=T3_FAMILY_ALPHA)
    assert set(fam) == {'deepracer', 'testbed_T3'}
    assert st['multiplicity']['method'] == stats.LABEL_RULES['holm_family']
    assert st['multiplicity']['other_predictions'] == stats.LABEL_RULES['other_predictions']
    assert st['multiplicity']['single_comparisons'] == stats.LABEL_RULES['single_comparison']
    assert st['multiplicity']['testbed_power_family_size'] == FAMILY_SIZE
    assert 'conservative' in st['multiplicity']['testbed_power_note']
    for k in ('superiority', 'equivalence', 'prediction'):
        assert st[k] == stats.LABEL_RULES[k]


def test_refuses_when_the_adopted_gate_has_no_t5_predictions(results):
    import protocol.build_protocol as bp
    adopted = json.loads((results / 'ceiling_gate_adopted.json').read_text())
    del adopted['t5_predictions']
    (results / 'ceiling_gate_adopted.json').write_text(json.dumps(adopted))
    with pytest.raises(SystemExit, match='t5_predictions'):
        bp.build(results, ROOT)


def test_a_failed_reference_check_is_recorded_not_refused(results):
    # Ruling (minors): spec "reported with the gate"; plan: report, don't tune.
    adopted = json.loads((results / 'ceiling_gate_adopted.json').read_text())
    adopted.update(reference_check_ok=False, max_class_over_reference=1.04)
    (results / 'ceiling_gate_adopted.json').write_text(json.dumps(adopted))
    t = _build(results)['testbed']
    assert t['reference_check_ok'] is False and t['max_class_over_reference'] == 1.04


def test_t3_baseline_is_imported(results):
    from analysis.testbed_v8_verdicts import T3_BASELINE
    assert _build(results)['testbed']['t3_baseline'] == T3_BASELINE == 'T2v8/k1'
