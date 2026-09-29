"""
Tests for the deterministic `protocol/protocol.yaml` builder (Plan 4 Task 8,
spec §3, §0.6). The real `protocol/protocol.yaml` is built in Task 10, not
here -- these tests only ever call `build()` against a tmp `results` fixture,
never the real `results/` tree, and never invoke the CLI against real inputs.
"""
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def results(tmp_path):
    (tmp_path / 'ceiling_gate_adopted.json').write_text(json.dumps(
        {'overrides': {'speed_noise_sigma': 0.04, 'mean_corner_spacing': 40.0, 'num_rays': 52},
         't5_predictions': {'0.0': 'absent', '0.75': 'descriptive', '0.96': 'present'}}))
    (tmp_path / 'learnability_gate.json').write_text(json.dumps({'passed': True, 'budget': 2_000_000}))
    (tmp_path / 'testbed_power.json').write_text(json.dumps({'n': 12}))
    (tmp_path / 'benchmark_gate.json').write_text(json.dumps({
        'CartPole-v1': {'passed': True, 'dropped': False, 'variant_used': 'zoo'},
        'Acrobot-v1': {'passed': True, 'dropped': False, 'variant_used': 'zoo'},
        'LunarLander-v3': {'passed': False, 'dropped': True, 'variant_used': None}}))
    (tmp_path / 'deepracer_power.json').write_text(json.dumps({'mde_steps': {'x1': 1.0}}))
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


def test_cell_hash_matches_the_run_record_convention():
    import protocol.build_protocol as bp
    from src.run_record import config_hash
    f = {'reward': 'v1', 'num_frames': 1, 'stack_mode': 'ordered', 'fix_dones': False}
    assert bp.cell_hash(f) == config_hash(f)


def test_testbed_grids_come_from_sweep_v8_cell_extras(results):
    # Controller ruling 1: grid ids and hashes come from testbed/sweep.py's
    # V8_CELL_EXTRAS, not a hardcoded copy in the builder or its tests.
    from testbed.sweep import V8_CELL_EXTRAS

    a = _build(results)
    grids = a['testbed']['grids']
    assert set(grids) == {'T2v8', 'T3v8', 'T4v8', 'T5v8'}
    for experiment, cells in grids.items():
        assert set(cells) == set(V8_CELL_EXTRAS[experiment])
        for cell_id, entry in cells.items():
            assert entry['extra'] == V8_CELL_EXTRAS[experiment][cell_id]
            assert len(entry['hash']) == 16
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


def test_deepracer_section_has_significance_dict(results):
    # Controller ruling 3.
    a = _build(results)
    assert a['deepracer']['significance'] == dict(
        method='Holm over one-sided bootstrap p-values', family_alpha=0.05, mde_ci=0.98)
    assert a['deepracer']['power'] == {'mde_steps': {'x1': 1.0}}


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

    assert preds['operationalised'] == {
        'H_obs_B': "B does not escape (cell-level escape rule)",
        'H_capacity_D': "stats.between(C, D, A) on per-seed endpoints",
        'D_equiv_A': "D−A endpoint CI inside ±10 steps; outside the Holm family",
        'T3_baseline': "k=1 is T2v8's k1 cell (same config)",
        'deepracer_significance': (
            "Holm over one-sided bootstrap p-values, family alpha 0.05, family A,D,E,B,F"),
    }


def test_deviations_yaml_is_an_empty_list():
    assert yaml.safe_load((ROOT / 'protocol' / 'deviations.yaml').read_text()) == []


def test_build_is_deterministic_across_key_order(results):
    a = _build(results)
    text1 = yaml.safe_dump(a, sort_keys=True, allow_unicode=True)
    text2 = yaml.safe_dump(_build(results), sort_keys=True, allow_unicode=True)
    assert text1 == text2
