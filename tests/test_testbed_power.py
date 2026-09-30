from analysis.testbed_power import seeds_for_power


def test_known_values_with_floor_and_cap():
    assert seeds_for_power(0.05) == 10          # n_raw = 6  -> floor
    assert seeds_for_power(0.08) == 15          # n_raw = 15
    assert seeds_for_power(0.10) == 20          # n_raw = 24 -> cap


def test_monotone_in_sd():
    assert seeds_for_power(0.06) <= seeds_for_power(0.07) <= seeds_for_power(0.09)


# Final fix wave: the power file records the budget and overrides hash it was
# computed for, and is written atomically; a BLOCKED gate is refused clearly.
import json  # noqa: E402

import pytest  # noqa: E402

import analysis.testbed_power as testbed_power  # noqa: E402


def _gate(tmp_path, **kw):
    (tmp_path / 'results').mkdir(exist_ok=True)
    gate = dict(budget=2_000_000, passed=True, per_seed=[0.70, 0.72, 0.74, 0.71, 0.73],
                overrides={'num_rays': 52}, overrides_hash='abcdef0123456789')
    gate.update(kw)
    (tmp_path / 'results' / 'learnability_gate.json').write_text(json.dumps(gate))


def test_power_records_budget_and_overrides_hash(tmp_path, monkeypatch):
    _gate(tmp_path)
    monkeypatch.setattr(testbed_power, 'REPO', tmp_path)
    testbed_power.main()
    out = json.loads((tmp_path / 'results' / 'testbed_power.json').read_text())
    assert out['budget'] == 2_000_000 and out['overrides_hash'] == 'abcdef0123456789'
    assert out['n'] == 10
    assert not list((tmp_path / 'results').glob('*.tmp'))


@pytest.mark.parametrize('kw', [dict(passed=False, budget=None), dict(budget=None),
                                dict(overrides_hash=None)])
def test_power_refuses_a_blocked_or_unprovenanced_gate(tmp_path, monkeypatch, kw):
    _gate(tmp_path, **kw)
    monkeypatch.setattr(testbed_power, 'REPO', tmp_path)
    with pytest.raises(SystemExit):
        testbed_power.main()
    assert not (tmp_path / 'results' / 'testbed_power.json').exists()


# ================================================ final fix wave (I1, I3)

def test_power_adds_equivalence_power_and_keeps_every_key(tmp_path, monkeypatch):
    from analysis import stats
    from analysis.testbed_v8_verdicts import MARGIN, T3_FAMILY
    _gate(tmp_path)
    monkeypatch.setattr(testbed_power, 'REPO', tmp_path)
    monkeypatch.setattr(testbed_power, 'EQ_SIMS', 40)
    monkeypatch.setattr(testbed_power, 'EQ_N_BOOT', 100)
    testbed_power.main()
    out = json.loads((tmp_path / 'results' / 'testbed_power.json').read_text())
    assert set(out) >= {'sd', 'n_raw', 'n', 'delta', 'alpha', 'family_size', 'power', 'source', 'budget',
                        'overrides_hash'}
    assert 0.0 <= out['equivalence_power'] <= 1.0
    assert out['equivalence_margin'] == MARGIN and out['equivalence_ci'] == stats.CI
    assert out['equivalence_n'] == out['n'] and out['t3_family_size'] == len(T3_FAMILY)
    assert out['family_size'] == testbed_power.FAMILY_SIZE == 5 and 'conservative' in out['family_size_note']
