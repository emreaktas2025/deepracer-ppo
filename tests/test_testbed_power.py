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


@pytest.fixture(autouse=True)
def _fast_equivalence_sims(monkeypatch):
    # The registered values (1,000 sims at stats.N_BOOT resamples) take minutes.
    from analysis import stats
    monkeypatch.setattr(testbed_power, 'EQ_SIMS', 12)
    monkeypatch.setattr(stats, 'N_BOOT', 60)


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
    assert out['n'] == 20 == testbed_power.SEED_CAP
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
    testbed_power.main()
    out = json.loads((tmp_path / 'results' / 'testbed_power.json').read_text())
    assert set(out) >= {'sd', 'n_raw', 'n', 'delta', 'alpha', 'family_size', 'power', 'source', 'budget',
                        'overrides_hash'}
    assert 0.0 <= out['equivalence_power'] <= 1.0
    assert out['equivalence_margin'] == MARGIN and out['equivalence_ci'] == stats.CI
    assert out['equivalence_n'] == out['n'] and out['t3_family_size'] == len(T3_FAMILY)
    assert out['family_size'] == testbed_power.FAMILY_SIZE == 5 and 'conservative' in out['family_size_note']


# ===================== seed-count amendment (user decision 2026-09-30)

@pytest.mark.parametrize('per_seed', [[0.70, 0.70, 0.70, 0.70, 0.70],      # SD 0
                                      [0.70, 0.72, 0.74, 0.71, 0.73],      # small SD
                                      [0.30, 0.70, 0.50, 0.90, 0.10]])     # large SD
def test_n_is_the_cap_regardless_of_sd(tmp_path, monkeypatch, per_seed):
    _gate(tmp_path, per_seed=per_seed)
    monkeypatch.setattr(testbed_power, 'REPO', tmp_path)
    testbed_power.main()
    out = json.loads((tmp_path / 'results' / 'testbed_power.json').read_text())
    assert out['n'] == 20 == testbed_power.SEED_CAP
    assert out['n_superiority'] == seeds_for_power(out['sd'])      # the old rule, kept as provenance
    assert out['equivalence_n'] == 20
    assert isinstance(out['seed_rule'], str) and out['seed_rule']


def test_n_superiority_is_computed_by_the_old_rule(tmp_path, monkeypatch):
    _gate(tmp_path)    # SD ~0.016: raw 4, floored to 10
    monkeypatch.setattr(testbed_power, 'REPO', tmp_path)
    testbed_power.main()
    out = json.loads((tmp_path / 'results' / 'testbed_power.json').read_text())
    assert out['n_raw'] == testbed_power._n_raw(out['sd'], 0.10, 0.05, 5, 0.80)
    assert out['n_superiority'] == 10 and out['n'] == 20


def test_equivalence_uses_the_decisions_own_resample_count(tmp_path, monkeypatch):
    from analysis import stats
    _gate(tmp_path)
    monkeypatch.setattr(testbed_power, 'REPO', tmp_path)
    calls = []
    real = stats.equivalence_power

    def spy(sd, n, margin, sims, n_boot, ci, rng):
        calls.append((n, sims, n_boot))
        return real(sd, n, margin, sims=sims, n_boot=n_boot, ci=ci, rng=rng)

    monkeypatch.setattr(stats, 'equivalence_power', spy)
    testbed_power.main()
    out = json.loads((tmp_path / 'results' / 'testbed_power.json').read_text())
    assert out['equivalence_n_boot'] == stats.N_BOOT
    assert not hasattr(testbed_power, 'EQ_N_BOOT')
    assert [c[0] for c in calls] == [20, 10] and {c[2] for c in calls} == {stats.N_BOOT}
    sims = out['equivalence_sims']
    p = out['equivalence_power']
    assert out['equivalence_power_mc_se'] == pytest.approx((p * (1 - p) / sims) ** 0.5)
    assert out['equivalence_n_superiority'] == 10
    assert 0.0 <= out['equivalence_power_at_n_superiority'] <= 1.0
    assert out['equivalence_power_at_n_superiority_mc_se'] >= 0.0


def test_registered_equivalence_sims_match_deepracer_power(monkeypatch):
    from analysis import deepracer_power
    monkeypatch.undo()      # drop the autouse speed-up: read the registered value
    assert testbed_power.EQ_SIMS == deepracer_power.EQ_SIMS == 1_000


def test_superiority_power_at_the_cap(tmp_path, monkeypatch):
    _gate(tmp_path)
    monkeypatch.setattr(testbed_power, 'REPO', tmp_path)
    testbed_power.main()
    out = json.loads((tmp_path / 'results' / 'testbed_power.json').read_text())
    assert out['superiority_power'] == pytest.approx(
        testbed_power.superiority_power(out['sd'], 20, 0.10, 0.05, 5))
    # the old rule's n reaches its target; the cap is at least as powerful
    assert testbed_power.superiority_power(0.0394, 10, 0.10, 0.05, 5) >= 0.80
    assert out['superiority_power'] >= out['superiority_power_at_n_superiority']
    assert 0.0 <= out['superiority_power'] <= 1.0
