import numpy as np
import pytest

from analysis.deepracer_power import archived_window_sd, min_detectable_difference


def test_window_sd_shrinks_with_more_episodes():
    rng = np.random.default_rng(0)
    small = archived_window_sd(rng.normal(34, 8, 50), rng=np.random.default_rng(1))
    large = archived_window_sd(rng.normal(34, 8, 2000), rng=np.random.default_rng(1))
    assert large < small
    assert large == pytest.approx(8 / np.sqrt(2000), rel=0.2)


def test_mde_scales_with_seed_sd():
    a = min_detectable_difference(1.0, sims=150, rng=np.random.default_rng(0))
    b = min_detectable_difference(2.0, sims=150, rng=np.random.default_rng(0))
    assert 0 < a < b and b == pytest.approx(2 * a, rel=0.35)


# ================================================ final fix wave (I1, minors)

import analysis.deepracer_power as dp  # noqa: E402
from analysis import deepracer_verdicts as dv, stats  # noqa: E402


def test_family_settings_are_imported_from_the_verdicts():
    assert dp.ALPHA == dv.FAMILY_ALPHA and dp.FAMILY_SIZE == len(dv.FAMILY)
    assert dp.HOLM_ALPHA == dv.FAMILY_ALPHA / len(dv.FAMILY) and dp.N_SEEDS == dv.REQUIRED_SEEDS


def test_statement_keeps_every_key_and_adds_equivalence_power(monkeypatch):
    monkeypatch.setattr(dp, 'SIMS', 40)
    monkeypatch.setattr(dp, 'EQ_SIMS', 40)
    monkeypatch.setattr(dp, 'N_BOOT', 100)
    monkeypatch.setattr(stats, 'N_BOOT', 100)      # equivalence power uses stats.N_BOOT directly
    window = np.random.default_rng(0).normal(35, 8, 800)
    out = dp.statement(window)
    assert set(out) >= {'source', 'window_episodes', 'window_mean', 'within_seed_sd_of_window_mean',
                        'mde_steps', 'ci', 'n', 'power', 'sims', 'n_boot', 'grid_step', 'note'}
    eq = out['equivalence_power']
    assert set(eq) == {'x1', 'x3', 'x10'} and all(0.0 <= p <= 1.0 for p in eq.values())
    assert eq['x1'] >= eq['x10']
    assert out['equivalence_margin_steps'] == dv.EQ_MARGIN_STEPS and out['equivalence_ci'] == stats.CI


# ================================================ residual fix wave (item 2)

def test_equivalence_power_uses_the_decisions_own_n_boot(monkeypatch):
    # The equivalence-power simulation's inner bootstrap must match the
    # decision's own resample count (stats.N_BOOT), not a smaller stand-in.
    # SIMS/N_BOOT (the MDE grid search's own knobs, untouched by this fix)
    # are kept small too, purely so this test runs fast.
    monkeypatch.setattr(dp, 'SIMS', 20)
    monkeypatch.setattr(dp, 'N_BOOT', 50)
    monkeypatch.setattr(dp, 'EQ_SIMS', 3)      # only checking the n_boot kwarg passed through, not power
    seen = {}
    real_equivalence_power = stats.equivalence_power

    def spy(*a, **kw):
        seen['n_boot'] = kw.get('n_boot')
        return real_equivalence_power(*a, **kw)
    monkeypatch.setattr(stats, 'equivalence_power', spy)
    window = np.random.default_rng(0).normal(35, 8, 800)
    dp.statement(window)
    assert seen['n_boot'] == stats.N_BOOT


def test_statement_records_equivalence_n_boot_and_sims_and_mc_se(monkeypatch):
    monkeypatch.setattr(dp, 'SIMS', 20)
    monkeypatch.setattr(dp, 'N_BOOT', 50)
    monkeypatch.setattr(dp, 'EQ_SIMS', 40)
    monkeypatch.setattr(stats, 'N_BOOT', 100)
    window = np.random.default_rng(0).normal(35, 8, 800)
    out = dp.statement(window)
    assert out['equivalence_n_boot'] == stats.N_BOOT == 100
    assert out['equivalence_sims'] == dp.EQ_SIMS == 40
    se = out['equivalence_mc_se']
    assert set(se) == {'x1', 'x3', 'x10'}
    for k, p in out['equivalence_power'].items():
        assert se[k] == pytest.approx(np.sqrt(p * (1 - p) / dp.EQ_SIMS))
