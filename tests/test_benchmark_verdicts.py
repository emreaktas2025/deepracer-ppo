import numpy as np

from analysis.benchmark_verdicts import env_verdict


def _r(v):
    return [v + 0.5 * i for i in range(10)]


def test_predicted_pattern_holds():
    recs = {'full': _r(500), 'masked_k1': _r(100), 'masked_k2': _r(498), 'masked_k4': _r(500),
            'masked_k4_repeated': _r(101), 'masked_k4_shuffled': _r(300), 'masked_gru': _r(450)}
    v = env_verdict(recs, np.random.default_rng(0))
    assert v['prediction_holds'] and abs(v['normalized']['full'] - 1.0) < 0.02


def test_capacity_leak_breaks_it():
    recs = {'full': _r(500), 'masked_k1': _r(100), 'masked_k2': _r(498), 'masked_k4': _r(500),
            'masked_k4_repeated': _r(400), 'masked_k4_shuffled': _r(300), 'masked_gru': _r(450)}
    assert not env_verdict(recs, np.random.default_rng(0))['prediction_holds']


# ================================================ final fix wave (C1, I1)

import pytest  # noqa: E402

from analysis import stats  # noqa: E402


def _acrobot_like():
    # Negative returns: full reaches about -80, the blind k=1 arm about -300.
    # Dividing by IQM(full) < 0 flipped every direction (k1 "above" full).
    return {'full': _r(-82), 'masked_k1': _r(-302), 'masked_k2': _r(-82.2), 'masked_k4': _r(-82),
            'masked_k4_repeated': _r(-301), 'masked_k4_shuffled': _r(-190), 'masked_gru': _r(-100)}


def test_negative_returns_keep_their_direction():
    v = env_verdict(_acrobot_like(), np.random.default_rng(0))
    assert v['normalized']['full'] == pytest.approx(-1.0, abs=0.02)      # divided by |IQM(full)|
    assert v['normalized']['masked_k1'] < v['normalized']['full']
    k1 = v['clauses']['k1 < full']
    assert k1['label'] == stats.CONFIRMED and k1['lo'] > 0
    assert v['label'] == stats.CONFIRMED and v['prediction_holds']


def test_refuses_a_full_arm_iqm_of_zero():
    recs = dict(_acrobot_like(), full=[0.0] * 10)
    with pytest.raises(ValueError, match='IQM'):
        env_verdict(recs, np.random.default_rng(0))


def test_every_clause_is_reported_with_a_three_way_label():
    v = env_verdict(_acrobot_like(), np.random.default_rng(0))
    assert set(v['clauses']) == {'k1 < full', 'k2 equivalent to full', 'k4 equivalent to full',
                                 'repeated equivalent to k1', 'shuffled between k1 and ordered k4'}
    assert all(c['label'] in (stats.CONFIRMED, stats.REFUTED, stats.INCONCLUSIVE)
               for c in v['clauses'].values())
