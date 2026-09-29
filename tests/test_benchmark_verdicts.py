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
