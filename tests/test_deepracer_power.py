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
