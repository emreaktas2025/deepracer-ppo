import numpy as np
import pytest

from testbed.endpoint import final_window_normalized_distance
from testbed.env import TestbedConfig, required_length
from testbed.reference import reference_distance
from testbed.train import TrainResult


def _cfg():
    return TestbedConfig(random_track=True, texture_period=4.0, ray_scale=0.1, reward='delta',
                         cap_mode='timeout', max_episode_steps=100, num_rays=12,
                         mean_corner_spacing=40.0, length=required_length(100, 12))


def test_endpoint_is_the_mean_per_track_ratio_over_the_final_step_window():
    cfg = _cfg()
    r = TrainResult()
    for i, (end, dist, seed) in enumerate([(100, 50.0, 1), (950, 60.0, 2), (1000, 30.0, 3)]):
        r.episode_lengths.append(10); r.episode_end_steps.append(end)
        r.episode_distances.append(dist); r.episode_track_seeds.append(seed)
    got = final_window_normalized_distance(r, cfg, total_timesteps=1000, fraction=0.1)
    expected = np.mean([60.0 / reference_distance(cfg, 2), 30.0 / reference_distance(cfg, 3)])
    assert got == pytest.approx(expected)


def test_endpoint_refuses_legacy_episodes_without_track_seeds():
    r = TrainResult()
    r.episode_lengths.append(10); r.episode_end_steps.append(10)
    r.episode_distances.append(5.0); r.episode_track_seeds.append(None)
    with pytest.raises(ValueError):
        final_window_normalized_distance(r, _cfg(), total_timesteps=10)
