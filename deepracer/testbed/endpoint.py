"""
The Revision 8 testbed primary endpoint (spec §4.1): normalised distance,
meaning an episode's credited distance divided by the full-information
reference distance on the same track. It is averaged over the episodes that
end in the final 10% of training steps.
"""
from __future__ import annotations

import numpy as np

from testbed.env import TestbedConfig
from testbed.reference import reference_distances
from testbed.train import TrainResult, final_window_indices


def final_window_normalized_distance(result: TrainResult, cfg: TestbedConfig,
                                     total_timesteps: int, fraction: float = 0.1) -> float:
    idx = final_window_indices(result, fraction=fraction, total_timesteps=total_timesteps)
    seeds = [result.episode_track_seeds[i] for i in idx]
    if any(s is None for s in seeds):
        raise ValueError('normalised distance needs Revision 8 random-track episodes (track_seed)')
    dist = np.array([result.episode_distances[i] for i in idx])
    return float(np.mean(dist / reference_distances(cfg, seeds)))
