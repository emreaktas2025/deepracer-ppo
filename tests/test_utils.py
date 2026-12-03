"""src.utils: parameter-file readers, lap time, and agent scoring against a fake simulator."""
import json
import math
import os

import gymnasium as gym
import numpy as np
import pytest
import torch
import yaml

ROOT = os.path.join(os.path.dirname(__file__), '..', 'deepracer')


class FakeTrack(gym.Env):
    """Episodes of 4 steps. Every second episode completes the lap."""
    def __init__(self, per_frame_dim):
        self.observation_space = gym.spaces.Box(0, 1, (per_frame_dim,), np.float32)
        self.action_space = gym.spaces.Discrete(15)
        self._t = 0
        self._episode = -1
        self.actions = []

    def _obs(self):
        return np.zeros(self.observation_space.shape[0], dtype=np.float32)

    def reset(self, **kw):
        self._t = 0
        self._episode += 1
        return self._obs(), {}

    def step(self, action):
        self.actions.append(action)
        self._t += 1
        done = self._t >= 4
        full_lap = self._episode % 2 == 1
        info = {'reward_params': {'progress': (100.0 if full_lap else 40.0) if done else 10.0}}
        if done:
            info['episode'] = {'r': 1.0, 'l': self._t, 't': 12.5}
        return self._obs(), 0.0, done, False, info

    def close(self):
        pass


class FixedAgent(torch.nn.Module):
    name = 'fixed'

    def get_action(self, x):
        assert x.ndim == 2 and x.shape[0] == 1
        return torch.tensor([3])


@pytest.fixture
def utils(monkeypatch, tmp_path):
    """src.utils with a fake simulator, a time-trial parameter file and no restarts."""
    monkeypatch.chdir(ROOT)
    import src.utils as utils
    from src.transforms import FrameStack
    params = tmp_path / 'environment_params.yaml'
    params.write_text(yaml.safe_dump({'WORLD_NAME': 'reInvent2019_wide',
                                      'NUMBER_OF_OBSTACLES': '0', 'NUMBER_OF_BOT_CARS': '0'}))
    monkeypatch.setattr(utils, 'PARAMS_FILE', str(params))
    monkeypatch.setattr(utils.get_race_type, '__defaults__', (str(params),))
    monkeypatch.setattr(utils.get_world_name, '__defaults__', (str(params),))
    restarts = []
    monkeypatch.setattr(utils, '_restart_simulator', lambda *flags: restarts.append(flags))
    per_frame = FrameStack()._per_frame_dim
    monkeypatch.setattr(utils, 'make_environment', lambda name, **kw: FakeTrack(per_frame))
    utils.restarts = restarts
    return utils


def _params(tmp_path, **values):
    path = tmp_path / 'params.yaml'
    path.write_text(yaml.safe_dump(values))
    return str(path)


@pytest.mark.parametrize('obstacles, bots, race_type', [
    (0, 0, 'time_trial'), (6, 0, 'obstacle_avoidance'), (0, 3, 'head_to_bot')])
def test_race_type_follows_the_obstacle_and_bot_counts(tmp_path, obstacles, bots, race_type):
    from src.utils import get_race_type
    path = _params(tmp_path, NUMBER_OF_OBSTACLES=str(obstacles), NUMBER_OF_BOT_CARS=str(bots))
    assert get_race_type(path) == race_type


def test_an_unsupported_combination_is_an_error(tmp_path):
    from src.utils import get_race_type
    with pytest.raises(ValueError, match='2 obstacles and 3 bot cars'):
        get_race_type(_params(tmp_path, NUMBER_OF_OBSTACLES='2', NUMBER_OF_BOT_CARS='3'))


def test_world_name_is_read_and_required(tmp_path):
    from src.utils import get_world_name
    assert get_world_name(_params(tmp_path, WORLD_NAME='Vegas_track')) == 'Vegas_track'
    with pytest.raises(ValueError, match='WORLD_NAME'):
        get_world_name(_params(tmp_path, NUMBER_OF_OBSTACLES='0'))


def test_lap_time_is_nan_until_the_lap_is_complete():
    from src.utils import lap_time
    assert math.isnan(lap_time({'reward_params': {'progress': 99.9}, 'episode': {'t': 20.0}}))
    assert lap_time({'reward_params': {'progress': 100.0}, 'episode': {'t': 20.0}}) == 20.0
    assert lap_time({'reward_params': {'progress': 100.0},
                     'episode': {'t': np.array([10.0, 30.0])}}) == 20.0


def test_set_seed_makes_torch_and_numpy_repeatable():
    from src.utils import set_seed
    set_seed(7)
    first = (torch.rand(3).tolist(), np.random.rand(3).tolist())
    set_seed(7)
    assert (torch.rand(3).tolist(), np.random.rand(3).tolist()) == first


def test_evaluate_scores_every_track_and_writes_the_file(utils, tmp_path):
    results = utils.evaluate(FixedAgent(), directory=str(tmp_path / 'evals'))
    assert list(results) == list(utils.EVAL_TRACKS)
    for scores in results.values():
        assert len(scores['progress']) == len(scores['lap_time']) == utils.EVAL_EPISODES
        assert set(scores['progress']) == {40.0, 100.0}
        # a lap time exists exactly for the episodes that completed the lap
        assert [math.isnan(t) for t in scores['lap_time']] == [p < 100 for p in scores['progress']]
    saved = json.loads((tmp_path / 'evals' / 'time_trial-fixed.json').read_text())
    assert list(saved) == list(utils.EVAL_TRACKS)
    # one evaluation-mode restart per track, then one plain restart
    assert utils.restarts == [('-E', 'true', '-W', t) for t in utils.EVAL_TRACKS] + [()]


def test_plot_metrics_writes_a_pdf(utils, tmp_path):
    data = {'a': {'progress': [10.0, 100.0], 'lap_time': [math.nan, 21.0]},
            'b': {'progress': [5.0, 7.0], 'lap_time': [math.nan, math.nan]}}
    out = utils.plot_metrics(data, title='Evaluation', directory=str(tmp_path))
    assert out.name == 'Evaluation.pdf' and out.stat().st_size > 1000
